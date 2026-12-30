mod clipboard;
mod footer;
mod frontend;
mod input;
mod markdown;
mod prompt;
mod status;
mod ui;

use anyhow::Result;
use std::io::IsTerminal;

use footer::Footer;
use frontend::TuiFrontend;
use input::Input;
use prompt::{EditorEvent, Session};
use rustagent_core::agent::{self, Agent};
use rustagent_core::config::{self, EndpointProfile};
use rustagent_core::openai::ModelEntry;
use rustagent_core::update;

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        ui::print_error(&error.to_string());
        std::process::exit(1);
    }
}

/// Locates the sibling desktop binary built by the workspace
/// (`cargo build --release --workspace` puts both in `target/release`).
fn gui_binary() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let name = if cfg!(windows) {
        "rustagent-gui.exe"
    } else {
        "rustagent-gui"
    };
    let sibling = exe.parent()?.join(name);
    sibling.is_file().then_some(sibling)
}

fn launch_gui() -> Result<()> {
    let gui = gui_binary().ok_or_else(|| {
        anyhow::anyhow!(
            "rustagent-gui was not found next to this binary; build it with `cargo build --release --workspace`."
        )
    })?;
    let status = std::process::Command::new(&gui).status()?;
    if !status.success() {
        anyhow::bail!("{gui:?} exited with {status}");
    }
    Ok(())
}

/// Launched from a desktop icon / menu there is no TTY to drive the terminal
/// UI; when a graphical session is available, hand off to the single-window
/// desktop app. Terminal launches (any TTY) and scripted stdin (pipe/file)
/// always stay on the TUI.
fn should_auto_launch_gui() -> bool {
    if std::env::var_os("RUSTAGENT_TUI").is_some() {
        return false;
    }
    let display = std::env::var_os("DISPLAY").is_some()
        || std::env::var_os("WAYLAND_DISPLAY").is_some();
    if !display {
        return false;
    }
    if std::io::stdin().is_terminal() || std::io::stdout().is_terminal() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if let Ok(metadata) = std::fs::metadata("/proc/self/fd/0") {
            let kind = metadata.file_type();
            if kind.is_fifo() || kind.is_file() {
                return false;
            }
        }
    }
    gui_binary().is_some()
}

async fn run() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        println!(
            "RustAgent {} — a Rust clone of MinAgent",
            env!("CARGO_PKG_VERSION")
        );
        println!();
        println!("Usage: rustagent [--gui|--tui]");
        println!("  --gui   Open the single-window desktop app (rustagent-gui) instead of the TUI");
        println!("  --tui   Force the terminal UI (default; also used for piped input)");
        println!();
        println!("Configuration is read from the environment and an optional .env file");
        println!("(current directory, ~/.config/rustagent/.env, or next to the binary):");
        println!(
            "  OPENAI_BASE_URL      OpenAI-compatible endpoint (default: https://api.openai.com/v1)"
        );
        println!(
            "  RUSTAGENT_<PROFILE>_BASE_URL  Endpoint per profile (ollama, strata, unsloth,"
        );
        println!(
            "                       openrouter, cloudflare, opencode-go, magnitude); overrides OPENAI_BASE_URL"
        );
        println!(
            "                       when the active profile is selected. No address is compiled in"
        );
        println!("  OPENAI_API_KEY       Bearer token, when the endpoint requires one");
        println!("  OPENAI_MODEL         Model identifier (required)");
        println!("  OPENAI_CONTEXT_WINDOW Context window in tokens (default: 262144)");
        println!("  OPENAI_TIMEOUT_MS    Request timeout in milliseconds (0 disables it)");
        println!(
            "  OPENAI_MAX_ROUNDS   Tool rounds per message (default: 32); when exhausted the model wraps up in text"
        );
        println!(
            "  OPENAI_RECOVERY_SECONDS Endpoint-failure recovery window in seconds (default: 240):"
        );
        println!(
            "                      retries continue with wider and wider gaps instead of failing"
        );
        println!(
            "  OPENAI_OLLAMA_THINK  Enables Ollama native /api/chat with the given think level"
        );
        println!("  OPENAI_INPUT         Input modalities: text,image");
        println!("  TERMINAL_MODE        auto, ask, or off (default: ask)");
        println!("  SKILLS_MODE          auto, ask, or off (default: off)");
        println!("  MCP_MODE             auto, ask, or off (default: off)");
        println!();
        println!(
            "In an interactive terminal, Ctrl+T cycles the think states the selected model declares (off, plus its template levels) and Tab toggles Build/Plan mode. Ctrl+Y copies the latest model response to the clipboard (or use /copy <#tag>)."
        );
        return Ok(());
    }
    if arguments
        .iter()
        .any(|argument| argument == "--version" || argument == "-V")
    {
        println!("rustagent {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if arguments.iter().any(|argument| argument == "--gui") {
        return launch_gui();
    }
    // Auto-handoff only when launched bare: explicit --tui or any other
    // argument stays on the terminal path.
    if arguments.is_empty() && should_auto_launch_gui() {
        return launch_gui();
    }

    let config = config::load()?;
    let mut agent = Agent::new(config).await?;
    // Warm the current model's /api/show snapshot up front so Ctrl+T, the
    // request path, the effective context window, and the input modalities
    // know its declared state immediately (local Ollama only).
    let mut context_notice = None;
    let mut input_notice = None;
    if agent.is_local_endpoint() && agent.config.endpoint_profile == EndpointProfile::Ollama {
        agent.client.think_info_for(&agent.config.model).await;
        context_notice = agent.apply_effective_context_window().await;
        input_notice = agent.apply_input_modalities().await;
    }
    let interactive = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    let footer = Footer::new();
    footer.init();
    let status_ui = TuiFrontend::status_only(&footer);
    // Raw-input mode for the session (keeps OPOST so println! still renders).
    let _raw_guard = input::enable_raw_mode();
    let mut input = Input::spawn();
    let mut session = Session::new(ui::mode_prompt(agent.selected_mode()), interactive);
    session.note_agent_state(agent.selected_mode(), agent.config.ollama_think.clone());
    ui::print_banner(
        &agent.config,
        agent.estimated_tokens(),
        agent.skills.len(),
        agent.mcp.tool_count(),
    );
    for warning in agent.skill_warnings.iter().chain(agent.mcp_warnings.iter()) {
        println!(
            "{} {}",
            ui::warning_bold("Feature setup"),
            ui::muted(warning)
        );
    }
    if let Some(notice) = context_notice {
        println!("{}", ui::muted(&notice));
    }
    if let Some(notice) = input_notice {
        println!("{}", ui::muted(&notice));
    }
    agent.render_ready(&status_ui);
    session.render(&footer);

    // Update check: one GitHub request per run, delivered to the loop through
    // a channel so the result prints after the banner without ever stalling
    // the prompt or colliding with the footer redraws.
    let (update_tx, mut update_rx) = tokio::sync::mpsc::channel::<String>(1);
    if interactive {
        tokio::spawn(async move {
            let Some(remote) = update::latest_release_tag().await else {
                return;
            };
            let current = env!("CARGO_PKG_VERSION");
            if update::is_newer(&remote, current) {
                if let Ok(text) = update::notice(&remote, current) {
                    let _ = update_tx.send(text).await;
                }
            }
        });
    }

    loop {
        if session.exit_requested() {
            break;
        }
        if let Ok(text) = update_rx.try_recv() {
            println!("{}", ui::muted(&text));
            session.render(&footer);
        }
        let (line, from_queue) = if let Some(queued) = session.pop_queued() {
            agent.apply_queued(&status_ui, queued.mode, queued.think);
            session.note_agent_state(agent.selected_mode(), agent.config.ollama_think.clone());
            session.set_prompt(ui::mode_prompt(agent.selected_mode()));
            session.render(&footer);
            (queued.text, true)
        } else {
            match next_event(&mut agent, &footer, &mut input, &mut session).await {
                EditorEvent::Submit(text) => (text, false),
                EditorEvent::ToggleMode => {
                    agent.toggle_mode(&status_ui);
                    session
                        .note_agent_state(agent.selected_mode(), agent.config.ollama_think.clone());
                    session.set_prompt(ui::mode_prompt(agent.selected_mode()));
                    session.render(&footer);
                    continue;
                }
                EditorEvent::CycleThink => {
                    cycle_think(&mut agent, &footer);
                    session
                        .note_agent_state(agent.selected_mode(), agent.config.ollama_think.clone());
                    session.render(&footer);
                    continue;
                }
                EditorEvent::CopyLastResponse => {
                    handle_copy(&mut agent, None);
                    session.render(&footer);
                    continue;
                }
                EditorEvent::Abort | EditorEvent::Cancel | EditorEvent::None => continue,
                EditorEvent::Exit => break,
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            session.set_prompt(ui::mode_prompt(agent.selected_mode()));
            session.render(&footer);
            continue;
        }
        if !from_queue {
            ui::print_submitted(trimmed);
        }
        let exited = handle_input(&mut agent, &footer, trimmed, &mut input, &mut session).await;
        let steering = session.take_steering();
        agent.apply_steering(&status_ui, &steering);
        session.note_agent_state(agent.selected_mode(), agent.config.ollama_think.clone());
        session.set_prompt(ui::mode_prompt(agent.selected_mode()));
        session.render(&footer);
        if exited || session.exit_requested() {
            break;
        }
    }
    agent.close_mcp().await;
    drop(_raw_guard);
    footer.finish();
    println!();
    Ok(())
}

async fn next_event(
    agent: &mut Agent,
    footer: &Footer,
    input: &mut Input,
    session: &mut Session,
) -> EditorEvent {
    if session.interactive() {
        return session.next_event(input, footer).await;
    }
    match prompt::read_prompt_line(input, ui::mode_prompt(agent.selected_mode()), |action| {
        on_prompt_action(agent, footer, action)
    })
    .await
    {
        Ok(Some(line)) => EditorEvent::Submit(line),
        Ok(None) => EditorEvent::Exit,
        Err(error) => {
            ui::print_error(&error.to_string());
            EditorEvent::Exit
        }
    }
}

fn cycle_think(agent: &mut Agent, footer: &Footer) {
    let frontend = TuiFrontend::status_only(footer);
    if agent.config.endpoint_profile == EndpointProfile::StrataLocal {
        // rustingstrata solo acepta enable_thinking on/off por request
        // (chat_template_kwargs; el default del serve es --think false).
        // Ciclo auto -> off -> on -> auto, igual que Unsloth.
        let next = match agent.config.ollama_think.as_deref() {
            None => Some("false".to_string()),
            Some("false") => Some("true".to_string()),
            Some("true") => None,
            Some(_) => Some("false".to_string()),
        };
        agent.config.ollama_think = next.clone();
        agent.client.ollama_think = next.clone();
        if let Err(error) = config::persist_think(EndpointProfile::StrataLocal, next.as_deref()) {
            ui::print_error(&format!("· could not save thinking mode: {error}"));
        }
        agent.set_activity(&frontend, "Ready", agent.last_rate);
        ui::print_info(&ui::warning(&format!(
            "· Thinking: {} · applies to the next request.",
            agent.think_label_string()
        )));
        return;
    }
    if agent.config.endpoint_profile == EndpointProfile::Magnitude {
        // Magnitude maps thinking to OpenAI-style `reasoning_effort`
        // (none/low/high/xhigh; the server default is high).
        let next = match agent.config.ollama_think.as_deref() {
            None => Some("false".to_string()),
            Some("false") => Some("low".to_string()),
            Some("low") => Some("high".to_string()),
            Some("high") => Some("xhigh".to_string()),
            Some(_) => None,
        };
        agent.config.ollama_think = next.clone();
        agent.client.ollama_think = next.clone();
        if let Err(error) = config::persist_think(EndpointProfile::Magnitude, next.as_deref()) {
            ui::print_error(&format!("· could not save thinking mode: {error}"));
        }
        agent.set_activity(&frontend, "Ready", agent.last_rate);
        ui::print_info(&ui::warning(&format!(
            "· Thinking: {} · applies to the next request.",
            agent.think_label_string()
        )));
        return;
    }
    if agent.config.endpoint_profile == EndpointProfile::Unsloth {
        // Unsloth takes enable_thinking/reasoning_effort on the OpenAI path.
        // Cycle auto -> off -> on -> auto so the load-time default stays reachable.
        let next = match agent.config.ollama_think.as_deref() {
            None => Some("false".to_string()),
            Some("false") => Some("true".to_string()),
            Some("true") => None,
            Some(_) => Some("false".to_string()),
        };
        agent.config.ollama_think = next.clone();
        agent.client.ollama_think = next.clone();
        if let Err(error) = config::persist_think(EndpointProfile::Unsloth, next.as_deref()) {
            ui::print_error(&format!("· could not save thinking mode: {error}"));
        }
        agent.set_activity(&frontend, "Ready", agent.last_rate);
        ui::print_info(&ui::warning(&format!(
            "· Thinking: {} · applies to the next request.",
            agent.think_label_string()
        )));
        return;
    }
    if agent.config.endpoint_profile == EndpointProfile::OpenRouter {
        // OpenRouter maps the level to `reasoning.effort` (off -> enabled:false).
        let next = match agent.config.ollama_think.as_deref() {
            None => Some("low".to_string()),
            Some("low") => Some("medium".to_string()),
            Some("medium") => Some("high".to_string()),
            Some("high") => Some("false".to_string()),
            Some(_) => None,
        };
        agent.config.ollama_think = next.clone();
        agent.client.ollama_think = next.clone();
        if let Err(error) = config::persist_think(EndpointProfile::OpenRouter, next.as_deref()) {
            ui::print_error(&format!("· could not save thinking mode: {error}"));
        }
        agent.set_activity(&frontend, "Ready", agent.last_rate);
        ui::print_info(&ui::warning(&format!(
            "· Thinking: {} · applies to the next request.",
            agent.think_label_string()
        )));
        return;
    }
    if !agent.is_local_endpoint() {
        ui::print_info(&ui::warning(
            "· Ctrl+T only controls thinking with a local Ollama or Unsloth endpoint.",
        ));
        return;
    }
    let allowed = agent.think_cycle_allowed();
    if allowed.as_deref().is_some_and(|states| states.len() <= 1) {
        // The /api/show snapshot proves the model has no thinking capability.
        agent.config.ollama_think = Some("false".to_string());
        agent.client.ollama_think = agent.config.ollama_think.clone();
        agent.set_activity(&frontend, "Ready", agent.last_rate);
        ui::print_info(&ui::warning(&format!(
            "· {} does not support thinking; thinking stays off.",
            agent.config.model
        )));
        return;
    }
    let next = agent::next_think_level(agent.config.ollama_think.as_deref(), allowed.as_deref());
    agent.config.ollama_think = next;
    agent.client.ollama_think = agent.config.ollama_think.clone();
    agent.set_activity(&frontend, "Ready", agent.last_rate);
    ui::print_info(&ui::warning(&format!(
        "· Thinking: {} · applies to the next request.",
        agent.think_label_string()
    )));
}

/// Prompt-level key handler: Tab toggles Build/Plan mode, Ctrl+T cycles the think
/// level. Returns the new prompt label and/or a styled notice.
fn on_prompt_action(
    agent: &mut Agent,
    footer: &Footer,
    action: prompt::PromptAction,
) -> prompt::PromptActionResult {
    let frontend = TuiFrontend::status_only(footer);
    match action {
        prompt::PromptAction::ToggleMode => {
            agent.toggle_mode(&frontend);
            prompt::PromptActionResult {
                prompt: Some(ui::mode_prompt(agent.selected_mode())),
                notice: None,
            }
        }
        prompt::PromptAction::CycleThink => {
            let notice = if !agent.is_local_endpoint() {
                ui::warning("· Ctrl+T only controls thinking with a local Ollama endpoint.")
            } else {
                let allowed = agent.think_cycle_allowed();
                if allowed.as_deref().is_some_and(|states| states.len() <= 1) {
                    agent.config.ollama_think = Some("false".to_string());
                    agent.client.ollama_think = agent.config.ollama_think.clone();
                    agent.set_activity(&frontend, "Ready", agent.last_rate);
                    ui::warning(&format!(
                        "· {} does not support thinking; thinking stays off.",
                        agent.config.model
                    ))
                } else {
                    let next = agent::next_think_level(
                        agent.config.ollama_think.as_deref(),
                        allowed.as_deref(),
                    );
                    agent.config.ollama_think = next;
                    agent.client.ollama_think = agent.config.ollama_think.clone();
                    agent.set_activity(&frontend, "Ready", agent.last_rate);
                    ui::warning(&format!(
                        "· Thinking: {} · applies to the next request.",
                        agent.think_label_string()
                    ))
                }
            };
            prompt::PromptActionResult {
                prompt: None,
                notice: Some(notice),
            }
        }
        prompt::PromptAction::CopyLastResponse => {
            handle_copy(agent, None);
            prompt::PromptActionResult {
                prompt: None,
                notice: None, // handle_copy already printed the notice
            }
        }
    }
}

/// `/copy [n]`: sends one assistant response (latest when `n` is absent) to
/// the clipboard. Non-numeric or out-of-range numbers follow the same rule
/// the agent's picker defines (single-response fallback, range error).
fn handle_copy(agent: &Agent, selection: Option<&str>) {
    let requested = match selection.map(|raw| raw.parse::<usize>()) {
        None => None,
        Some(Ok(n)) if n > 0 => Some(n),
        _ => Some(usize::MAX), // invalid / missing / zero: picker rules apply
    };
    match agent.pick_response(requested) {
        Ok((tag, text)) => match clipboard::copy(&text) {
            Ok(backend) => ui::print_info(&format!(
                "· Response [#{}] ({} chars) copied to the clipboard ({}).",
                tag,
                text.chars().count(),
                backend
            )),
            Err(error) => ui::print_error(&format!("Could not copy: {error}")),
        },
        Err(message) => ui::print_error(&message),
    }
}

/// Returns `true` to exit the REPL.
async fn handle_input(
    agent: &mut Agent,
    footer: &Footer,
    input: &str,
    stdin: &mut Input,
    session: &mut Session,
) -> bool {
    let frontend = TuiFrontend::status_only(footer);
    match input {
        "/exit" | "/quit" => {
            session.clear_queue();
            session.request_exit();
            return true;
        }
        "/help" => {
            ui::print_help();
            println!();
            return false;
        }
        "/new" => {
            agent.reset();
            ui::clear_screen();
            ui::print_banner(
                &agent.config,
                agent.estimated_tokens(),
                agent.skills.len(),
                agent.mcp.tool_count(),
            );
            agent.render_ready(&frontend);
            return false;
        }
        "/compact" => {
            match agent.compact(&frontend).await {
                Ok((before, after)) => ui::print_info(&format!(
                    "Compaction complete · context ~{before} → ~{after} tokens"
                )),
                Err(error) => ui::print_error(&error.to_string()),
            }
            println!();
            return false;
        }
        "/model" => {
            handle_model(agent, footer, None, stdin).await;
            println!();
            return false;
        }
        "/endpoint" => {
            handle_endpoint(agent, footer, None, stdin, session).await;
            println!();
            return false;
        }
        "/think" => {
            handle_think(agent, footer, None);
            println!();
            return false;
        }
        "/copy" => {
            handle_copy(agent, None);
            println!();
            return false;
        }
        _ => {}
    }
    if let Some(selection) = input.strip_prefix("/think ") {
        handle_think(agent, footer, Some(selection.trim()));
        println!();
        return false;
    }
    if let Some(selection) = input.strip_prefix("/endpoint ") {
        handle_endpoint(agent, footer, Some(selection.trim()), stdin, session).await;
        println!();
        return false;
    }
    if let Some(selection) = input.strip_prefix("/model ") {
        handle_model(agent, footer, Some(selection.trim()), stdin).await;
        println!();
        return false;
    }
    if let Some(selection) = input.strip_prefix("/copy ") {
        handle_copy(agent, Some(selection.trim()));
        println!();
        return false;
    }
    if input.starts_with('/') {
        ui::print_error(&format!("Unknown command: {input}. Try /help."));
        return false;
    }

    let turn_ui = TuiFrontend::new(footer, stdin, session);
    match agent.turn(input, &turn_ui).await {
        Ok(()) => {
            println!();
            false
        }
        Err(error) => {
            ui::print_error(&error.to_string());
            println!();
            false
        }
    }
}

fn handle_think(agent: &mut Agent, footer: &Footer, selection: Option<&str>) {
    let frontend = TuiFrontend::status_only(footer);
    let profile = agent.config.endpoint_profile;
    let Some(raw) = selection else {
        ui::print_info(&format!(
            "Thinking: {} · use /think <auto|off|low|medium|high> or Ctrl+T.",
            agent.think_label_string()
        ));
        return;
    };
    let normalized = raw.trim().to_lowercase();
    let think = match normalized.as_str() {
        "auto" => None,
        "off" | "false" | "no" => Some("false".to_string()),
        "on" | "true" | "yes" => Some("true".to_string()),
        level
            if matches!(
                profile,
                EndpointProfile::Ollama
                    | EndpointProfile::OpenRouter
                    | EndpointProfile::Magnitude
            ) && matches!(level, "low" | "medium" | "high" | "xhigh" | "max") =>
        {
            Some(level.to_string())
        }
        _ => {
            ui::print_error("Use /think <auto|off|low|medium|high|xhigh>.");
            return;
        }
    };
    agent.config.ollama_think = think.clone();
    agent.client.ollama_think = think.clone();
    if let Err(error) = config::persist_think(profile, think.as_deref()) {
        ui::print_error(&format!("· could not save thinking mode: {error}"));
    }
    agent.set_activity(&frontend, "Ready", agent.last_rate);
    ui::print_info(&ui::warning(&format!(
        "· Thinking: {} · applies to the next request.",
        agent.think_label_string()
    )));
}

async fn select_endpoint_interactive(
    agent: &mut Agent,
    footer: &Footer,
    stdin: &mut Input,
) -> Option<EndpointProfile> {
    let frontend = TuiFrontend::status_only(footer);
    let profiles = [
        EndpointProfile::Ollama,
        EndpointProfile::StrataLocal,
        EndpointProfile::Unsloth,
        EndpointProfile::OpenRouter,
        EndpointProfile::OpenCodeGo,
        EndpointProfile::Cloudflare,
        EndpointProfile::Magnitude,
    ];
    let current_index = profiles
        .iter()
        .position(|profile| *profile == agent.config.endpoint_profile)
        .unwrap_or(0);
    let mut selected = current_index;
    let len = profiles.len();
    // Resolved per-profile addresses come from the environment, so the
    // selector shows the real endpoint (or the variable to set) instead of a
    // built-in loopback URL.
    let base_urls = config::profile_base_urls();
    agent.set_activity(&frontend, "Select endpoint", agent.last_rate);
    let mut transcript = Some(query_cursor(stdin).await);
    loop {
        let columns = ui::terminal_columns();
        let labels: Vec<String> = profiles
            .iter()
            .map(|profile| {
                let model = if *profile == agent.config.endpoint_profile {
                    agent.config.model.clone()
                } else {
                    config::saved_model_for(*profile)
                        .unwrap_or_else(|| profile.default_model().to_string())
                };
                let address = base_urls
                    .get(profile)
                    .cloned()
                    .unwrap_or_else(|| format!("set {}", profile.base_url_env_key()));
                format!("{:<8} {}  · model: {}", profile.as_str(), address, model)
            })
            .collect();
        let panel = ui::endpoint_panel(&labels, current_index, selected, columns);
        let status = status::format_status(&agent.status_snapshot("Select endpoint", agent.last_rate));
        footer.render_selector(&status, &panel, transcript.take().flatten());
        let Some(byte) = stdin.read_byte().await else {
            return None;
        };
        match byte {
            0x1b => {
                if stdin.has_more_in_chunk() {
                    let b1 = stdin.read_byte().await;
                    if matches!(b1, Some(b'[')) && stdin.has_more_in_chunk() {
                        match stdin.read_byte().await {
                            Some(b'A') => selected = (selected + len - 1) % len,
                            Some(b'B') => selected = (selected + 1) % len,
                            _ => {}
                        }
                    }
                } else {
                    return None;
                }
            }
            b'\r' | b'\n' => return Some(profiles[selected]),
            _ => {}
        }
    }
}

async fn handle_endpoint(
    agent: &mut Agent,
    footer: &Footer,
    selection: Option<&str>,
    stdin: &mut Input,
    session: &mut Session,
) {
    let frontend = TuiFrontend::status_only(footer);
    let current = agent.config.endpoint_profile;
    if selection.is_none() {
        let Some(profile) = select_endpoint_interactive(agent, footer, stdin).await else {
            // The selector only closes its panel when it reports a profile:
            // restore the standard footer on Esc/EOF too.
            agent.set_activity(&frontend, "Ready", agent.last_rate);
            footer.clear_panel();
            return;
        };
        if profile == current {
            agent.set_activity(&frontend, "Ready", agent.last_rate);
            footer.clear_panel();
            ui::print_info(&format!(
                "Endpoint {} is already selected.",
                profile.as_str()
            ));
            return;
        }
        // The selector's panel belongs to this call: close it before the
        // switch sequence prints, so its output renders in the standard
        // footer layout even if the model selector never opens.
        footer.clear_panel();
        Box::pin(handle_endpoint(
            agent,
            footer,
            Some(profile.as_str()),
            stdin,
            session,
        ))
        .await;
        return;
    }

    let raw = selection.unwrap_or("");
    let profile = match raw.parse::<usize>() {
        Ok(1) => EndpointProfile::Ollama,
        Ok(2) => EndpointProfile::StrataLocal,
        Ok(3) => EndpointProfile::Unsloth,
        Ok(4) => EndpointProfile::OpenRouter,
        Ok(5) => EndpointProfile::OpenCodeGo,
        Ok(6) => EndpointProfile::Cloudflare,
        Ok(7) => EndpointProfile::Magnitude,
        Ok(_) => {
            ui::print_error(
                "Endpoint number must be 1 (ollama), 2 (strata), 3 (unsloth), 4 (openrouter), 5 (opencode-go), 6 (cloudflare) or 7 (magnitude).",
            );
            return;
        }
        Err(_) => match EndpointProfile::parse(raw) {
            Ok(profile) => profile,
            Err(error) => {
                ui::print_error(&error.to_string());
                return;
            }
        },
    };

    if profile == current {
        ui::print_info(&format!(
            "Endpoint {} is already selected.",
            profile.as_str()
        ));
        return;
    }

    // Remember where we came from so switching back restores that profile's model/think.
    if let Err(error) = config::persist_endpoint(
        current,
        &agent.config.model,
        agent.config.ollama_think.as_deref(),
    ) {
        ui::print_error(&format!("· could not save current endpoint: {error}"));
    }
    let model =
        config::saved_model_for(profile).unwrap_or_else(|| profile.default_model().to_string());
    let think = config::saved_think_for(profile).or_else(|| profile.default_think());
    if let Err(error) = agent.switch_endpoint(profile, &model, think.clone()) {
        ui::print_error(&error.to_string());
        agent.set_activity(&frontend, "Ready", agent.last_rate);
        return;
    }
    if let Err(error) = config::persist_endpoint(profile, &model, think.as_deref()) {
        ui::print_error(&format!("· could not save endpoint profile: {error}"));
    }
    // Apply the destination's real context window: local snapshots can shrink
    // it, cloud catalogs can declare their own (e.g. OpenCode Go limit.context).
    if let Some(note) = agent.apply_effective_context_window().await {
        println!("{}", ui::muted(&note));
    }
    session.note_agent_state(agent.selected_mode(), agent.config.ollama_think.clone());
    println!(
        "{}",
        ui::success_bold(&format!(
            "Endpoint switched to {} ({}).",
            profile.as_str(),
            agent.config.endpoint.trim_end_matches("/chat/completions")
        ))
    );
    ui::print_banner(
        &agent.config,
        agent.estimated_tokens(),
        agent.skills.len(),
        agent.mcp.tool_count(),
    );
    handle_model(agent, footer, None, stdin).await;
}

async fn handle_model(
    agent: &mut Agent,
    footer: &Footer,
    selection: Option<&str>,
    stdin: &mut Input,
) {
    let frontend = TuiFrontend::status_only(footer);
    agent.set_activity(&frontend, "Loading models", agent.last_rate);
    let mut catalog = agent.client.list_models().await;
    // An empty local catalog does not have to be a dead end: pull a small
    // default model and retry the listing once.
    if let Err(error) = &catalog {
        if agent.is_local_endpoint() && error.to_string().contains("no available model identifiers")
        {
            match pull_default_and_relist(agent, footer).await {
                Ok(models) => catalog = Ok(models),
                Err(pull_error) => ui::print_error(&pull_error.to_string()),
            }
        }
    }
    match selection {
        None => match catalog {
            Ok(models) => {
                if footer.is_active() && !models.is_empty() {
                    let picked = select_model_interactive(agent, footer, stdin, models).await;
                    agent.set_activity(&frontend, "Ready", agent.last_rate);
                    footer.clear_panel();
                    if let Some(entry) = picked {
                        apply_model_switch(agent, footer, &entry).await;
                    }
                } else {
                    ui::print_info(&format!("Models ({})", models.len()));
                    for (index, entry) in models.iter().enumerate() {
                        let marker = if entry.id == agent.client.model {
                            "*"
                        } else {
                            " "
                        };
                        let context = entry
                            .context_window
                            .map(|value| format!("  ~{} ctx", ui::format_number(value)))
                            .unwrap_or_default();
                        println!(
                            " {marker} {:>3}. {}{}",
                            index + 1,
                            entry.id,
                            ui::muted(&context)
                        );
                    }
                    println!("{}", ui::dim("Use /model <number|name> to switch."));
                }
            }
            Err(error) => ui::print_error(&error.to_string()),
        },
        Some(selection) => {
            let catalog = match catalog {
                Ok(catalog) => catalog,
                Err(error) => {
                    ui::print_error(&error.to_string());
                    return;
                }
            };
            let entry = match agent::resolve_selection(&catalog, selection) {
                Ok(entry) => entry,
                Err(error) => {
                    ui::print_error(&error.to_string());
                    return;
                }
            };
            apply_model_switch(agent, footer, &entry).await;
        }
    }
}

/// The small default model pulled when a local Ollama endpoint has no models.
const FALLBACK_PULL_MODEL: &str = "qwen3:0.6b";

/// Pulls the small default model with visible progress and re-lists the
/// catalog. Progress prints sparsely: new event kinds and every 10%% step.
async fn pull_default_and_relist(
    agent: &mut Agent,
    footer: &Footer,
) -> anyhow::Result<Vec<ModelEntry>> {
    let frontend = TuiFrontend::status_only(footer);
    ui::print_info(&ui::muted(&format!(
        "· The model catalog is empty; pulling {FALLBACK_PULL_MODEL} (light default)...",
    )));
    agent.set_activity(&frontend, "Pulling qwen3:0.6b", agent.last_rate);
    let mut previous_key = String::new();
    let mut previous_milestone: Option<usize> = None;
    agent
        .client
        .pull_model(FALLBACK_PULL_MODEL, &mut |text| {
            if let Some(progress) =
                pull_progress_print(text, &mut previous_key, &mut previous_milestone)
            {
                println!(
                    "{}",
                    ui::muted(&format!("· pulling {FALLBACK_PULL_MODEL}: {progress}"))
                );
            }
        })
        .await?;
    agent.client.list_models().await
}

/// Turns a `/api/pull` status event into the sparse progress lines users see:
/// a line prints once per distinct event kind and again at every 10% step of
/// the same kind. Returns the line or `None` to stay quiet.
fn pull_progress_print(
    text: &str,
    previous_key: &mut String,
    previous_milestone: &mut Option<usize>,
) -> Option<String> {
    // Split a trailing " 45%" into a percent so progress of the same event
    // prints only at every 10% step; without one the key is the whole status.
    let parsed = text.rfind('%').and_then(|at| {
        let head = text[..at].trim_end();
        let start = head.rfind(' ')? + 1;
        let percent = head[start..].parse::<usize>().ok()?;
        Some((head[..start].trim_end().to_string(), Some(percent)))
    });
    let (key, percent) = parsed.unwrap_or((text.to_string(), None));
    let milestone = percent.map(|value| value / 10);
    if *previous_key != key {
        *previous_key = key;
        *previous_milestone = milestone;
        return Some(text.to_string());
    }
    if milestone.is_some() && milestone != *previous_milestone {
        *previous_milestone = milestone;
        return Some(text.to_string());
    }
    None
}

/// Terminal-cursor report timeout, matching MinAgent's `readTerminalCursor`.
const CURSOR_REPLY_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

/// Asks the terminal for the transcript cursor position: writes a DSR request
/// (`\x1b[6n`) and parses the `\x1b[<row>;<col>R` reply. Keystrokes that arrive
/// meanwhile are returned to the input stream (MinAgent's unshift). Returns
/// `None` when the terminal does not answer in time.
async fn query_cursor(stdin: &mut Input) -> Option<(u16, u16)> {
    {
        use std::io::Write;
        let mut stdout = std::io::stdout().lock();
        let _ = stdout.write_all(b"\x1b[6n");
        let _ = stdout.flush();
    }
    let mut collected: Vec<u8> = Vec::new();
    loop {
        let byte = match tokio::time::timeout(CURSOR_REPLY_TIMEOUT, stdin.read_byte()).await {
            Ok(Some(byte)) => byte,
            Ok(None) => break,
            Err(_) => break,
        };
        collected.push(byte);
        if byte == b'R' {
            if let Some((position, prefix_len)) = parse_cursor_reply(&collected) {
                let prefix = &collected[..prefix_len];
                if !prefix.is_empty() {
                    stdin.unread(prefix);
                }
                return Some(position);
            }
        }
    }
    if !collected.is_empty() {
        stdin.unread(&collected);
    }
    None
}

/// Parses a terminal cursor report (`\x1b[<row>;<col>R`) inside a byte buffer,
/// returning its 1-based position and the byte length before it so any
/// keystrokes mixed into the same chunk can be replayed.
fn parse_cursor_reply(bytes: &[u8]) -> Option<((u16, u16), usize)> {
    for start in 0..bytes.len() {
        if bytes[start] != 0x1b {
            continue;
        }
        let body = &bytes[start + 1..];
        if body.first() != Some(&b'[') {
            continue;
        }

        let tail_start = start + 2;
        let mut cursor = tail_start;
        let mut digits = [0usize; 2];
        for slot in 0..2 {
            let begin = cursor;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
            digits[slot] = cursor - begin;
            if slot < 1 {
                if cursor < bytes.len() && bytes[cursor] == b';' {
                    cursor += 1;
                } else {
                    break;
                }
            }
        }
        if digits[0] == 0
            || digits[1] == 0
            || cursor >= bytes.len()
            || bytes[cursor] != b'R'
            || digits[0] > 5
            || digits[1] > 5
        {
            continue;
        }
        let row: u32 = std::str::from_utf8(&bytes[tail_start..tail_start + digits[0]])
            .ok()?
            .parse()
            .ok()?;
        let column: u32 = std::str::from_utf8(&bytes[tail_start + digits[0] + 1..cursor])
            .ok()?
            .parse()
            .ok()?;
        if row == 0 || column == 0 || row > u16::MAX as u32 || column > u16::MAX as u32 {
            continue;
        }
        return Some(((row as u16, column as u16), start));
    }
    None
}

/// Interactive `/model` selector rendered in the footer: arrow keys move the
/// highlight (wrapping), Enter switches, Esc cancels. Returns the chosen
/// entry, or `None` on cancel/EOF.
async fn select_model_interactive(
    agent: &mut Agent,
    footer: &Footer,
    stdin: &mut Input,
    models: Vec<ModelEntry>,
) -> Option<ModelEntry> {
    let frontend = TuiFrontend::status_only(footer);
    let current = agent.client.model.clone();
    let mut selected = models.iter().position(|m| m.id == current).unwrap_or(0);
    let len = models.len();
    agent.set_activity(&frontend, "Select model", agent.last_rate);
    // The first render shrinks the scroll region; knowing the transcript
    // cursor lets the footer preserve the rows the taller panel covers.
    let mut transcript = Some(query_cursor(stdin).await);
    loop {
        let columns = ui::terminal_columns();
        let ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
        // Annotate models that cannot think ("no think"), from Ollama's
        // /api/show capability snapshots (fetched once, then cached).
        let notes = if agent.is_local_endpoint() {
            agent.client.think_notes(&ids).await
        } else {
            Vec::new()
        };
        let panel = ui::model_panel(&ids, &notes, &current, selected, columns);
        let status = status::format_status(&agent.status_snapshot("Select model", agent.last_rate));
        footer.render_selector(&status, &panel, transcript.take().flatten());
        let Some(byte) = stdin.read_byte().await else {
            return None;
        };
        match byte {
            0x1b => {
                if stdin.has_more_in_chunk() {
                    let b1 = stdin.read_byte().await;
                    if matches!(b1, Some(b'[')) && stdin.has_more_in_chunk() {
                        match stdin.read_byte().await {
                            Some(b'A') => selected = (selected + len - 1) % len,
                            Some(b'B') => selected = (selected + 1) % len,
                            _ => {}
                        }
                    }
                } else {
                    // Lone Esc: cancel.
                    return None;
                }
            }
            b'\r' | b'\n' => return Some(models[selected].clone()),
            _ => {}
        }
    }
}

/// Applies a model switch: prints the success notice, persists the default, and
/// shows the context/input fallback notices plus the model's declared think
/// support. Shared by the interactive selector and the explicit `/model
/// <selection>` path.
async fn apply_model_switch(agent: &mut Agent, footer: &Footer, entry: &ModelEntry) {
    let frontend = TuiFrontend::status_only(footer);
    if entry.id == agent.client.model {
        ui::print_info(&format!("Model {} is already selected.", entry.id));
        return;
    }
    // Libera al modelo anterior antes de cargar el nuevo: Ollama mantiene
    // residentes ambos runners si no se descarga explícitamente, y dos
    // modelos grandes agotan la RAM (visto: qwen4 37 GB + ornith 22 GB en
    // una máquina de 62 GB). El unload sólo aplica al perfil Ollama local.
    let previous = agent.client.model.clone();
    if previous != entry.id && agent.config.endpoint_profile == EndpointProfile::Ollama {
        match agent.client.unload_ollama_model(&previous).await {
            Ok(true) => ui::print_info(&ui::warning(&format!(
                "Unloaded previous model {previous}."
            ))),
            // Ok(false): el modelo previo es chico (<1 GB) o no está
            // cargado — se deja residente: el usuario corre modelos
            // chicos junto al grande (MTP/draft) y no conviene evictarlos.
            Ok(false) => {}
            Err(error) => ui::print_info(&ui::warning(&format!(
                "Could not unload {previous}: {error}"
            ))),
        }
    }
    match agent.switch_model(entry) {
        Ok((known_context, known_input)) => {
            println!(
                "{}",
                ui::success_bold(&format!("Model switched to {}.", entry.id))
            );
            // Look up the model's reasoning support right away so the user
            // sees which think states are actually valid from now on.
            let think = if agent.config.endpoint_profile == EndpointProfile::Ollama {
                agent.client.think_info_for(&entry.id).await
            } else {
                None
            };
            let think_note = match think {
                Some(info) if !info.has_thinking => Some(
                    "· thinking is not supported by this model (requests never send `think`.)"
                        .to_string(),
                ),
                Some(info) if info.levels.is_empty() => Some(
                    "· thinking: plain on/off (the template declares no effort levels.)"
                        .to_string(),
                ),
                Some(info) => {
                    let default = info
                        .default_level
                        .map(|level| format!(" (template default: {level})"))
                        .unwrap_or_default();
                    Some(format!(
                        "· think levels for this model: {}{default}.",
                        info.levels.join(", ")
                    ))
                }
                None => None,
            };
            if let Some(note) = think_note {
                println!("{}", ui::muted(&note));
            }
            // Clamp the window to what the model actually declares.
            if let Some(note) = agent.apply_effective_context_window().await {
                println!("{}", ui::muted(&note));
            }
            // The same /api/show snapshot tells whether the model sees
            // images; the banner's Input row follows.
            if let Some(note) = agent.apply_input_modalities().await {
                println!("{}", ui::muted(&note));
            }
            match config::persist_endpoint(
                agent.config.endpoint_profile,
                &entry.id,
                agent.config.ollama_think.as_deref(),
            ) {
                Ok(path) => println!(
                    "{}",
                    ui::muted(&format!("· saved as default in {}", path.display()))
                ),
                Err(error) => println!(
                    "{}",
                    ui::warning(&format!("· could not save default: {error}"))
                ),
            }
            if !known_context {
                println!(
                    "{}",
                    ui::muted(&format!(
                        "Context size not supplied by the API; using configured {} tokens.",
                        ui::format_number(agent.config.context_window)
                    ))
                );
            }
            if !known_input {
                println!(
                    "{}",
                    ui::muted(&format!(
                        "Input capabilities not supplied by the API; using configured {}.",
                        agent.config.input_modalities.join(", ")
                    ))
                );
            }
            agent.render_ready(&frontend);
        }
        Err(error) => ui::print_error(&error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pull progress stays quiet: one line per event kind, then only at every
    /// 10% step of the same kind.
    #[test]
    fn pull_progress_prints_are_sparse() {
        let mut kind = String::new();
        let mut milestone: Option<usize> = None;
        let mut seen = Vec::new();
        for text in [
            "pulling manifest",
            "pulling abc123 5%",
            "pulling abc123 7%",
            "pulling abc123 15%",
            "pulling abc123 17%",
            "pulling abc123 25%",
            "pulling abc123 29%",
            "verifying sha256",
        ] {
            if let Some(line) = pull_progress_print(text, &mut kind, &mut milestone) {
                seen.push(line.to_string());
            }
        }
        assert_eq!(
            seen,
            vec![
                "pulling manifest",
                "pulling abc123 5%",
                "pulling abc123 15%",
                "pulling abc123 25%",
                "verifying sha256",
            ]
        );
    }
}
