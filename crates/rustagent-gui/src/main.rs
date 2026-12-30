#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! RustAgent desktop GUI: a single native window (no tabs, no browser chrome)
//! that drives the shared `rustagent-core` agent loop. Clipboard/DnD image
//! attachments are collected by the webview and handed to the core as
//! multimodal user messages; all provider logic stays in the core.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Write;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rustagent_core::agent::{Agent, Mode};
use rustagent_core::config::{self, EndpointProfile};
use rustagent_core::frontend::{ApprovalRequest, Frontend, StatusSnapshot, TurnSignal};
use rustagent_core::openai::ModelEntry;
use rustagent_core::types::ImageInput;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tauri::{AppHandle, Emitter, State};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

#[derive(Clone, Debug, Serialize)]
struct ModelChoice {
    id: String,
    context: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
struct EndpointChoice {
    id: String,
    base_url: String,
    model: String,
}

#[derive(Clone, Debug, Serialize, Default)]
struct PublicState {
    ready: bool,
    workspace: String,
    model: String,
    endpoint: String,
    mode: String,
    think: String,
    local: bool,
    input_modalities: Vec<String>,
    endpoint_options: Vec<EndpointChoice>,
    models: Vec<ModelChoice>,
    busy: bool,
    queued: usize,
    version: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImagePayload {
    mime: String,
    data_base64: String,
}

#[derive(Debug)]
struct QueuedMessage {
    text: String,
    images: Vec<ImageInput>,
}

enum GuiCommand {
    Send {
        text: String,
        images: Vec<ImageInput>,
    },
    Stop,
    ToggleMode,
    CycleThink,
    Approval(bool),
    SwitchModel(String),
    SwitchEndpoint(String),
    RefreshModels,
    NewChat,
    SetThink {
        level: Option<String>,
    },
    SyncState,
}

struct AppCtl {
    tx: UnboundedSender<GuiCommand>,
    state: Arc<Mutex<PublicState>>,
}

fn emit(app: &AppHandle, value: Value) {
    let _ = app.emit("agent-event", value);
}

/// RFC 4648 base64 (stdlib only).
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let bits = (chunk[0] as u32) << 16 | (chunk[1] as u32) << 8 | chunk[2] as u32;
        for shift in [18, 12, 6, 0] {
            out.push(TABLE[(bits >> shift & 0x3f) as usize] as char);
        }
    }
    match chunks.remainder() {
        [one] => {
            let bits = (*one as u32) << 16;
            out.push(TABLE[(bits >> 18 & 0x3f) as usize] as char);
            out.push(TABLE[(bits >> 12 & 0x3f) as usize] as char);
            out.push_str("==");
        }
        [one, two] => {
            let bits = (*one as u32) << 16 | (*two as u32) << 8;
            out.push(TABLE[(bits >> 18 & 0x3f) as usize] as char);
            out.push(TABLE[(bits >> 12 & 0x3f) as usize] as char);
            out.push(TABLE[(bits >> 6 & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn run_capture(program: &str, args: &[&str]) -> Option<Vec<u8>> {
    let output = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if output.status.success() && !output.stdout.is_empty() {
        Some(output.stdout)
    } else {
        None
    }
}

fn wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
}

/// Reads an image from the desktop clipboard (Wayland wl-paste or X11 xclip).
/// The webview's own paste event does not expose image items on WebKitGTK/X11,
/// so Ctrl+V goes through this backend path.
fn clipboard_image() -> Option<(String, Vec<u8>)> {
    const IMAGE_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/webp", "image/bmp"];
    if wayland_session() {
        if let Some(list) = run_capture("wl-paste", &["--list-types"]) {
            let targets = String::from_utf8_lossy(&list);
            for mime in IMAGE_TYPES {
                if targets.lines().any(|line| line.trim() == mime) {
                    if let Some(bytes) = run_capture("wl-paste", &["--type", mime]) {
                        return Some((mime.to_string(), bytes));
                    }
                }
            }
        }
    }
    if let Some(list) = run_capture("xclip", &["-selection", "clipboard", "-t", "TARGETS", "-o"]) {
        let targets = String::from_utf8_lossy(&list);
        for mime in IMAGE_TYPES {
            if targets.lines().any(|line| line.trim() == mime) {
                if let Some(bytes) =
                    run_capture("xclip", &["-selection", "clipboard", "-t", mime, "-o"])
                {
                    return Some((mime.to_string(), bytes));
                }
            }
        }
    }
    if std::env::var_os("DISPLAY").is_some() {
        if let Some(bytes) = run_capture("xclip", &["-selection", "clipboard", "-o"]) {
            if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
                return Some(("image/png".to_string(), bytes));
            }
        }
    }
    None
}

fn clipboard_text() -> Option<String> {
    if wayland_session() {
        if let Some(bytes) = run_capture("wl-paste", &["--no-newline"]) {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
    }
    if let Some(bytes) = run_capture("xclip", &["-selection", "clipboard", "-o"]) {
        return Some(String::from_utf8_lossy(&bytes).into_owned());
    }
    if let Some(bytes) = run_capture("xsel", &["--clipboard", "--output"]) {
        return Some(String::from_utf8_lossy(&bytes).into_owned());
    }
    None
}

/// Copies text to the desktop clipboard using the first working backend
/// (wl-copy on Wayland, xclip/xsel on X11). Shared by the core frontend hook
/// and the GUI's Copy buttons/commands.
fn clipboard_copy(text: &str) -> Result<String, String> {
    let backends: [(&str, &[&str]); 3] = [
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    for (program, args) in backends {
        let Ok(mut child) = std::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(text.as_bytes()).is_ok() {
                drop(stdin);
                if child.wait().map(|status| status.success()).unwrap_or(false) {
                    return Ok(program.to_string());
                }
            }
        }
    }
    Err("no clipboard backend available".to_string())
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ClipboardPayload {
    kind: String,
    mime: Option<String>,
    data_base64: Option<String>,
    text: Option<String>,
}

fn with_public(
    shared: &Arc<Mutex<PublicState>>,
    app: &AppHandle,
    update: impl FnOnce(&mut PublicState),
) -> PublicState {
    let mut guard = shared.lock().unwrap();
    update(&mut guard);
    let state = guard.clone();
    drop(guard);
    emit(app, json!({ "kind": "state", "state": state }));
    state
}

fn sync_public(
    shared: &Arc<Mutex<PublicState>>,
    app: &AppHandle,
    agent: &Agent,
    busy: bool,
    queued: usize,
) -> PublicState {
    with_public(shared, app, |state| {
        state.ready = true;
        state.workspace = agent.config.root.display().to_string();
        state.model = agent.client.model.clone();
        state.endpoint = agent.config.endpoint_profile.as_str().to_string();
        state.mode = agent.selected_mode().as_str().to_string();
        state.think = agent.think_label_string();
        state.local = agent.is_local_endpoint();
        state.input_modalities = agent.config.input_modalities.clone();
        state.endpoint_options = {
            let base_urls = config::profile_base_urls();
            EndpointProfile::ALL
                .iter()
                .map(|profile| EndpointChoice {
                    id: profile.as_str().to_string(),
                    base_url: base_urls
                        .get(profile)
                        .cloned()
                        .unwrap_or_else(|| format!("set {}", profile.base_url_env_key())),
                    model: if *profile == agent.config.endpoint_profile {
                        agent.config.model.clone()
                    } else {
                        config::saved_model_for(*profile)
                            .unwrap_or_else(|| profile.default_model().to_string())
                    },
                })
                .collect()
        };
        state.version = env!("CARGO_PKG_VERSION").to_string();
        state.busy = busy;
        state.queued = queued;
    })
}

fn publish_models(
    shared: &Arc<Mutex<PublicState>>,
    app: &AppHandle,
    models: &[ModelEntry],
) -> PublicState {
    with_public(shared, app, |state| {
        state.models = models
            .iter()
            .map(|entry| ModelChoice {
                id: entry.id.clone(),
                context: entry.context_window,
            })
            .collect();
    })
}

/// Applies catalog-declared context window and input modalities to the current
/// model. Ollama is excluded because its `/api/show` capability snapshot is
/// authoritative there (handled by `apply_effective_context_window` /
/// `apply_input_modalities`); every cloud profile plus Unsloth/Magnitude/
/// Strata advertise this metadata in `/models` in different field shapes,
/// normalized by the core catalog parser.
fn apply_catalog_metadata(app: &AppHandle, agent: &mut Agent, models_cache: &[ModelEntry]) {
    if agent.config.endpoint_profile == EndpointProfile::Ollama {
        return;
    }
    let Some(entry) = models_cache
        .iter()
        .find(|entry| entry.id == agent.client.model)
        .cloned()
    else {
        return;
    };
    let previous_context = agent.config.context_window;
    let previous_modalities = agent.config.input_modalities.clone();
    if agent.switch_model(&entry).is_err() {
        return;
    }
    if agent.config.context_window != previous_context {
        emit(
            app,
            json!({
                "kind": "notice",
                "level": "info",
                "text": format!(
                    "· context window: {} tokens (declared by the model catalog)",
                    agent.config.context_window
                ),
            }),
        );
    }
    if agent.config.input_modalities != previous_modalities {
        emit(
            app,
            json!({
                "kind": "notice",
                "level": "info",
                "text": format!(
                    "· input: {} (declared by the model catalog)",
                    agent.config.input_modalities.join(" · ")
                ),
            }),
        );
    }
}

fn status_payload(snapshot: &StatusSnapshot) -> Value {
    json!({
        "kind": "status",
        "activity": snapshot.activity,
        "runningMode": snapshot.running_mode.map(Mode::as_str),
        "model": snapshot.model,
        "think": snapshot.think,
        "thinkStyle": format!("{:?}", snapshot.think_style).to_lowercase(),
        "usedTokens": snapshot.used_tokens,
        "windowTokens": snapshot.window_tokens,
        "percent": snapshot.percent,
        "elapsedMs": snapshot.elapsed.as_millis() as u64,
        "rate": snapshot.rate,
        "local": snapshot.local_endpoint,
        "version": snapshot.version,
    })
}

struct GuiFrontend {
    app: AppHandle,
    commands: Rc<RefCell<UnboundedReceiver<GuiCommand>>>,
    deferred: Rc<RefCell<VecDeque<GuiCommand>>>,
    queued: Rc<RefCell<VecDeque<QueuedMessage>>>,
    shared_state: Arc<Mutex<PublicState>>,
}

impl GuiFrontend {
    fn queue_message(&self, text: String, images: Vec<ImageInput>) {
        let count = {
            let mut queue = self.queued.borrow_mut();
            queue.push_back(QueuedMessage { text, images });
            queue.len()
        };
        with_public(&self.shared_state, &self.app, |state| state.queued = count);
        emit(&self.app, json!({ "kind": "queued", "count": count }));
    }

    fn next_command(&self) -> impl std::future::Future<Output = Option<GuiCommand>> + '_ {
        async move {
            let mut receiver = self.commands.borrow_mut();
            receiver.recv().await
        }
    }
}

#[async_trait(?Send)]
impl Frontend for GuiFrontend {
    fn text_round_started(&self, model: &str, tag: usize) {
        emit(
            &self.app,
            json!({ "kind": "round_start", "model": model, "tag": tag }),
        );
    }

    fn text_delta(&self, chunk: &str) {
        emit(&self.app, json!({ "kind": "text_delta", "text": chunk }));
    }

    fn reasoning_delta(&self, chunk: &str) {
        emit(
            &self.app,
            json!({ "kind": "reasoning_delta", "text": chunk }),
        );
    }

    fn tool_call_detected(&self) {}

    fn text_round_finished(&self, status: &str) {
        emit(&self.app, json!({ "kind": "round_end", "status": status }));
    }

    fn live_rate(&self, rate: f64, thinking: bool) {
        emit(
            &self.app,
            json!({ "kind": "live_rate", "rate": rate, "thinking": thinking }),
        );
    }

    fn warning(&self, text: &str) {
        emit(
            &self.app,
            json!({ "kind": "notice", "level": "warning", "text": text }),
        );
    }

    fn info(&self, text: &str) {
        emit(
            &self.app,
            json!({ "kind": "notice", "level": "info", "text": text }),
        );
    }

    fn error(&self, text: &str) {
        emit(
            &self.app,
            json!({ "kind": "notice", "level": "error", "text": text }),
        );
    }

    fn blank_line(&self) {}

    fn round_separator(&self) {}

    fn tool_call(&self, name: &str, arguments: &str) {
        emit(
            &self.app,
            json!({ "kind": "tool_call", "name": name, "arguments": arguments }),
        );
    }

    fn tool_result(&self, summary: &str) {
        emit(
            &self.app,
            json!({ "kind": "tool_result", "summary": summary }),
        );
    }

    fn summary_delta(&self, chunk: &str) {
        emit(&self.app, json!({ "kind": "summary_delta", "text": chunk }));
    }

    fn summary_finished(&self) {
        emit(&self.app, json!({ "kind": "summary_end" }));
    }

    fn compaction_started(&self, estimated_tokens: u64) {
        emit(
            &self.app,
            json!({
                "kind": "notice",
                "level": "info",
                "text": format!("Automatic compaction · ~{estimated_tokens} tokens"),
            }),
        );
    }

    fn compaction_finished(&self, estimated_tokens: u64, compacted_tokens: u64) {
        emit(
            &self.app,
            json!({
                "kind": "notice",
                "level": "info",
                "text": format!(
                    "Compaction complete · context ~{estimated_tokens} → ~{compacted_tokens} tokens"
                ),
            }),
        );
    }

    fn status(&self, snapshot: &StatusSnapshot) {
        emit(&self.app, status_payload(snapshot));
    }

    fn set_title(&self, _title: &str) {}

    fn mode_changed(&self, mode: Mode) {
        with_public(&self.shared_state, &self.app, |state| {
            state.mode = mode.as_str().to_string();
        });
    }

    async fn next_signal(&self, during_tool: bool) -> TurnSignal {
        loop {
            let Some(command) = self.next_command().await else {
                return TurnSignal::Exit;
            };
            match command {
                GuiCommand::Stop => return TurnSignal::Abort,
                GuiCommand::ToggleMode => {
                    if during_tool {
                        self.deferred.borrow_mut().push_back(GuiCommand::ToggleMode);
                        continue;
                    }
                    return TurnSignal::ToggleMode;
                }
                GuiCommand::CycleThink => {
                    if during_tool {
                        self.deferred.borrow_mut().push_back(GuiCommand::CycleThink);
                        continue;
                    }
                    return TurnSignal::CycleThink;
                }
                GuiCommand::Send { text, images } => {
                    self.queue_message(text, images);
                    continue;
                }
                other => {
                    self.deferred.borrow_mut().push_back(other);
                    continue;
                }
            }
        }
    }

    async fn approve(&self, request: ApprovalRequest) -> bool {
        emit(
            &self.app,
            json!({
                "kind": "approval_request",
                "question": request.question,
                "subject": request.subject,
                "approvalKind": format!("{:?}", request.kind).to_lowercase(),
            }),
        );
        let approved = loop {
            let Some(command) = self.next_command().await else {
                break false;
            };
            match command {
                GuiCommand::Approval(approve) => break approve,
                GuiCommand::Stop => break false,
                GuiCommand::Send { text, images } => {
                    self.queue_message(text, images);
                }
                other => self.deferred.borrow_mut().push_back(other),
            }
        };
        emit(
            &self.app,
            json!({ "kind": "approval_closed", "approved": approved }),
        );
        approved
    }

    fn copy_to_clipboard(&self, text: &str) -> Result<String, String> {
        clipboard_copy(text)
    }
}

async fn run_turn(
    app: &AppHandle,
    shared: &Arc<Mutex<PublicState>>,
    agent: &mut Agent,
    frontend: &GuiFrontend,
    queued: &Rc<RefCell<VecDeque<QueuedMessage>>>,
    message: QueuedMessage,
    busy: bool,
) {
    let remaining = queued.borrow().len();
    sync_public(shared, app, agent, busy, remaining);
    emit(app, json!({ "kind": "turn_start" }));
    match agent
        .turn_with_images(&message.text, &message.images, frontend)
        .await
    {
        Ok(()) => emit(app, json!({ "kind": "turn_finished", "ok": true })),
        Err(error) => {
            emit(
                app,
                json!({ "kind": "notice", "level": "error", "text": error.to_string() }),
            );
            emit(
                app,
                json!({ "kind": "turn_finished", "ok": false, "error": error.to_string() }),
            );
        }
    }
    let steering = agent.take_steering();
    agent.apply_steering(frontend, &steering);
    let remaining = queued.borrow().len();
    sync_public(shared, app, agent, remaining > 0, remaining);
    agent.render_ready(frontend);
}

async fn handle_idle(
    app: &AppHandle,
    shared: &Arc<Mutex<PublicState>>,
    agent: &mut Agent,
    frontend: &GuiFrontend,
    queued: &Rc<RefCell<VecDeque<QueuedMessage>>>,
    models_cache: &mut Vec<ModelEntry>,
    command: GuiCommand,
) {
    match command {
        GuiCommand::Send { text, images } => {
            run_turn(
                app,
                shared,
                agent,
                frontend,
                queued,
                QueuedMessage { text, images },
                true,
            )
            .await;
        }
        GuiCommand::Stop | GuiCommand::Approval(_) => {}
        GuiCommand::ToggleMode => {
            agent.toggle_mode(frontend);
            sync_public(shared, app, agent, false, queued.borrow().len());
        }
        GuiCommand::CycleThink => {
            if agent.is_local_endpoint() {
                let allowed = agent.think_cycle_allowed();
                let next = rustagent_core::agent::next_think_level(
                    agent.config.ollama_think.as_deref(),
                    allowed.as_deref(),
                );
                agent.config.ollama_think = next.clone();
                agent.client.ollama_think = next.clone();
                let _ = config::persist_think(
                    agent.config.endpoint_profile,
                    agent.config.ollama_think.as_deref(),
                );
                agent.set_activity(frontend, "Ready", agent.last_rate);
                sync_public(shared, app, agent, false, queued.borrow().len());
                frontend.warning(&format!(
                    "· Thinking: {} · applies to the next request.",
                    agent.think_label_string()
                ));
            } else {
                frontend.warning(
                    "· Ctrl+T only controls thinking with a local Ollama endpoint.",
                );
            }
        }
        GuiCommand::SetThink { level } => {
            agent.config.ollama_think = level.clone();
            agent.client.ollama_think = level.clone();
            if let Err(error) =
                config::persist_think(agent.config.endpoint_profile, level.as_deref())
            {
                frontend.error(&format!("· could not save thinking mode: {error}"));
            }
            agent.set_activity(frontend, "Ready", agent.last_rate);
            sync_public(shared, app, agent, false, queued.borrow().len());
            frontend.warning(&format!(
                "· Thinking: {} · applies to the next request.",
                agent.think_label_string()
            ));
        }
        GuiCommand::SwitchEndpoint(id) => {
            let profile = match EndpointProfile::parse(&id) {
                Ok(profile) => profile,
                Err(error) => {
                    frontend.error(&error.to_string());
                    return;
                }
            };
            let current = agent.config.endpoint_profile;
            if profile == current {
                frontend.info(&format!(
                    "Endpoint {} is already selected.",
                    profile.as_str()
                ));
                return;
            }
            // Remember where we came from so switching back restores that
            // profile's model/think, and persist the destination immediately
            // (the next session starts on it, like the TUI's /endpoint).
            if let Err(error) = config::persist_endpoint(
                current,
                &agent.config.model,
                agent.config.ollama_think.as_deref(),
            ) {
                frontend.warning(&format!("· could not save current endpoint: {error}"));
            }
            let model = config::saved_model_for(profile)
                .unwrap_or_else(|| profile.default_model().to_string());
            let think = config::saved_think_for(profile).or_else(|| profile.default_think());
            if let Err(error) = agent.switch_endpoint(profile, &model, think.clone()) {
                frontend.error(&error.to_string());
                agent.render_ready(frontend);
                return;
            }
            if let Err(error) = config::persist_endpoint(profile, &model, think.as_deref()) {
                frontend.warning(&format!("· could not save endpoint profile: {error}"));
            }
            if profile == EndpointProfile::Ollama {
                agent.client.think_info_for(&model).await;
                if let Some(note) = agent.apply_input_modalities().await {
                    frontend.info(&note);
                }
            }
            if let Some(note) = agent.apply_effective_context_window().await {
                frontend.info(&note);
            }
            match agent.client.list_models().await {
                Ok(models) => {
                    *models_cache = models.clone();
                    publish_models(shared, app, &models);
                    apply_catalog_metadata(app, agent, models_cache);
                }
                Err(error) => {
                    models_cache.clear();
                    publish_models(shared, app, models_cache);
                    frontend.warning(&format!("Could not list models: {error}"));
                }
            }
            frontend.info(&format!(
                "Endpoint switched to {} ({}), model {}.",
                profile.as_str(),
                agent.config.endpoint.trim_end_matches("/chat/completions"),
                agent.config.model
            ));
            sync_public(shared, app, agent, false, queued.borrow().len());
            agent.render_ready(frontend);
        }
        GuiCommand::RefreshModels => match agent.client.list_models().await {
            Ok(models) => {
                *models_cache = models.clone();
                publish_models(shared, app, &models);
                sync_public(shared, app, agent, false, queued.borrow().len());
                frontend.info(&format!("Models refreshed ({}).", models.len()));
            }
            Err(error) => frontend.error(&format!("Could not list models: {error}")),
        },
        GuiCommand::SwitchModel(id) => {
            if !models_cache.iter().any(|entry| entry.id == id) {
                match agent.client.list_models().await {
                    Ok(models) => {
                        *models_cache = models;
                        publish_models(shared, app, models_cache);
                    }
                    Err(error) => {
                        frontend.error(&format!("Could not list models: {error}"));
                        return;
                    }
                }
            }
            let Some(entry) = models_cache
                .iter()
                .find(|entry| entry.id == id)
                .cloned()
            else {
                frontend.error(&format!("Model {id} is not in the catalog."));
                return;
            };
            if entry.id == agent.client.model {
                frontend.info(&format!("Model {} is already selected.", entry.id));
                return;
            }
            let previous = agent.client.model.clone();
            if agent.config.endpoint_profile == EndpointProfile::Ollama {
                match agent.client.unload_ollama_model(&previous).await {
                    Ok(true) => frontend.warning(&format!(
                        "Unloaded previous model {previous}."
                    )),
                    Ok(false) => {}
                    Err(error) => frontend
                        .warning(&format!("Could not unload {previous}: {error}")),
                }
            }
            match agent.switch_model(&entry) {
                Ok(_) => {
                    if agent.config.endpoint_profile == EndpointProfile::Ollama {
                        agent.client.think_info_for(&entry.id).await;
                    }
                    if let Some(note) = agent.apply_effective_context_window().await {
                        frontend.info(&note);
                    }
                    if let Some(note) = agent.apply_input_modalities().await {
                        frontend.info(&note);
                    }
                    if let Err(error) = config::persist_endpoint(
                        agent.config.endpoint_profile,
                        &entry.id,
                        agent.config.ollama_think.as_deref(),
                    ) {
                        frontend.warning(&format!("· could not save default: {error}"));
                    }
                    frontend.info(&format!("Model switched to {}.", entry.id));
                    sync_public(shared, app, agent, false, queued.borrow().len());
                    agent.render_ready(frontend);
                }
                Err(error) => frontend.error(&error.to_string()),
            }
        }
        GuiCommand::NewChat => {
            agent.reset();
            emit(app, json!({ "kind": "chat_reset" }));
            sync_public(shared, app, agent, false, queued.borrow().len());
            agent.render_ready(frontend);
        }
        GuiCommand::SyncState => {
            publish_models(shared, app, models_cache);
            sync_public(shared, app, agent, false, queued.borrow().len());
            agent.render_ready(frontend);
        }
    }
}

fn agent_thread(app: AppHandle, shared: Arc<Mutex<PublicState>>, rx: UnboundedReceiver<GuiCommand>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            emit(
                &app,
                json!({ "kind": "notice", "level": "error", "text": format!("Runtime error: {error}") }),
            );
            return;
        }
    };
    runtime.block_on(async move {
        let notice_app = app.clone();
        rustagent_core::notify::set_sink(Some(Rc::new(move |text: &str| {
            emit(
                &notice_app,
                json!({ "kind": "notice", "level": "warning", "text": text }),
            );
        })));

        if let Ok(root) = std::env::var("RUSTAGENT_GUI_ROOT") {
            let root = root.trim();
            if !root.is_empty() {
                if let Err(error) = std::env::set_current_dir(root) {
                    emit(
                        &app,
                        json!({ "kind": "notice", "level": "warning", "text": format!("Could not enter workspace {root}: {error}") }),
                    );
                }
            }
        }
        let config = match config::load() {
            Ok(config) => config,
            Err(error) => {
                emit(
                    &app,
                    json!({ "kind": "notice", "level": "error", "text": format!("Configuration error: {error}") }),
                );
                return;
            }
        };
        let mut agent = match Agent::new(config).await {
            Ok(agent) => agent,
            Err(error) => {
                emit(
                    &app,
                    json!({ "kind": "notice", "level": "error", "text": format!("Agent error: {error}") }),
                );
                return;
            }
        };
        // Warm the local model's capability snapshot up front, matching the
        // terminal frontend: context window and vision modalities feed the
        // header and the image-attachment gate.
        if agent.is_local_endpoint() && agent.config.endpoint_profile == EndpointProfile::Ollama {
            agent.client.think_info_for(&agent.config.model).await;
            if let Some(note) = agent.apply_effective_context_window().await {
                emit(
                    &app,
                    json!({ "kind": "notice", "level": "info", "text": note }),
                );
            }
            if let Some(note) = agent.apply_input_modalities().await {
                emit(
                    &app,
                    json!({ "kind": "notice", "level": "info", "text": note }),
                );
            }
        }

        let commands = Rc::new(RefCell::new(rx));
        let deferred = Rc::new(RefCell::new(VecDeque::new()));
        let queued = Rc::new(RefCell::new(VecDeque::new()));
        let frontend = GuiFrontend {
            app: app.clone(),
            commands: commands.clone(),
            deferred: deferred.clone(),
            queued: queued.clone(),
            shared_state: shared.clone(),
        };

        let mut models_cache: Vec<ModelEntry> = Vec::new();
        match agent.client.list_models().await {
            Ok(models) => {
                models_cache = models;
                publish_models(&shared, &app, &models_cache);
                apply_catalog_metadata(&app, &mut agent, &models_cache);
            }
            Err(error) => emit(
                &app,
                json!({ "kind": "notice", "level": "warning", "text": format!("Could not list models: {error}") }),
            ),
        }
        sync_public(&shared, &app, &agent, false, 0);
        emit(&app, json!({ "kind": "ready" }));
        agent.render_ready(&frontend);

        loop {
            if let Some(message) = { queued.borrow_mut().pop_front() } {
                run_turn(
                    &app,
                    &shared,
                    &mut agent,
                    &frontend,
                    &queued,
                    message,
                    true,
                )
                .await;
                continue;
            }
            if let Some(command) = { deferred.borrow_mut().pop_front() } {
                handle_idle(
                    &app,
                    &shared,
                    &mut agent,
                    &frontend,
                    &queued,
                    &mut models_cache,
                    command,
                )
                .await;
                continue;
            }
            let command = {
                let mut receiver = commands.borrow_mut();
                receiver.recv().await
            };
            match command {
                Some(command) => {
                    handle_idle(
                        &app,
                        &shared,
                        &mut agent,
                        &frontend,
                        &queued,
                        &mut models_cache,
                        command,
                    )
                    .await;
                }
                None => break,
            }
        }
        agent.close_mcp().await;
    });
}

#[tauri::command]
fn get_state(ctl: State<'_, AppCtl>) -> PublicState {
    ctl.state.lock().unwrap().clone()
}

#[tauri::command]
fn send_message(
    text: String,
    images: Option<Vec<ImagePayload>>,
    ctl: State<'_, AppCtl>,
) -> Result<(), String> {
    let images = images
        .unwrap_or_default()
        .into_iter()
        .map(|image| ImageInput {
            mime: image.mime,
            data_base64: image.data_base64,
        })
        .collect();
    ctl.tx
        .send(GuiCommand::Send { text, images })
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn stop(ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::Stop)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn toggle_mode(ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::ToggleMode)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn cycle_think(ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::CycleThink)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn respond_approval(approve: bool, ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::Approval(approve))
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn switch_model(id: String, ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::SwitchModel(id))
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn refresh_models(ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::RefreshModels)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn switch_endpoint(id: String, ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::SwitchEndpoint(id))
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn new_chat(ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::NewChat)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn copy_to_clipboard(text: String) -> Result<String, String> {
    clipboard_copy(&text)
}

#[tauri::command]
fn set_think(level: Option<String>, ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::SetThink { level })
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn sync_state(ctl: State<'_, AppCtl>) -> Result<(), String> {
    ctl.tx
        .send(GuiCommand::SyncState)
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn read_clipboard() -> Option<ClipboardPayload> {
    if let Some((mime, bytes)) = clipboard_image() {
        return Some(ClipboardPayload {
            kind: "image".to_string(),
            mime: Some(mime),
            data_base64: Some(base64_encode(&bytes)),
            text: None,
        });
    }
    clipboard_text().map(|text| ClipboardPayload {
        kind: "text".to_string(),
        mime: None,
        data_base64: None,
        text: Some(text),
    })
}

fn main() {
    let shared: Arc<Mutex<PublicState>> = Arc::new(Mutex::new(PublicState::default()));
    let (tx, rx) = mpsc::unbounded_channel();
    let shared_for_setup = shared.clone();
    tauri::Builder::default()
        .manage(AppCtl {
            tx,
            state: shared.clone(),
        })
        .setup(move |app| {
            let handle = app.handle().clone();
            let shared = shared_for_setup.clone();
            std::thread::Builder::new()
                .name("rustagent-agent".into())
                .spawn(move || agent_thread(handle, shared, rx))
                .map_err(|error| std::io::Error::other(error.to_string()))?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_state,
            send_message,
            stop,
            toggle_mode,
            cycle_think,
            respond_approval,
            switch_model,
            refresh_models,
            switch_endpoint,
            new_chat,
            set_think,
            sync_state,
            read_clipboard,
            copy_to_clipboard
        ])
        .run(tauri::generate_context!())
        .expect("error while running RustAgent GUI");
}
