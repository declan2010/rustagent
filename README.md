# RustAgent

A Rust clone of [MinAgent](../MinAgent): a terminal coding agent for OpenAI-compatible
endpoints and Ollama. Same configuration variables, same streaming semantics (SSE and
Ollama NDJSON), same workspace tools, and the same `proc` / `t/s` status line.

The version from `Cargo.toml` surfaces in the session banner (`RustAgent <version> ·
SESSION`), in `--version` / `--help`, and drives the update checker, so every
release identifies itself on startup.

This is **milestone 1** of the port: the core chat loop, streaming parsers, tool loop,
workspace tools, permissions, manual compaction, the persistent bottom footer with a
raw-mode line editor and message queueing, Ctrl+T think cycling, Ctrl+Y response
copying, Esc interruption, endpoint profiles, skills, MCP, gpt-oss action-tag parsing,
and unit tests are in place. `/init` is not ported yet; image attachments are
supported through the separate desktop GUI (the terminal TUI remains text-only;
see [Desktop GUI](#desktop-gui)).

## Build and run

```sh
cargo build --release
./target/release/rustagent
```

Configuration is read from the process environment and an optional `.env` in the
current directory, `~/.config/rustagent/.env`, or next to the binary. Process
environment wins over `.env`, and a project `.env` wins over the user config, as in
MinAgent.

```sh
cp .env.example .env
# edit .env, then:
cargo run
```

`OPENAI_MODEL` is required. Point `OPENAI_BASE_URL` at any OpenAI-compatible
`/v1` endpoint (llama.cpp, Ollama, vLLM, LM Studio, a cloud bridge, ...). The endpoint
is normalized to `.../chat/completions`; a trailing `/chat/completions` is accepted.

### Running on macOS

RustAgent is portable Rust and builds on Apple silicon and Intel Macs the same way
as on Linux — the raw-input (`termios`), stdin reader (`tokio::io::unix::AsyncFd`,
backed by kqueue on macOS), and `run_terminal` (`sh -c`) code paths are all under
`#[cfg(unix)]`, so no Linux-specific syscall is used.

```sh
# 1. Install Rust (stable) if you don't have it:
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 2. Build:
cd rustagent
cargo build --release
./target/release/rustagent
```

Then configure a backend. The easiest is local Ollama:

```sh
# Install Ollama from https://ollama.com (or `brew install ollama`) and start it,
# then pull a model, e.g.:
ollama pull qwen3:0.6b

# RustAgent reads config from ~/.config/rustagent/.env (or a project .env):
mkdir -p ~/.config/rustagent
cat > ~/.config/rustagent/.env <<'EOF'
RUSTAGENT_OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
OPENAI_MODEL=qwen3:0.6b
OPENAI_CONTEXT_WINDOW=65536
OPENAI_OLLAMA_THINK=low
TERMINAL_MODE=auto
EOF
```

`OPENAI_OLLAMA_THINK` (any of `false`/`low`/`medium`/`high`) routes requests to
Ollama's native `/api/chat` and is required for the Ctrl+T think-level cycle. Leave
it unset to use the OpenAI-compatible `/v1/chat/completions` path (needed for cloud
endpoints without a native Ollama API). See [Configuration](#configuration) for the
full variable list.

### Desktop GUI

RustAgent also ships a separate single-window desktop app that shares the exact
same core (agent loop, model client, tools, MCP, skills, profiles, compaction) as
the terminal TUI. The TUI is unchanged; the GUI is a dedicated window with no tabs
and no browser chrome.

```sh
cargo build --release --workspace
./target/release/rustagent-gui   # or: ./target/release/rustagent --gui
```

- **Shared core layout**: `crates/rustagent-core` (UI-agnostic agent/client/tools),
  `crates/rustagent-tui` (the `rustagent` terminal binary), and
  `crates/rustagent-gui` (Tauri desktop window: WebView2 on Windows, WebKitGTK on
  Linux). The TUI and GUI implement the same `Frontend` trait in the core.
- **Image attachments**: paste with `Ctrl+V` (reads the clipboard image through
  `xclip`/`wl-paste`, so screenshots and copied images work), drag & drop image
  files anywhere on the window, or use the attach button. Images are sent as
  OpenAI-compatible `image_url` data URLs, or Ollama's native `images` array, and
  require a model that declares `image` input (vision); text-only models such as the
  Swift-Qwen4 IQ2_S Magnitude model refuse attachments with a clear notice.
- **Launch rule**: `rustagent --gui` opens the desktop app; `rustagent --tui` (or
  `RUSTAGENT_TUI=1`) forces the terminal UI. With no TTY and a graphical session
  (`DISPLAY`/`WAYLAND_DISPLAY`) the `rustagent` launcher hands off to the GUI; any
  terminal launch or piped/redirected stdin stays on the TUI.
- **Workspace**: the desktop app uses the current directory as the workspace root;
  set `RUSTAGENT_GUI_ROOT=/path/to/project` when launching it from an icon.
- **Endpoint & model selectors**: the header switches the active endpoint profile
  (`ollama`, `strata`, `unsloth`, `openrouter`, `opencode-go`, `cloudflare`,
  `magnitude`) and the model for that endpoint. Switching persists the profile,
  base URL, model and think level to `~/.config/rustagent/.env` exactly like the
  TUI's `/endpoint` and `/model` commands; the previous profile's model/think are
  restored when switching back.
- **Copying**: every assistant response has a `Copy` button, every code block has its
  own `Copy` button, and `Ctrl+Y` copies the latest response (same shortcut as the
  TUI). Text can also be selected normally with the mouse and copied with `Ctrl+C`.
- **Approvals**: gated tools (`TERMINAL_MODE=ask`, `SKILLS_MODE=ask`, `MCP_MODE=ask`)
  show an in-window approval dialog with the same questions as the TUI footer.

Notes:
- Verified on Linux in this repo; macOS compiles on the same Unix paths but has not
  been run end-to-end here. If you hit a macOS-specific issue, report it and it can be
  fixed in the `#[cfg(unix)]` code.
- Apple Terminal and iTerm2 both support the truecolor footer and bracketed paste.


### Releases

Every push to `master` publishes a version automatically (`.github/workflows/release.yml`):
conventional commits decide the bump — `feat:` (and, before 1.0, breaking changes) bump
the minor, anything else bumps the patch — then the workflow updates `Cargo.toml` and
`Cargo.lock`, tags `v<version>`, and creates a GitHub Release listing the commits.
Releases feed the built-in update checker, which prints a notice when a newer release
exists.

## Configuration

The startup banner's `Config` row names the `.env` files that actually
contributed values for the session (`.env + ~/.config/rustagent/.env`, or
`none (environment variables)`), following the first-value-wins precedence:
process environment, project `.env`, `~/.config/rustagent/.env`, `.env` next
to the binary.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL (used directly when no `RUSTAGENT_ENDPOINT_PROFILE` is set, and as a fallback for the profile it matches) |
| `RUSTAGENT_<PROFILE>_BASE_URL` | none for local profiles | Base URL of an endpoint profile: `RUSTAGENT_OLLAMA_BASE_URL`, `RUSTAGENT_STRATA_BASE_URL`, `RUSTAGENT_UNSLOTH_BASE_URL`, `RUSTAGENT_OPENROUTER_BASE_URL`, `RUSTAGENT_CLOUDFLARE_BASE_URL`, `RUSTAGENT_OPENCODE_GO_BASE_URL`, `RUSTAGENT_MAGNITUDE_BASE_URL`. No local address is compiled into the binary |
| `OPENAI_API_KEY` | unset | Bearer token |
| `OPENAI_MODEL` | required | Model identifier |
| `OPENAI_CONTEXT_WINDOW` | `262144` | Context window cap; local Ollama models also clamp to their declared maximum |
| `OPENAI_CONTEXT_WINDOW_CLOUD` | `0` | Fallback context window used on cloud endpoints instead of the base one (`0` = same window everywhere). When the provider's model catalog declares the model's window (e.g. OpenCode Go `limit.context`), the declared window is used as-is and this value only covers endpoints that declare nothing. Cloud prefill runs server-side, so a bigger budget costs no local time |
| `OPENAI_TIMEOUT_MS` | `0` | Request timeout; `0` disables it |
| `OPENAI_MAX_ROUNDS` | `32` | Tool rounds per message; when the budget is exhausted the model must wrap up in text (no tools), instead of the turn failing |
| `OPENAI_RECOVERY_SECONDS` | `240` | Recovery window for unstable endpoints: an error that collapses the stream (a crashed Ollama runner) is retried with 5s/15s/30s waits and then 60s steps while the window lasts, instead of giving up during the model reload |
| `OPENAI_NUM_PREDICT` | `8192` | Cap on generated tokens per response (`max_tokens` on OpenAI-compatible endpoints, `options.num_predict` on the native Ollama path; `0` = unbounded). Without it, a model that never stops streams forever: Ollama's context shift recycles the window and at iGPU decode speeds a runaway turn can burn hours |
| `OPENAI_OLLAMA_THINK` | unset | Enables native `/api/chat` with a think level |
| `OPENAI_INPUT` | `text,image` | Input modalities; local Ollama models override them with their declared capabilities (`vision` → image, `audio` → audio) |
| `TERMINAL_MODE` | `ask` | `auto`, `ask`, or `off`; `off` hides `run_terminal` |
| `SKILLS_MODE` | `off` | `auto`, `ask`, or `off`; discovered `SKILL.md` catalogs enable the `load_skill` tool |
| `MCP_MODE` | `off` | `auto`, `ask`, or `off`; connects the servers in `.rustagent/mcp.json` |

On the native Ollama path (`OPENAI_OLLAMA_THINK` set), RustAgent sends
`options.num_ctx = OPENAI_CONTEXT_WINDOW` so long conversations are not truncated
to Ollama's small default context. Raising the window increases VRAM use; on an
unstable GPU a smaller window may be safer.

The configured window is a **cap**: for local Ollama models the model's declared
maximum (from `/api/show` metadata, fetched with the same cached snapshot as
the think states) clamps it in both directions — a model that only supports
32k never receives a 65k `num_ctx`, and a model that declares 262k keeps the
configured cap as a hardware budget. The banner, the token meter, and the
auto-compaction budget all follow the effective window, and a muted notice
explains the clamp at startup and after `/model` switches. Endpoints without
the snapshot (cloud, non-Ollama) keep the configured value unchanged.

### Endpoint profiles

`/endpoint` (interactive selector with **↑/↓**, or `/endpoint <name|number>`) switches
between profiles. Each profile keeps its own default model and think state persisted in
`~/.config/rustagent/.env`:

| # | Profile | Base URL variable | Transport | Key env |
| --- | --- | --- | --- | --- |
| 1 | `ollama` | `RUSTAGENT_OLLAMA_BASE_URL` | OpenAI-compatible; native `/api/chat` when a think level is set | — |
| 2 | `strata` | `RUSTAGENT_STRATA_BASE_URL` | OpenAI-compatible (`rustingstrata serve`) | `RUSTAGENT_STRATA_*` |
| 3 | `unsloth` | `RUSTAGENT_UNSLOTH_BASE_URL` | OpenAI-compatible (llama.cpp studio) | `RUSTAGENT_UNSLOTH_*` |
| 4 | `openrouter` | `RUSTAGENT_OPENROUTER_BASE_URL` (default `https://openrouter.ai/api/v1`) | OpenAI-compatible | `RUSTAGENT_OPENROUTER_KEY` |
| 5 | `opencode-go` | `RUSTAGENT_OPENCODE_GO_BASE_URL` (default `https://opencode.ai/inference/go/openai/v1`) | OpenAI-compatible | `OPENCODE_API_KEY` |
| 6 | `cloudflare` | `RUSTAGENT_CLOUDFLARE_BASE_URL` | OpenAI-compatible | `RUSTAGENT_CLOUDFLARE_KEY` |
| 7 | `magnitude` | `RUSTAGENT_MAGNITUDE_BASE_URL` | OpenAI-compatible (`magnitude serve`) | `RUSTAGENT_MAGNITUDE_*` |

No endpoint address is compiled into the binary: every profile's URL is read from
`RUSTAGENT_<PROFILE>_BASE_URL` (process environment or any `.env` file), and a
matching `OPENAI_BASE_URL` is used as a fallback when the profile variable is unset.
Pointing a profile at `127.0.0.1`, at a tunnel, or at a server on the LAN is therefore
a config change — no rebuild. A local profile with no URL configured is reported when
it is selected, and the selectors show `set RUSTAGENT_<PROFILE>_BASE_URL` instead of an
address. Example for a GPU box on the LAN:

```sh
RUSTAGENT_OLLAMA_BASE_URL=http://192.168.2.114:11434/v1
RUSTAGENT_STRATA_BASE_URL=http://192.168.2.114:8085/v1
RUSTAGENT_UNSLOTH_BASE_URL=http://192.168.2.114:8888/v1
RUSTAGENT_MAGNITUDE_BASE_URL=http://192.168.2.114:10100/inference/v1
```

Loopback, private/LAN IPs (`10.x`, `172.16-31.x`, `192.168.x`), `.local`/`.lan`
hostnames and single-label hostnames are treated as local endpoints: they use
`OPENAI_CONTEXT_WINDOW` and the local thinking/modality probes. Public hosts use
`OPENAI_CONTEXT_WINDOW_CLOUD`.

Per-profile overrides: `RUSTAGENT_<PROFILE>_MODEL` (default model) and
`RUSTAGENT_<PROFILE>_THINK` (off/on/low/medium/high/auto where the backend supports it);
`RUSTAGENT_ENDPOINT_PROFILE` stores the last selected profile. On Unsloth the thinking
control maps to OpenAI-style `enable_thinking` / `reasoning_effort` fields, so `think`
cycles work the same way as on Ollama. Magnitude maps thinking to `reasoning_effort`
(`off` → `none`, `low` → `low`, `on`/`medium`/`high` → `high`, `xhigh` → `xhigh`); its
server default is `high`, so the profile defaults to `false` (`none`) to keep the measured
fast path. The Magnitude server (`magnitude serve`) must be running on its configured
address.

### Commands

- `/new` — start a new conversation
- `/endpoint [profile]` — switch endpoint profile
- `/model` — list models; `/model <number|name>` switches
- `/think <auto|off|on|low|medium|high>` — set the think level (Ctrl+T cycles)
- `/copy [n]` — copy a model response to the clipboard: the latest when
  `n` is missing, the `[#n]` tagged one otherwise (Ctrl+Y copies the latest)
- `/compact` — summarize earlier history and keep the checkpoint
- `/help` — command list
- `/exit` — quit

## What is implemented

- OpenAI-compatible SSE streaming: content, reasoning deltas, tool-call assembly, usage,
  `[DONE]`, `STREAM_ERROR`/`STREAM_ENDED`/`INVALID_TOOL_CALL` checks.
- Ollama native NDJSON streaming via `OPENAI_OLLAMA_THINK`: `message.thinking`,
  `message.tool_calls`, `done`/`eval_count`, and the repeated-call replacement rules.
- Tool-call id unification across rounds (`unique_tool_call_ids`), so cloud upstreams
  cannot attribute a tool result to the wrong round.
- Tool loop with schema validation, "Did you mean" suggestions, tool-result metadata,
  a 16-calls-per-round limit, and a 32-round safety stop.
- Workspace tools: `read_file`, `list_directory`, `edit_file`, `write_file`,
  `delete_file`, `delete_directory`, `search_files`, `run_terminal`.
- Path sandboxing: writes/edits/deletes/listings/search stay inside the workspace;
  `read_file` accepts an absolute path outside it (explicit user-named reads).
- `run_terminal` permission modes: `auto`, `ask` (y/N prompt), `off` (tool hidden),
  with a 120 s timeout and a 64 KiB output cap.
- Token estimate (UTF-8 bytes ÷ 3) and the per-reading `t/s` meter: the window starts at
  the first streamed delta (excluding prefill) and ends at completion; live values use
  the byte estimate, the final value uses exact `usage.completion_tokens`.
- Manual `/compact` using the MinAgent summary checkpoint format.
- Auto-compaction before the context limit: before each model request, if usage
  crosses `context_window - reserve` (reserve = `min(16384, window/4)`), earlier
  history is summarized with the same checkpoint format and the recent
  `keep_recent` tokens (`min(20000, window/4)`) are kept verbatim. Mirrors
  MinAgent's `compactAutomaticallyIfNeeded` and `findCompactionCutPoint`.
- Build/Plan modes like MinAgent: **Tab** at the prompt toggles between Build
  (all tools) and Plan (read-only: `read_file`, `list_directory`, `search_files`).
  Plan mode advertises only those tools and rejects write/command tool calls with
  `Tool 'X' is unavailable in Plan mode. Switch to Build.`; the system prompt and
  prompt label (`Plan ›` orange / `Build ›` green) switch accordingly, context usage
  is reset, and the footer shows a `Running: Plan/Build` segment when a turn runs in
  a different mode than the selected one.
- `/model` works like MinAgent's: it fetches the API catalog (`GET /models`), and with
  no argument opens an **interactive selector** in the footer — a titled list
  (`┌─ MODELS · N matches`) with a `›` highlight, **↑/↓** to move, **Enter** to
  switch, **Esc** to cancel (mirroring MinAgent's `formatAutocompletePanel`).
  `/model <number|name|prefix>` switches directly. Selection applies the
  catalog entry's context window and input modalities when the API supplies them
  (falling back to the configured defaults), resets context usage, prints fallback
  notices, and **persists `OPENAI_MODEL=<id>` to `~/.config/rustagent/.env` so
  the chosen model becomes the default for future sessions. Prefix matching
  mirrors MinAgent: exact id, else a case-insensitive prefix (`qwen3` → ambiguous
  list), else error. Non-interactive runs fall back to the printed numbered list.
  On a **local Ollama endpoint with an empty catalog**, `/model` pulls a small
  default model (`qwen3:0.6b`) through `POST /api/pull` — sparse progress lines
  (event kinds + every 10% step) — and re-opens the selector with the refreshed
  catalog.
- Persistent bottom footer (ported from MinAgent's scroll-region renderer): truecolor
  status row with model, think level, token usage and a 10-cell meter, activity,
  cumulative `proc` time, and live/final `t/s`; a hints row ending with the workspace
  root path. It clears the screen on start, pins the transcript to a scrolling region,
  redraws every ~100 ms while streaming and every second during silent tools, falls
  back to a plain status line when the output is not a TTY, and resets the region on
  exit.
- GFM table rendering (ported from MinAgent's `markdown-terminal.mjs`): when the model
  emits a Markdown table (`|` header, separator, body rows), it is buffered and
  rendered with aligned columns, `│` cell borders, a `─┼─` separator, and a bold
  cyan header row. Inline Markdown inside cells is stripped. Non-table text still
  streams raw.
- Ctrl+T at the prompt cycles the think states the selected model actually declares.
  The model's Ollama `/api/show` snapshot (cached per model) reports the `thinking`
  capability and the effort levels its chat template declares (`reasoning_effort`,
  e.g. qwen3.8: `xhigh → medium → low`). Models that cannot think keep thinking off
  and Ctrl+T says so; models with a plain template cycle `off ↔ on`; models with
  unknown snapshots use the generic MinAgent cycle (`off → low → medium → high`).
  The level applies to the next request. Only active for local Ollama endpoints;
  cooked REPL otherwise. The `/model` selector marks models without the thinking
  capability as `(no think)`, and switching models prints which levels are valid.
  Because current Ollama builds may not map think levels for native GGUF models
  (the template default applies instead), a one-line warning is printed the first
  time such a level is selected.
- Esc interrupts the current turn: it cancels the in-flight model stream (or the
  running terminal command, which is killed via `kill_on_drop`), prints
  "Response stopped. You can send a new message.", and returns to `Ready`. Typed-ahead
  keys pressed during a turn are preserved for the next prompt.
- Response copying: every text response gets a `[#N]` tag on its bubble title and
  close line; `/copy [n]` or **Ctrl+Y** at the prompt sends that text to the
  system clipboard. Desktop tools are tried first (`wl-copy`, `xclip`, `xsel`)
  and an `OSC 52` escape falls back when none is available (SSH/tmux-friendly).
  Numbers that do not exist select the only response when exactly one exists,
  and list the valid range otherwise. During a streaming turn Ctrl+Y copies the
  last completed response instead of pausing the stream.

## Chat bubbles

Conversation turns render like MinAgent's chat bubbles:

- Your submitted message echoes as a right-aligned **YOU bubble** (magenta
  frame, teal content) — same title, wrap width (66 content columns), and
  padding as MinAgent's `printUserBubble`.
- The model's streamed reply renders inside a left-aligned bubble per round
  (cyan frame, navy background): a `╭─ Model · <name> [#N]` title, word-wrapped
  markdown output, and a closing `╰─ complete · #[N]`/`╰─ interrupted · #[N]`/
  `╰─ incomplete · #[N]` status line. The `[#N]` tag identifies the response
  for `/copy`: only rounds with text count, so tags always line up 1:1 with
  what `/copy N` selects. Rounds that carry only tool calls open no bubble
  and print no tag, and tool results render between the frames.
- Reasoning streams into its own muted frame (`╭─ Thinking · <name>`) that
  wraps the thinking at word boundaries and closes with the round status —
  complete, interrupted, or incomplete — before the answer bubble opens.
  MinAgent prints thinking as plain muted text; the frame keeps the wall of
  thinking separated and readable, and reasoning that arrives after the
  answer started falls back to plain muted output.

## Terminal resize

MinAgent leaves resizes to readline; RustAgent re-renders on its own:

- A resize watcher reports terminal-size changes on the input stream, so the
  footer (scroll region, status, hints, input line) redraws at the new
  geometry immediately — even while idle, without waiting for a keystroke.
- Frames never exceed the live terminal: every bubble row clamps to the
  current width, so a resize mid-stream adapts the frame instead of
  wrapping its rows off-screen. Already-printed history keeps its width
  (terminals cannot reflow past output), and each new frame picks up the
  current terminal.

## Skills

When `SKILLS_MODE` is `auto` or `ask`, rustagent discovers `SKILL.md` files in
the same roots as MinAgent:

- The application directory's `skills/<skill-name>/` and `.agents/skills/<skill-name>/`
- The workspace's `skills/<skill-name>/` and `.agents/skills/<skill-name>/`

Each manifest needs YAML frontmatter with `name` and `description`; the name
must match its directory (lowercase letters, digits, hyphens). Up to 24 valid
skills load (`Feature setup` warnings report the rest and any parsing issues).
The Build system prompt receives the skill catalog bounded to 8 KiB with
descriptions capped at 160 characters, and the model uses one `load_skill`
tool: omit `path` to load the instructions, or set it to read a bundled text
resource. Reads are hardened like MinAgent: no symlinks or hard links, no
escapes outside the skill directory, 64 KiB per skill file and 32 KiB per
resource, UTF-8 only. In `ask`, each load waits for a `[y/N]` approval in the
footer; in `auto` it runs directly; `off` (the default) skips discovery and
hides the tool.

## MCP

When `MCP_MODE` is `auto` or `ask`, rustagent connects the servers configured
in `~/.config/rustagent/mcp.json` (next to rustagent's `.env`; MinAgent keeps
its own next to the app under `.minagent/mcp.json`):

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
      "env": { },
      "cwd": "."
    },
    "remote": {
      "url": "https://example.invalid/mcp",
      "headers": { "Authorization": "Bearer token" }
    }
  }
}
```

Both transports from MinAgent work: stdio servers (spawned with the configured
command/args/env/cwd) and streamable-HTTP servers (JSON responses or SSE event
frames, `Mcp-Session-Id` and `MCP-Protocol-Version` headers, session DELETE on
exit). Each server goes through the `initialize` handshake (protocol versions
2024-11-05 through 2025-11-25), pages `tools/list` (up to 32 tools per
connection), and its instructions join the Build system prompt bounded to
8 KiB. Advertised functions are named `mcp_<server>_<tool>` with a 64-character
cap, keep their input schema (8 KiB each, 64 KiB combined), and run through
`tools/call` with results bounded to 48,000 characters. Limits mirror
MinAgent: 32 servers, 32 tools, 1 MiB config (regular, unlinked file). In
`ask`, every call waits for a `[y/N]` approval showing
`serverName/toolName`; in `auto` calls run directly; `off` (the default) skips
connection entirely. Plan mode never advertises MCP tools. Server images come
back as a one-line omission note because rustagent does not attach image parts
to messages yet.

## Parity status

| Area | Status |
| --- | --- |
| Config variables and precedence | Ported |
| SSE + Ollama NDJSON streaming | Ported |
| Tool loop, validation, unique ids | Ported |
| Workspace tools and permissions | Ported |
| `proc` + `t/s` persistent footer | Ported (truecolor status + hints; non-TTY plain line) |
| Manual `/compact` | Ported (simple checkpoint; no keep-recent cut tuning) |
| Auto-compaction before the context limit | Ported (MinAgent budget + cut point) |
| `/model` catalog, interactive selector, default persistence | Ported (footer panel with ↑/↓/Enter/Esc; prefix match; persists to `~/.config/rustagent/.env`) |
| Endpoint profiles (`/endpoint`) | Ported (`ollama`, `strata`, `unsloth`, `openrouter`, `opencode-go`, `cloudflare`, `magnitude`; per-profile model + think persistence) |
| Response copy (`/copy`, Ctrl+Y, `[#N]` tags) | Ported (clipboard tools with OSC 52 fallback; latest/default and single-response fallbacks) |
| Markdown terminal rendering | Partial: GFM tables are aligned with `│` borders and a bold header (ported from MinAgent); other Markdown stays raw |
| Persistent footer / line editor / message queue | Ported (truecolor footer, raw-mode editor, queued prompts) |
| Esc interruption | Ported (cancels streaming and terminal commands) |
| Build/Plan modes (Tab) | Ported |
| gpt-oss action-tag tool calls | Ported (parses `<|START_ACTION|>`/`<|START_THINKING|>` text tags) |
| Skills discovery and `load_skill` | Ported (`SKILL.md` roots like MinAgent; 24-skill/8 KiB catalog budget; `auto` runs loads, `ask` asks `[y/N]`) |
| MCP client (stdio + HTTP) | Ported (`mcp.json` servers; initialize handshake, paged `tools/list`, `tools/call`; 32-server/32-tool budgets; session DELETE on exit) |
| `/init`, image input | Not ported |
| AGENTS.md loading, evidence ledger | Not ported |

## Tests

```sh
cargo test
```

149 unit tests cover config parsing, endpoint normalization and profiles, token
estimates, the `t/s` meter, the footer (scroll-region rows, styled truncation, the
processing clock), the raw-mode line editor and message queue, Ctrl+T/Ctrl+Y key
events, response copy tagging and selection, clipboard encoding, model-default
persistence, compaction budget/cut point, SSE/NDJSON parsing, gpt-oss action-tag
parsing, unique tool-call ids, tool validation, workspace operations, search,
terminal execution, and a full streaming round trip against a mock HTTP server
(no model required).

## Troubleshooting

- **AMD GPUs under Vulkan, Linux kernel 7.x: the model runner dies mid-prefill with
  `vk::Queue::submit: ErrorDeviceLost` on long prompts** (see llama.cpp #25664).
  The kernel 7.x default `amdgpu.lockup_timeout` is 2 s, and a single large Vulkan
  submit from the fused DeepSeek/MLA prefill path (MoE models such as
  glm-4.7-flash) exceeds it once the prompt passes ~10k tokens; the driver resets
  the device (`The CS has been cancelled because the context is lost. This context
  is innocent.`) and the runner aborts. Repeated requests then fail deterministically.
  Fix: restore the pre-7.x timeouts via the kernel command line — append
  `amdgpu.lockup_timeout=10000,60000,10000,10000` to `GRUB_CMDLINE_LINUX_DEFAULT`,
  run `update-grub` and reboot. Verified as a real fix on a Radeon Renoir iGPU
  (Ryzen 9 5900HX, Mesa RADV 26.2.6, kernel 7.0); `qwen3.8:27b` on the same host
  was never affected.
- With that same hardware, Ollama's host-RAM prompt cache (llama.cpp #16391,
  8192 MiB by default) adds further RADV slowdowns and can crash in the
  idle-slot save path. Setting `Environment=LLAMA_ARG_CACHE_RAM=0` in the
  `ollama` systemd unit disables it (`prompt cache is disabled` appears in the
  server log); prefix reuse inside an active slot keeps working.

## Notes

- The project is intentionally a separate crate so it can evolve without touching the
  Node implementation.
- `run_terminal` executes with the user's permissions; the workspace sandbox applies to
  file tools, not to commands. Use `TERMINAL_MODE=off` or `ask` when in doubt.
