//! Presentation boundary between the shared agent core and its frontends.
//!
//! The TUI and the desktop GUI both implement [`Frontend`]. The core calls the
//! rendering methods from its streaming loop and awaits [`Frontend::next_signal`]
//! (keys in the TUI, queued commands in the GUI) and [`Frontend::approve`]
//! (permission prompts).

use std::time::Duration;

use async_trait::async_trait;

use crate::agent::Mode;

/// What the terminal Ctrl+T cycle / GUI thinking selector resolved to.
pub use crate::agent::next_think_level as default_next_think_level;

/// User control signal observed while the agent is busy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnSignal {
    /// Nothing actionable (the frontend handled it internally, e.g. queued a
    /// submitted prompt).
    None,
    /// Stop the current model response / running terminal command.
    Abort,
    /// The user asked to exit the application.
    Exit,
    /// Build/Plan toggled while a turn was running.
    ToggleMode,
    /// The user asked to cycle the thinking level for the next request.
    CycleThink,
    /// Copy the latest text response to the clipboard.
    CopyLastResponse,
}

/// Permission request shown before a gated tool executes.
#[derive(Clone, Debug)]
pub struct ApprovalRequest {
    /// Human-readable question, e.g. `"Allow this command? "`.
    pub question: String,
    /// The command, skill or MCP tool being approved.
    pub subject: String,
    /// `true` for a gated skill load, `false` for terminal/MCP calls.
    pub kind: ApprovalKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApprovalKind {
    Terminal,
    Skill,
    Mcp,
}

/// Style class for the think indicator in the status row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkStyle {
    Auto,
    Off,
    On,
}

/// Everything a frontend needs to render one status/footer update.
#[derive(Clone, Debug)]
pub struct StatusSnapshot {
    pub activity: String,
    pub running_mode: Option<Mode>,
    pub model: String,
    /// `Some` only for local endpoints; the plain label ("think off", ...).
    pub think: Option<String>,
    pub think_style: ThinkStyle,
    pub used_tokens: u64,
    pub window_tokens: u64,
    pub percent: f64,
    pub elapsed: Duration,
    pub rate: Option<f64>,
    pub root: std::path::PathBuf,
    pub local_endpoint: bool,
    pub version: &'static str,
}

/// Frontend contract consumed by [`crate::agent::Agent`] and the tools.
#[async_trait(?Send)]
pub trait Frontend {
    // ---- transcript / streaming ----
    /// Starts a new assistant response round (`Model · <model> [#<tag>]`).
    fn text_round_started(&self, model: &str, tag: usize);
    /// A chunk of assistant answer text.
    fn text_delta(&self, chunk: &str);
    /// A chunk of model reasoning/thinking text (already filtered for remote
    /// endpoints by the caller).
    fn reasoning_delta(&self, chunk: &str);
    /// The stream produced a tool call; close an open thinking frame.
    fn tool_call_detected(&self);
    /// The round ended with `status` (complete, length cap, interrupted,
    /// incomplete): flush buffered markdown and close the frames.
    fn text_round_finished(&self, status: &str);
    /// Live generation rate for the terminal title / GUI header.
    fn live_rate(&self, rate: f64, thinking: bool);

    // ---- notices ----
    /// Warning / advice line (TUI: warning color, info prefix).
    fn warning(&self, text: &str);
    /// Plain muted informational line.
    fn info(&self, text: &str);
    /// Error line.
    fn error(&self, text: &str);
    /// Blank line closing a block.
    fn blank_line(&self);
    /// Separator between tool rounds.
    fn round_separator(&self);
    /// Styled tool call header.
    fn tool_call(&self, name: &str, arguments: &str);
    /// Styled condensed tool result.
    fn tool_result(&self, summary: &str);
    /// Multi-line compaction summary streaming.
    fn summary_delta(&self, chunk: &str);
    /// Ends a streamed compaction summary.
    fn summary_finished(&self);
    /// Automatic compaction banner.
    fn compaction_started(&self, estimated_tokens: u64);
    /// Automatic compaction result banner.
    fn compaction_finished(&self, estimated_tokens: u64, compacted_tokens: u64);

    // ---- status ----
    /// Render the status/footer row from a fresh snapshot.
    fn status(&self, snapshot: &StatusSnapshot);
    /// Throttled status refresh while a compaction summary streams.
    fn summary_tick(&self, snapshot: &StatusSnapshot) {
        self.status(snapshot);
    }
    /// Set the window/tab title (terminal OSC); GUI may ignore.
    fn set_title(&self, title: &str);
    /// The Build/Plan mode changed while a turn was running.
    fn mode_changed(&self, _mode: Mode) {}

    // ---- input / control ----
    /// Waits for the next control signal. `during_tool` is true while a
    /// long-running terminal command or approval is active (queued prompts stay
    /// queued; the frontend renders its own steering feedback).
    async fn next_signal(&self, during_tool: bool) -> TurnSignal;
    /// Asks the user to approve a gated action.
    async fn approve(&self, request: ApprovalRequest) -> bool;
    /// Copies text to the clipboard; returns the backend name for the notice.
    fn copy_to_clipboard(&self, text: &str) -> Result<String, String>;
    /// Resolves a thinking-level cycle; TUI overrides to update its steering
    /// snapshot, GUI uses the stateless default.
    fn cycle_think(&self, current: Option<&str>, allowed: Option<&[String]>) -> String {
        default_next_think_level(current, allowed).unwrap_or_else(|| "false".to_string())
    }
}

/// A no-op frontend useful for tests and non-interactive runs.
pub struct NullFrontend;

#[async_trait(?Send)]
impl Frontend for NullFrontend {
    fn text_round_started(&self, _model: &str, _tag: usize) {}
    fn text_delta(&self, _chunk: &str) {}
    fn reasoning_delta(&self, _chunk: &str) {}
    fn tool_call_detected(&self) {}
    fn text_round_finished(&self, _status: &str) {}
    fn live_rate(&self, _rate: f64, _thinking: bool) {}
    fn warning(&self, _text: &str) {}
    fn info(&self, _text: &str) {}
    fn error(&self, _text: &str) {}
    fn blank_line(&self) {}
    fn round_separator(&self) {}
    fn tool_call(&self, _name: &str, _arguments: &str) {}
    fn tool_result(&self, _summary: &str) {}
    fn summary_delta(&self, _chunk: &str) {}
    fn summary_finished(&self) {}
    fn compaction_started(&self, _estimated_tokens: u64) {}
    fn compaction_finished(&self, _estimated_tokens: u64, _compacted_tokens: u64) {}
    fn status(&self, _snapshot: &StatusSnapshot) {}
    fn set_title(&self, _title: &str) {}
    async fn next_signal(&self, _during_tool: bool) -> TurnSignal {
        TurnSignal::None
    }
    async fn approve(&self, _request: ApprovalRequest) -> bool {
        true
    }
    fn copy_to_clipboard(&self, _text: &str) -> Result<String, String> {
        Err("clipboard unavailable".to_string())
    }
}
