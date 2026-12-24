//! Shared, UI-agnostic core of RustAgent.
//!
//! The terminal frontend (`rustagent-tui` / binary `rustagent`) and the desktop
//! GUI (`rustagent-gui`) both drive the same [`agent::Agent`], [`openai::Client`],
//! tools, MCP client, skills and configuration. Frontends implement
//! [`frontend::Frontend`] to render streaming output and collect user input.

pub mod agent;
pub mod clock;
pub mod config;
pub mod context;
pub mod frontend;
pub mod genrate;
pub mod mcp;
pub mod notify;
pub mod openai;
pub mod skills;
pub mod tools;
pub mod types;
pub mod update;
