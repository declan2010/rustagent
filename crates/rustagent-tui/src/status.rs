//! Terminal rendering of the core's [`StatusSnapshot`].
//!
//! The colors, separators, token meter, context-window hints and the running
//! build suffix match the original TUI status/footer row exactly.

use std::time::Duration;

use rustagent_core::frontend::{StatusSnapshot, ThinkStyle};
use rustagent_core::genrate::format_tokens_per_second;

use crate::ui;

fn activity_color(snapshot: &StatusSnapshot, text: &str) -> String {
    if snapshot.activity == "Ready" {
        ui::success_bold(text)
    } else if snapshot.activity == "Approval needed" {
        ui::warning_bold(text)
    } else {
        ui::cyan_bold(text)
    }
}

fn dynamic_suffix(snapshot: &StatusSnapshot) -> String {
    let mut parts = Vec::new();
    if snapshot.elapsed >= Duration::from_secs(1) {
        parts.push(ui::muted(&format!(
            "proc {}",
            ui::format_elapsed(snapshot.elapsed)
        )));
    }
    if let Some(rate) = format_tokens_per_second(snapshot.rate) {
        parts.push(ui::muted(&rate));
    }
    // Always report the running build at the tail of the status row, so the
    // version stays visible even when the session header has scrolled away.
    parts.push(ui::muted(&format!("v{}", snapshot.version)));
    if parts.is_empty() {
        String::new()
    } else {
        format!("{}{}", ui::sep(), parts.join(&ui::sep()))
    }
}

fn status_prefix(snapshot: &StatusSnapshot) -> String {
    let context_color: fn(&str) -> String = if snapshot.percent >= 90.0 {
        ui::error_color
    } else if snapshot.percent >= 75.0 {
        ui::warning
    } else {
        ui::cyan
    };

    let mut parts = Vec::new();
    if let Some(mode) = snapshot.running_mode {
        parts.push(ui::cyan(&format!("Running: {}", mode.as_str())));
    }
    parts.push(ui::magenta_bold(&snapshot.model));
    if let Some(think) = &snapshot.think {
        let styled = match snapshot.think_style {
            ThinkStyle::Auto => ui::muted(think),
            ThinkStyle::Off => ui::success_bold(think),
            ThinkStyle::On => ui::warning_bold(think),
        };
        parts.push(styled);
    }
    parts.push(format!(
        "{}{}",
        ui::pale_bold(&ui::format_number(snapshot.used_tokens)),
        ui::muted(&format!("/{} tokens", ui::format_number(snapshot.window_tokens)))
    ));
    parts.push(context_color(&format!(
        "{:.1}% {}",
        snapshot.percent,
        ui::usage_meter(snapshot.percent, 10)
    )));
    parts.push(activity_color(snapshot, &snapshot.activity));
    parts.join(&ui::sep())
}

pub fn format_status(snapshot: &StatusSnapshot) -> String {
    format!("{}{}", status_prefix(snapshot), dynamic_suffix(snapshot))
}

pub fn format_hints(snapshot: &StatusSnapshot) -> String {
    let path = snapshot.root.display().to_string();
    let local = snapshot.local_endpoint;
    let keys_plain = if local {
        "Tab mode  Ctrl+T think  / commands  Esc stop"
    } else {
        "Tab mode  / commands  Esc stop"
    };
    let keys_styled = if local {
        format!(
            "{} {}  {} {}  {} {}  {} {}",
            ui::warning_bold("Tab"),
            ui::muted("mode"),
            ui::cyan_bold("Ctrl+T"),
            ui::muted("think"),
            ui::magenta_bold("/"),
            ui::muted("commands"),
            ui::warning_bold("Esc"),
            ui::muted("stop")
        )
    } else {
        format!(
            "{} {}  {} {}  {} {}",
            ui::warning_bold("Tab"),
            ui::muted("mode"),
            ui::magenta_bold("/"),
            ui::muted("commands"),
            ui::warning_bold("Esc"),
            ui::muted("stop")
        )
    };
    let keys_width = unicode_width::UnicodeWidthStr::width(keys_plain);
    let path_width = unicode_width::UnicodeWidthStr::width(path.as_str());
    let columns = ui::terminal_columns();
    if keys_width + 2 + path_width <= columns {
        format!("{keys_styled}  {}", ui::yellow(&path))
    } else {
        let budget = columns.saturating_sub(1);
        let mut tail: Vec<char> = Vec::new();
        let mut width = 0;
        for character in path.chars().rev() {
            let character_width =
                unicode_width::UnicodeWidthChar::width(character).unwrap_or(0);
            if width + character_width > budget {
                break;
            }
            tail.push(character);
            width += character_width;
        }
        tail.reverse();
        ui::yellow(&format!("…{}", tail.into_iter().collect::<String>()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn snapshot(elapsed: Duration, rate: Option<f64>) -> StatusSnapshot {
        StatusSnapshot {
            activity: "Ready".to_string(),
            running_mode: None,
            model: "model".to_string(),
            think: None,
            think_style: ThinkStyle::Auto,
            used_tokens: 0,
            window_tokens: 65536,
            percent: 0.0,
            elapsed,
            rate,
            root: PathBuf::from("."),
            local_endpoint: true,
            version: env!("CARGO_PKG_VERSION"),
        }
    }

    #[test]
    fn dynamic_suffix_always_carries_the_build_version() {
        // The status tail must identify the running build even when proc time
        // and the rate meter are absent (fresh prompt, nothing generated yet).
        let tail = dynamic_suffix(&snapshot(Duration::ZERO, None));
        assert!(
            tail.contains(&format!("v{}", env!("CARGO_PKG_VERSION"))),
            "expected the build version in the status tail, got: {tail}"
        );

        let full = dynamic_suffix(&snapshot(Duration::from_secs(65), Some(2.6)));
        assert!(full.contains("proc"));
        assert!(full.contains("t/s"));
        assert!(
            full.contains(&format!("v{}", env!("CARGO_PKG_VERSION"))),
            "expected the build version after proc and rate, got: {full}"
        );
        // Version always closes the status row, after the dynamic parts.
        let version_position = full
            .find(&format!("v{}", env!("CARGO_PKG_VERSION")))
            .expect("version present");
        assert!(full.rfind("proc").unwrap() < version_position);
    }
}
