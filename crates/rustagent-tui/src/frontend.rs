//! Terminal frontend: implements the core's [`Frontend`] on top of the
//! existing footer, line editor, markdown renderer, colors and clipboard.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use async_trait::async_trait;
use rustagent_core::agent::Mode;
use rustagent_core::frontend::{
    ApprovalRequest, Frontend, StatusSnapshot, TurnSignal, default_next_think_level,
};

use crate::footer::Footer;
use crate::input::{self, Input};
use crate::markdown::MarkdownRenderer;
use crate::prompt::{EditorEvent, Session};
use crate::status::{format_hints, format_status};
use crate::ui;

/// Renderer/stream state for one assistant round (text + reasoning frames).
struct RoundState {
    text_bubble: Rc<RefCell<ui::AssistantBubble>>,
    thinking: Rc<RefCell<ui::AssistantBubble>>,
    thinking_closed: Cell<bool>,
    text_seen: Cell<bool>,
    reasoning_open_line: Cell<bool>,
}

fn reasoning_leaves_line_open(chunk: &str) -> bool {
    !chunk.is_empty() && !chunk.ends_with('\n')
}

pub struct TuiFrontend<'a> {
    footer: &'a Footer,
    input: Option<RefCell<&'a mut Input>>,
    session: Option<RefCell<&'a mut Session>>,
    markdown: RefCell<MarkdownRenderer>,
    round: RefCell<Option<RoundState>>,
}

impl<'a> TuiFrontend<'a> {
    pub fn new(footer: &'a Footer, input: &'a mut Input, session: &'a mut Session) -> Self {
        Self {
            footer,
            input: Some(RefCell::new(input)),
            session: Some(RefCell::new(session)),
            markdown: RefCell::new(MarkdownRenderer::new()),
            round: RefCell::new(None),
        }
    }

    /// Frontend for calls that only render status/notices (no turn input):
    /// mode toggles, model/endpoint switches, compaction commands.
    pub fn status_only(footer: &'a Footer) -> Self {
        Self {
            footer,
            input: None,
            session: None,
            markdown: RefCell::new(MarkdownRenderer::new()),
            round: RefCell::new(None),
        }
    }
}

#[async_trait(?Send)]
impl<'a> Frontend for TuiFrontend<'a> {
    fn text_round_started(&self, model: &str, tag: usize) {
        self.markdown.borrow_mut().end();
        let mut bubble = ui::AssistantBubble::new(format!("Model · {model} [#{tag}]"));
        bubble.set_tag(tag);
        let text_bubble = Rc::new(RefCell::new(bubble));
        let thinking = Rc::new(RefCell::new(ui::AssistantBubble::with_style(
            format!("Thinking · {model}"),
            ui::BubbleStyle::thinking(),
        )));
        let writer = Rc::clone(&text_bubble);
        self.markdown.borrow_mut().set_sink(Some(Box::new(move |text| {
            writer.borrow_mut().write(text);
        })));
        *self.round.borrow_mut() = Some(RoundState {
            text_bubble,
            thinking,
            thinking_closed: Cell::new(false),
            text_seen: Cell::new(false),
            reasoning_open_line: Cell::new(false),
        });
    }

    fn text_delta(&self, chunk: &str) {
        {
            let round = self.round.borrow();
            if let Some(round) = round.as_ref() {
                if !round.text_seen.get() {
                    round.text_seen.set(true);
                    // The first answer chunk hands over from the thinking
                    // frame: close it and leave MinAgent's blank line before
                    // the assistant bubble opens.
                    if !round.thinking_closed.get() {
                        round.thinking.borrow_mut().close("complete");
                        round.thinking_closed.set(true);
                        println!();
                    }
                }
                if round.reasoning_open_line.get() && !chunk.is_empty() {
                    println!();
                }
                round.reasoning_open_line.set(false);
            }
        }
        self.markdown.borrow_mut().write(chunk);
        self.markdown.borrow_mut().flush();
    }

    fn reasoning_delta(&self, chunk: &str) {
        let round = self.round.borrow();
        if let Some(round) = round.as_ref() {
            if round.thinking_closed.get() {
                ui::stream_reasoning(chunk);
                round.reasoning_open_line.set(reasoning_leaves_line_open(chunk));
            } else {
                round.thinking.borrow_mut().write(chunk);
            }
        }
    }

    fn tool_call_detected(&self) {
        let round = self.round.borrow();
        if let Some(round) = round.as_ref()
            && !round.thinking_closed.get()
        {
            round.thinking.borrow_mut().close("complete");
            round.thinking_closed.set(true);
        }
    }

    fn text_round_finished(&self, status: &str) {
        self.markdown.borrow_mut().end();
        self.markdown.borrow_mut().set_sink(None);
        let round = self.round.borrow_mut().take();
        if let Some(round) = round {
            if !round.thinking_closed.get() {
                round.thinking.borrow_mut().close(status);
                round.thinking_closed.set(true);
            }
            round.text_bubble.borrow_mut().close(status);
            if round.reasoning_open_line.get() {
                println!();
            }
        }
    }

    fn live_rate(&self, rate: f64, thinking: bool) {
        if self.footer.should_render() {
            if thinking {
                ui::set_terminal_title(&format!("rustagent · thinking · {rate:.1} tok/s"));
            } else {
                ui::set_terminal_title(&format!("rustagent · generating · {rate:.1} tok/s"));
            }
        }
    }

    fn warning(&self, text: &str) {
        ui::print_info(&ui::warning(text));
    }

    fn info(&self, text: &str) {
        ui::print_info(&ui::muted(text));
    }

    fn error(&self, text: &str) {
        ui::print_error(text);
    }

    fn blank_line(&self) {
        println!();
    }

    fn round_separator(&self) {
        ui::print_round_separator();
    }

    fn tool_call(&self, name: &str, arguments: &str) {
        ui::print_tool_call(name, arguments);
    }

    fn tool_result(&self, summary: &str) {
        ui::print_tool_result(summary);
    }

    fn summary_delta(&self, chunk: &str) {
        ui::stream_text(chunk);
    }

    fn summary_finished(&self) {
        println!();
    }

    fn compaction_started(&self, estimated_tokens: u64) {
        println!(
            "{}",
            ui::magenta_bold(&format!(
                "Automatic compaction · ~{} tokens",
                ui::format_number(estimated_tokens)
            ))
        );
        println!("{}", ui::muted("Summarizing earlier history."));
    }

    fn compaction_finished(&self, estimated_tokens: u64, compacted_tokens: u64) {
        println!(
            "{}",
            ui::cyan(&format!(
                "Compaction complete · context ~{} → ~{} tokens",
                ui::format_number(estimated_tokens),
                ui::format_number(compacted_tokens)
            ))
        );
    }

    fn status(&self, snapshot: &StatusSnapshot) {
        self.footer
            .note(&format_status(snapshot), &format_hints(snapshot));
    }

    fn summary_tick(&self, snapshot: &StatusSnapshot) {
        if self.footer.should_render() {
            self.footer
                .render(&format_status(snapshot), &format_hints(snapshot));
        }
    }

    fn set_title(&self, title: &str) {
        ui::set_terminal_title(title);
    }

    fn mode_changed(&self, mode: Mode) {
        if let Some(session) = &self.session {
            let mut session = session.borrow_mut();
            session.set_prompt(ui::mode_prompt(mode));
            session.render(self.footer);
        }
    }

    async fn next_signal(&self, during_tool: bool) -> TurnSignal {
        let (Some(input_slot), Some(session_slot)) = (&self.input, &self.session) else {
            return TurnSignal::None;
        };
        loop {
            let chunk = {
                let mut input = input_slot.borrow_mut();
                input::read_chunk(&mut **input).await
            };
            let Some((value, bulk, more)) = chunk else {
                tokio::task::yield_now().await;
                continue;
            };
            let event = {
                let mut session = session_slot.borrow_mut();
                let event = session.feed(value, bulk, more);
                if !more {
                    session.render(self.footer);
                }
                event
            };
            match event {
                EditorEvent::None => continue,
                EditorEvent::Abort | EditorEvent::Cancel => return TurnSignal::Abort,
                EditorEvent::Exit => {
                    session_slot.borrow_mut().request_exit();
                    return TurnSignal::Exit;
                }
                EditorEvent::Submit(text) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if matches!(trimmed, "/exit" | "/quit") {
                        let mut session = session_slot.borrow_mut();
                        session.clear_queue();
                        session.request_exit();
                        return TurnSignal::Exit;
                    }
                    session_slot.borrow_mut().queue_submission(text);
                    continue;
                }
                EditorEvent::ToggleMode => {
                    if during_tool {
                        let mut session = session_slot.borrow_mut();
                        let next = session.toggle_steering_mode();
                        session.set_prompt(ui::mode_prompt(next));
                        session.render(self.footer);
                        continue;
                    }
                    session_slot.borrow_mut().toggle_steering_mode();
                    return TurnSignal::ToggleMode;
                }
                EditorEvent::CycleThink => {
                    if during_tool {
                        let level = session_slot.borrow_mut().cycle_steering_think(None);
                        let label = if level == "false" {
                            "off"
                        } else {
                            level.as_str()
                        };
                        ui::print_info(&ui::warning(&format!(
                            "· Thinking: {label} · applies to the next request."
                        )));
                        continue;
                    }
                    return TurnSignal::CycleThink;
                }
                EditorEvent::CopyLastResponse => {
                    if during_tool {
                        continue;
                    }
                    return TurnSignal::CopyLastResponse;
                }
            }
        }
    }

    async fn approve(&self, request: ApprovalRequest) -> bool {
        let (Some(input_slot), Some(session_slot)) = (&self.input, &self.session) else {
            return true;
        };
        let mut session = session_slot.borrow_mut();
        let mut input = input_slot.borrow_mut();
        session
            .read_permission(
                &mut **input,
                self.footer,
                &request.question,
                &request.subject,
            )
            .await
    }

    fn copy_to_clipboard(&self, text: &str) -> Result<String, String> {
        crate::clipboard::copy(text)
            .map(str::to_string)
            .map_err(|error| error.to_string())
    }

    fn cycle_think(&self, current: Option<&str>, allowed: Option<&[String]>) -> String {
        match &self.session {
            Some(session) => session.borrow_mut().cycle_steering_think(allowed),
            None => default_next_think_level(current, allowed)
                .unwrap_or_else(|| "false".to_string()),
        }
    }
}

#[cfg(test)]
mod reasoning_line_tests {
    use super::*;

    #[test]
    fn reasoning_chunks_report_open_lines() {
        assert!(reasoning_leaves_line_open("thinking..."));
        assert!(reasoning_leaves_line_open("line\nmore"));
        assert!(!reasoning_leaves_line_open("closed\n"));
        assert!(!reasoning_leaves_line_open(""));
    }
}
