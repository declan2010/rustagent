//! Session processing time. It accumulates only while the agent works and pauses
//! on `Ready`, `Select model`, and `Approval needed`, matching MinAgent.

use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct ProcessingClock {
    state: RefCell<ClockState>,
}

#[derive(Default)]
struct ClockState {
    accumulated: Duration,
    started: Option<Instant>,
}

impl ProcessingClock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start(&self) {
        let mut state = self.state.borrow_mut();
        if state.started.is_none() {
            state.started = Some(Instant::now());
        }
    }

    pub fn pause(&self) {
        let mut state = self.state.borrow_mut();
        if let Some(started) = state.started.take() {
            state.accumulated += started.elapsed();
        }
    }

    pub fn reset(&self) {
        let mut state = self.state.borrow_mut();
        state.accumulated = Duration::ZERO;
        state.started = None;
    }

    pub fn elapsed(&self) -> Duration {
        let state = self.state.borrow();
        state.accumulated
            + state
                .started
                .map(|started| started.elapsed())
                .unwrap_or_default()
    }
}
