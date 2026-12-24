//! Thread-local notice sink.
//!
//! The client emits progress and warning notices ("loading model into Ollama",
//! "retrying in 2s", ...) that each frontend needs to display its own way. The
//! frontend installs a sink when it starts; plain `eprintln!` is the fallback
//! when no sink is installed (tests, CLI utilities).

use std::cell::RefCell;
use std::rc::Rc;

thread_local! {
    static SINK: RefCell<Option<Rc<dyn Fn(&str)>>> = const { RefCell::new(None) };
}

/// Installs the sink for the current thread. `None` removes it.
pub fn set_sink(sink: Option<Rc<dyn Fn(&str)>>) {
    SINK.with(|slot| *slot.borrow_mut() = sink);
}

/// Emits one notice to the current thread's sink (or stderr as fallback).
pub fn notice(text: &str) {
    let sink = SINK.with(|slot| slot.borrow().clone());
    match sink {
        Some(sink) => sink(text),
        None => eprintln!("{text}"),
    }
}
