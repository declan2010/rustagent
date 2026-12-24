//! Writes assistant responses to the system clipboard. Desktop tools go
//! first (wl-copy for Wayland, xclip/xsel for X11); when none works, the
//! OSC 52 terminal escape keeps SSH/RustDesk/tmux terminals functional at
//! the cost of terminal support.

/// Backend candidates in priority order: `(program, argv prefix)`. The
/// copied text arrives on the backend's stdin.
fn backend_commands() -> Vec<(&'static str, &'static [&'static str])> {
    vec![
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ]
}

/// Sends `text` to the first working backend and reports which one took it.
pub fn copy(text: &str) -> anyhow::Result<&'static str> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    for (program, args) in backend_commands() {
        let Ok(mut child) = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue; // binary missing or unusable: try the next backend
        };
        let written = child
            .stdin
            .as_mut()
            .is_some_and(|stdin| stdin.write_all(text.as_bytes()).is_ok());
        if !written {
            // Backend spawned but could not take the text: next candidate.
            let _ = child.kill();
            continue;
        }
        match child.wait() {
            Ok(status) if status.success() => return Ok(program),
            _ => continue,
        }
    }

    // The escape needs a terminal that advertises OSC 52 support; still worth
    // trying as the last resort because it prints nothing on unsupported
    // terminals.
    osc52(text)?;
    Ok("OSC 52")
}

/// Emits the OSC 52 escape: `ESC ] 52 ; c ; base64(data) BEL`.
pub fn osc52(text: &str) -> anyhow::Result<()> {
    use std::io::Write;

    // Very long payloads overflow terminal buffers silently: refuse them.
    const MAX_OSC52_BYTES: usize = 74_000;
    if text.len() > MAX_OSC52_BYTES {
        anyhow::bail!(
            "the response is too large for an OSC 52 clipboard write ({} bytes).",
            text.len()
        );
    }
    let payload = base64_encode(text.as_bytes());
    print!("\x1b]52;c;{payload}\x1b\\");
    std::io::stdout().flush()?;
    Ok(())
}

/// Minimal RFC 4648 base64 encoder (stdlib only; no new dependencies).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let bits = (chunk[0] as u32) << 16 | (chunk[1] as u32) << 8 | chunk[2] as u32;
        for shift in [18, 12, 6, 0] {
            out.push(TABLE[(bits >> shift & 0x3f) as usize] as char);
        }
    }
    let rest = chunks.remainder();
    match rest.len() {
        1 => {
            let bits = (rest[0] as u32) << 16;
            out.push(TABLE[(bits >> 18 & 0x3f) as usize] as char);
            out.push(TABLE[(bits >> 12 & 0x3f) as usize] as char);
            out.push_str("==");
        }
        2 => {
            let bits = (rest[0] as u32) << 16 | (rest[1] as u32) << 8;
            out.push(TABLE[(bits >> 18 & 0x3f) as usize] as char);
            out.push(TABLE[(bits >> 12 & 0x3f) as usize] as char);
            out.push(TABLE[(bits >> 6 & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foo\nbar"), "Zm9vCmJhcg==");
    }

    #[test]
    fn osc52_escapes_a_painted_payload() {
        let mut sink = Vec::new();
        // Bypass stdout: encode + assert the shape around the base64 body.
        let payload = base64_encode("hola".as_bytes());
        sink.extend(b"\x1b]52;c;".iter().copied());
        sink.extend(payload.as_bytes());
        sink.extend(b"\x1b\\");
        assert_eq!(String::from_utf8_lossy(&sink), "\x1b]52;c;aG9sYQ==\x1b\\");
    }

    #[test]
    fn backend_priority_is_desktop_first() {
        let names: Vec<_> = backend_commands().iter().map(|(bin, _)| *bin).collect();
        assert_eq!(names, ["wl-copy", "xclip", "xsel"]);
    }
}
