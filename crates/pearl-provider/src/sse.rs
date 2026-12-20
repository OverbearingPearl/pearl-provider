//! sse --- splitting a Server-Sent Events stream into events.
//!
//! The wires that stream all frame their answers as SSE, but their payloads
//! differ; only the frame is shared. This decoder owns the frame: bytes in,
//! complete events out, with arbitrary chunk boundaries tolerated because a
//! read can end in the middle of a UTF-8 character, a line, or an event.

/// One dispatched event: the optional `event:` name and the joined `data:`
/// payload. Comments and blank lines are framing, not events.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental decoder: feed bytes with `push`, flush the tail with `finish`.
#[derive(Debug, Default)]
pub struct SseDecoder {
    line: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one read's bytes; complete events are appended to `out`.
    pub fn push(&mut self, chunk: &[u8], out: &mut Vec<SseEvent>) {
        for &byte in chunk {
            if byte == b'\n' {
                self.end_line(out);
            } else if byte != b'\r' {
                self.line.push(byte);
            }
        }
    }

    /// Flush at end of stream. A server that omits the final blank line still
    /// emits the event it has: a dropped last chunk is a wrong completion.
    pub fn finish(&mut self, out: &mut Vec<SseEvent>) {
        if !self.line.is_empty() {
            self.end_line(out);
        }
        self.dispatch(out);
    }

    fn end_line(&mut self, out: &mut Vec<SseEvent>) {
        if self.line.is_empty() {
            self.dispatch(out);
            return;
        }
        let line = String::from_utf8_lossy(&self.line).into_owned();
        self.line.clear();
        if let Some(rest) = line.strip_prefix("data:") {
            self.data
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if let Some(rest) = line.strip_prefix("event:") {
            self.event = Some(rest.trim().to_string());
        }
        // `id:`, `retry:` and comments (`:`) carry nothing the contract reads.
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        if self.data.is_empty() {
            self.event = None;
            return;
        }
        let data = self.data.join("\n");
        self.data.clear();
        let event = self.event.take();
        out.push(SseEvent { event, data });
    }
}
