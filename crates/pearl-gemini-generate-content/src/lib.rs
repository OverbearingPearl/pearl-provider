//! pearl-gemini-generate-content --- the native Gemini `generateContent` wire
//! for `pearl-provider`.
//!
//! `stream` speaks `streamGenerateContent?alt=sse` and falls back once to
//! `generateContent` when the streaming endpoint is refused; both return the
//! same `Completion`.

pub mod generate;
pub mod wire;

pub use generate::{GeminiHouses, GeminiProvider, parse_response};
