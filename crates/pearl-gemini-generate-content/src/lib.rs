//! pearl-gemini-generate-content --- the native Gemini `generateContent` wire
//! for `pearl-provider`.
//!
//! `complete` speaks `generateContent` and `stream` speaks
//! `streamGenerateContent?alt=sse`; both return the same `Completion`.

pub mod generate;
pub mod wire;

pub use generate::{GeminiHouses, GeminiProvider, parse_response};
