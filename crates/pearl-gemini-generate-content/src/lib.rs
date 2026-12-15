//! pearl-gemini-generate-content --- the native Gemini `generateContent` wire
//! for `pearl-provider`.
//!
//! The non-streaming endpoint is used while the provider contract returns one
//! completion; `streamGenerateContent` is left for a streaming contract.

pub mod generate;
pub mod wire;

pub use generate::{GeminiHouses, GeminiProvider, parse_response};
