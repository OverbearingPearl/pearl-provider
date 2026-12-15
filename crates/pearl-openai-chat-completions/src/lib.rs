//! pearl-openai-chat-completions --- the OpenAI-compatible `/chat/completions`
//! wire for `pearl-provider`.
//!
//! The neutral request is turned into this endpoint's fields, the reply is
//! parsed back into a neutral completion, and all OpenAI-compatible thinking
//! dialects live in `wire`.

pub mod openai;
pub mod wire;

pub use openai::{OpenAiHouses, OpenAiProvider, parse_response};
