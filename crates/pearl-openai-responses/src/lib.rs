//! pearl-openai-responses --- the OpenAI Responses API wire for
//! `pearl-provider`.
//!
//! The neutral request is mapped to the Responses API's `input` items and
//! tools, and the response's output items are mapped back to a neutral
//! completion.

pub mod responses;
pub mod wire;

pub use responses::{OpenAiResponsesHouses, OpenAiResponsesProvider, parse_response};
