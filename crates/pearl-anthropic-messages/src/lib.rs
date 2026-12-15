//! pearl-anthropic-messages --- the Anthropic Messages API wire for
//! `pearl-provider`.
//!
//! System messages become the top-level `system` field; neutral messages become
//! Anthropic content blocks, and tool calls and results keep their ids.

pub mod messages;
pub mod wire;

pub use messages::{AnthropicHouses, AnthropicProvider, parse_response};
