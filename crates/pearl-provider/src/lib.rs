//! pearl-provider --- the model provider contract, independent of any wire.
//!
//! The agent loop asks for a completion; a protocol crate translates that
//! request into the endpoint's own shape. Credentials and endpoint routing are
//! here because every protocol needs them; no wire-specific field or DTO is.

pub mod auth;
pub mod dialect;
pub mod effort;
pub mod houses;
pub mod provider;
pub mod sse;
pub mod summary;
pub mod types;

pub use dialect::Dialect;
pub use effort::Effort;
pub use houses::Houses;
pub use provider::{Provider, ProviderError, RefusalKind, streaming_unsupported};
pub use sse::{SseDecoder, SseEvent};
pub use summary::Summary;
pub use types::{
    ChatMessage, Completion, CompletionRequest, Delta, Function, ImagePart, Role, ToolCall,
    ToolSpec, Usage,
};
