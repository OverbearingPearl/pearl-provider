//! provider --- one interface, not one adapter per API.
//!
//! Every backend speaks the same trait. The first implementation is
//! OpenAI-compatible (DeepSeek); a new provider is a new wire under the same
//! interface, not a new shape the loop has to learn.

use thiserror::Error;

use crate::types::{Completion, CompletionRequest, Delta};

/// What kind of refusal an endpoint returned. A protocol crate classifies its
/// own wording into this contract-level vocabulary so callers can react
/// without knowing the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalKind {
    /// The endpoint does not accept the thinking field itself.
    ThinkingField,
    /// The endpoint accepts the field but not this thinking rung.
    ThinkingRung,
    /// The prompt exceeds the endpoint's context window.
    ContextOverflow,
    /// Any other refusal.
    Other,
}

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("transport: {0}")]
    Transport(String),
    #[error("the response had no usable choice")]
    EmptyResponse,
    #[error("decode: {0}")]
    Decode(String),
    /// The endpoint answered, and the answer was no. Its own words are kept:
    /// "the response had no usable choice" is true of a refusal and tells the
    /// human nothing about what to change.
    #[error("refused ({status}): {message}")]
    Refused {
        status: u16,
        message: String,
        kind: RefusalKind,
    },
}

/// Whether a refusal says the endpoint cannot answer a streaming request, so
/// the wire may ask again for one whole answer instead. A 404 or 405 on a
/// streaming path, or a 400/422 that names streaming, is a property of the
/// endpoint; a context-overflow or thinking refusal is not.
pub fn streaming_unsupported(status: u16, message: &str) -> bool {
    match status {
        404 | 405 => true,
        400 | 422 => message.to_lowercase().contains("stream"),
        _ => false,
    }
}

/// A model backend. The loop calls `stream`; it does not know which wire is
/// underneath. Async by trait so a mock can stand in for the network in tests.
///
/// `stream` is the one way to ask: each piece of the answer is handed to
/// `on_delta` as it arrives, and the whole `Completion` comes back at the end.
/// A wire whose endpoint cannot stream answers through an internal fallback:
/// no delta is reported, and the completion has the same shape.
pub trait Provider {
    fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> impl std::future::Future<Output = Result<Completion, ProviderError>> + Send;

    /// The house this provider bills right now. A bill carries this name so a
    /// price can be read with the payer that was in force when the request went
    /// out, not the row selected later at draw time. The default is unnamed:
    /// a mock or a local wire that has no house leaves its bill unpriced by
    /// the snapshot rather than borrowing another house's card.
    fn house(&self) -> String {
        String::new()
    }
}

/// A shared provider is still one provider. Several work lines ask the same
/// endpoint through one handle, so a launch can fork its runner without
/// cloning credentials or choosing a second model.
impl<P: Provider + ?Sized> Provider for std::sync::Arc<P> {
    fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> impl std::future::Future<Output = Result<Completion, ProviderError>> + Send {
        self.as_ref().stream(request, on_delta)
    }

    fn house(&self) -> String {
        self.as_ref().house()
    }
}
