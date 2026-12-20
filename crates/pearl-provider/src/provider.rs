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

/// A model backend. The loop calls `complete`; it does not know which wire is
/// underneath. Async by trait so a mock can stand in for the network in tests.
pub trait Provider {
    fn complete(
        &self,
        request: CompletionRequest,
    ) -> impl std::future::Future<Output = Result<Completion, ProviderError>> + Send;

    /// The same request answered as it arrives: each piece is handed to
    /// `on_delta`, and the whole `Completion` is still returned at the end.
    /// A wire that streams forces its streaming path here regardless of
    /// `request.stream`.
    ///
    /// The default is a provider that answers whole: no delta is reported and
    /// `complete` stands in. A real wire overrides this; a mock that only
    /// wants to answer whole does not have to.
    fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> impl std::future::Future<Output = Result<Completion, ProviderError>> + Send {
        let _ = on_delta;
        self.complete(request)
    }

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
    fn complete(
        &self,
        request: CompletionRequest,
    ) -> impl std::future::Future<Output = Result<Completion, ProviderError>> + Send {
        self.as_ref().complete(request)
    }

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
