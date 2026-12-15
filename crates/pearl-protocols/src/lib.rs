//! pearl-protocols --- the protocol selection facade over `pearl-provider`.
//!
//! Executables choose a protocol here and receive a provider that implements
//! the contract. `pearl-runner` and other business crates stay on the contract
//! alone; only the composition root knows which wire is underneath.

use std::path::PathBuf;
use std::str::FromStr;

use pearl_openai_chat_completions::OpenAiHouses;
use pearl_provider::{Completion, CompletionRequest, Provider, ProviderError};

/// The concrete wire a client speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    /// OpenAI-compatible `/chat/completions`.
    OpenAiChatCompletions,
}

impl Protocol {
    /// The name shown in CLI flags and configuration.
    pub fn as_str(self) -> &'static str {
        match self {
            Protocol::OpenAiChatCompletions => "openai-chat-completions",
        }
    }
}

impl FromStr for Protocol {
    type Err = String;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        match word.trim() {
            "openai-chat-completions" => Ok(Protocol::OpenAiChatCompletions),
            other => Err(format!(
                "unknown protocol {other:?}; use openai-chat-completions"
            )),
        }
    }
}

impl std::fmt::Display for Protocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A provider routed through endpoint/key resolution for the selected wire.
pub enum Client<F> {
    OpenAiChatCompletions(OpenAiHouses<F>),
}

impl<F: Fn() -> String> Client<F> {
    pub fn new(protocol: Protocol, launch: impl Into<String>, choose: F) -> Self {
        match protocol {
            Protocol::OpenAiChatCompletions => {
                Self::OpenAiChatCompletions(OpenAiHouses::new(launch, choose))
            }
        }
    }

    pub fn with_authinfo(self, path: Option<PathBuf>) -> Self {
        match self {
            Self::OpenAiChatCompletions(houses) => {
                Self::OpenAiChatCompletions(houses.with_authinfo(path))
            }
        }
    }

    pub fn endpoint(&self) -> String {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.endpoint(),
        }
    }
}

impl<F: Fn() -> String + Sync> Provider for Client<F> {
    async fn complete(&self, request: CompletionRequest) -> Result<Completion, ProviderError> {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.complete(request).await,
        }
    }

    fn house(&self) -> String {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.house(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_names_round_trip() {
        assert_eq!(
            Protocol::from_str("openai-chat-completions").unwrap(),
            Protocol::OpenAiChatCompletions
        );
        assert_eq!(
            Protocol::OpenAiChatCompletions.to_string(),
            "openai-chat-completions"
        );
        assert!(Protocol::from_str("unknown").is_err());
    }
}
