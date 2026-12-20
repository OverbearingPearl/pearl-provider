//! pearl-protocols --- the protocol selection facade over `pearl-provider`.
//!
//! Executables choose a protocol here and receive a provider that implements
//! the contract. `pearl-runner` and other business crates stay on the contract
//! alone; only the composition root knows which wire is underneath.

use std::path::PathBuf;
use std::str::FromStr;

use pearl_anthropic_messages::AnthropicHouses;
use pearl_gemini_generate_content::GeminiHouses;
use pearl_openai_chat_completions::OpenAiHouses;
use pearl_openai_responses::OpenAiResponsesHouses;
use pearl_provider::{Completion, CompletionRequest, Delta, Provider, ProviderError};

/// The concrete wire a client speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    /// OpenAI-compatible `/chat/completions`.
    OpenAiChatCompletions,
    /// OpenAI Responses API `/responses`.
    OpenAiResponses,
    /// Anthropic Messages API `/v1/messages`.
    AnthropicMessages,
    /// Native Gemini `generateContent`.
    GeminiGenerateContent,
}

impl Protocol {
    /// The name shown in CLI flags and configuration.
    pub fn as_str(self) -> &'static str {
        match self {
            Protocol::OpenAiChatCompletions => "openai-chat-completions",
            Protocol::OpenAiResponses => "openai-responses",
            Protocol::AnthropicMessages => "anthropic-messages",
            Protocol::GeminiGenerateContent => "gemini-generate-content",
        }
    }
}

impl FromStr for Protocol {
    type Err = String;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        match word.trim() {
            "openai-chat-completions" => Ok(Protocol::OpenAiChatCompletions),
            "openai-responses" => Ok(Protocol::OpenAiResponses),
            "anthropic-messages" | "anthropic" => Ok(Protocol::AnthropicMessages),
            "gemini-generate-content" | "gemini" => Ok(Protocol::GeminiGenerateContent),
            other => Err(format!(
                "unknown protocol {other:?}; use openai-chat-completions, openai-responses, anthropic-messages, or gemini-generate-content"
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
    OpenAiResponses(OpenAiResponsesHouses<F>),
    AnthropicMessages(AnthropicHouses<F>),
    GeminiGenerateContent(GeminiHouses<F>),
}

impl<F: Fn() -> String> Client<F> {
    pub fn new(protocol: Protocol, launch: impl Into<String>, choose: F) -> Self {
        match protocol {
            Protocol::OpenAiChatCompletions => {
                Self::OpenAiChatCompletions(OpenAiHouses::new(launch, choose))
            }
            Protocol::OpenAiResponses => {
                Self::OpenAiResponses(OpenAiResponsesHouses::new(launch, choose))
            }
            Protocol::AnthropicMessages => {
                Self::AnthropicMessages(AnthropicHouses::new(launch, choose))
            }
            Protocol::GeminiGenerateContent => {
                Self::GeminiGenerateContent(GeminiHouses::new(launch, choose))
            }
        }
    }

    pub fn with_authinfo(self, path: Option<PathBuf>) -> Self {
        match self {
            Self::OpenAiChatCompletions(houses) => {
                Self::OpenAiChatCompletions(houses.with_authinfo(path))
            }
            Self::OpenAiResponses(houses) => Self::OpenAiResponses(houses.with_authinfo(path)),
            Self::AnthropicMessages(houses) => Self::AnthropicMessages(houses.with_authinfo(path)),
            Self::GeminiGenerateContent(houses) => {
                Self::GeminiGenerateContent(houses.with_authinfo(path))
            }
        }
    }

    pub fn endpoint(&self) -> String {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.endpoint(),
            Self::OpenAiResponses(houses) => houses.endpoint(),
            Self::AnthropicMessages(houses) => houses.endpoint(),
            Self::GeminiGenerateContent(houses) => houses.endpoint(),
        }
    }
}

impl<F: Fn() -> String + Sync> Provider for Client<F> {
    async fn complete(&self, request: CompletionRequest) -> Result<Completion, ProviderError> {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.complete(request).await,
            Self::OpenAiResponses(houses) => houses.complete(request).await,
            Self::AnthropicMessages(houses) => houses.complete(request).await,
            Self::GeminiGenerateContent(houses) => houses.complete(request).await,
        }
    }

    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.stream(request, on_delta).await,
            Self::OpenAiResponses(houses) => houses.stream(request, on_delta).await,
            Self::AnthropicMessages(houses) => houses.stream(request, on_delta).await,
            Self::GeminiGenerateContent(houses) => houses.stream(request, on_delta).await,
        }
    }

    fn house(&self) -> String {
        match self {
            Self::OpenAiChatCompletions(houses) => houses.house(),
            Self::OpenAiResponses(houses) => houses.house(),
            Self::AnthropicMessages(houses) => houses.house(),
            Self::GeminiGenerateContent(houses) => houses.house(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_names_round_trip() {
        for (word, protocol) in [
            ("openai-chat-completions", Protocol::OpenAiChatCompletions),
            ("openai-responses", Protocol::OpenAiResponses),
            ("anthropic-messages", Protocol::AnthropicMessages),
            ("gemini-generate-content", Protocol::GeminiGenerateContent),
            ("anthropic", Protocol::AnthropicMessages),
            ("gemini", Protocol::GeminiGenerateContent),
        ] {
            assert_eq!(Protocol::from_str(word).unwrap(), protocol);
        }
        assert_eq!(Protocol::OpenAiResponses.to_string(), "openai-responses");
        assert_eq!(
            Protocol::AnthropicMessages.to_string(),
            "anthropic-messages"
        );
        assert_eq!(
            Protocol::GeminiGenerateContent.to_string(),
            "gemini-generate-content"
        );
        assert!(Protocol::from_str("unknown").is_err());
    }

    #[test]
    fn protocol_endpoints_are_canonical() {
        let url = "https://example.test/v1";
        assert_eq!(
            Client::new(Protocol::OpenAiChatCompletions, url, String::new).endpoint(),
            "https://example.test/v1"
        );
        assert_eq!(
            Client::new(Protocol::OpenAiResponses, url, String::new).endpoint(),
            "https://example.test/v1"
        );
        assert_eq!(
            Client::new(Protocol::AnthropicMessages, url, String::new).endpoint(),
            "https://example.test/v1"
        );
        assert_eq!(
            Client::new(Protocol::GeminiGenerateContent, url, String::new).endpoint(),
            "https://example.test/v1"
        );
    }
}
