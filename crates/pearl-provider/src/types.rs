//! types --- the protocol-neutral request and reply shapes.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dialect::Dialect;
use crate::effort::Effort;
use crate::summary::Summary;

/// The role of a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A function the model may call: its name and JSON-encoded arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Function {
    pub name: String,
    pub arguments: String,
}

/// A tool call the model asks for. The `type` is always `function` on the
/// OpenAI-compatible wire, and the same representation is used by the log to
/// remember a call between rounds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: Function,
}

fn function_type() -> String {
    "function".to_string()
}

/// A tool offered to the model: a name, a description, and a JSON schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolSpec {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// The protocol-neutral shape of one picture attached to a message. A wire
/// crate turns it into whatever content block that endpoint understands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImagePart {
    pub label: String,
    pub mime: String,
    pub bytes: Vec<u8>,
}

impl ImagePart {
    pub fn new(
        label: impl Into<String>,
        mime: impl Into<String>,
        bytes: impl Into<Vec<u8>>,
    ) -> Self {
        Self {
            label: label.into(),
            mime: mime.into(),
            bytes: bytes.into(),
        }
    }

    pub fn data(&self) -> String {
        base64(&self.bytes)
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.data())
    }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let a = chunk[0] as u32;
        let b = *chunk.get(1).unwrap_or(&0) as u32;
        let c = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (a << 16) | (b << 8) | c;
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// One chat message. An assistant message may carry tool calls instead of text;
/// a tool message carries the result of one call, keyed by its id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Pictures that travel with this message. Empty for ordinary text.
    pub image_parts: Vec<ImagePart>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    /// Thinking the endpoint returned for an assistant turn. Thinking-mode
    /// endpoints such as DeepSeek require it back on later tool-call turns;
    /// other endpoints never see it.
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            image_parts: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    /// The same message with pictures beside its words. The text keeps its
    /// own part, so a model that reads `图1` has both the name and the pixels.
    pub fn with_images(mut self, parts: Vec<ImagePart>) -> Self {
        self.image_parts = parts;
        self
    }

    /// An assistant message that asks for tool calls.
    pub fn assistant_calls(tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: String::new(),
            image_parts: Vec::new(),
            tool_calls,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    /// A tool message carrying one call's result.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            image_parts: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            reasoning_content: None,
        }
    }

    /// Attach the model's thinking so a thinking-mode endpoint can replay it
    /// on a later tool-call turn.
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }
}

/// A completion request. The model is chosen per request, not stored on the
/// client, so a task can pick its own model. Provider-specific fields are
/// derived by the protocol crate from `effort`, `summary`, `dialect`, and
/// `window`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolSpec>,
    /// How hard to think, when the endpoint has such a knob. `None` leaves the
    /// decision to the endpoint.
    pub effort: Option<Effort>,
    /// Whether to ask for a summary of the thinking along with the answer.
    /// `None` sends nothing and leaves the endpoint's default in charge.
    pub summary: Option<Summary>,
    /// The endpoint's thinking dialect, when one is known.
    pub dialect: Dialect,
    /// The token window the endpoint is believed to have, used by protocols
    /// whose thinking budget must fit under a response ceiling.
    pub window: u32,
}

/// What a request cost, as the provider billed it. `prompt_tokens` is the
/// metered size of everything sent, which is the only honest measure of how
/// full the context is; an estimate is a guess beside it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Money the endpoint reported with the answer, in billionths of a USD.
    /// Only a house that publishes `usage.cost` has one; `None` never means
    /// zero.
    pub cost_nano_usd: Option<u64>,
    /// How much of the prompt the provider served from its cache.
    pub cached_tokens: u32,
}

/// A finished completion: text, or tool calls the loop must execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    pub content: String,
    /// What the model worked out before answering, when the endpoint sends it.
    /// Kept for the human and replayed on later tool-call turns by endpoints
    /// that require it, such as DeepSeek in thinking mode.
    pub reasoning: Option<String>,
    pub model: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
}

impl Completion {
    /// A completion with no tool calls and no billed usage recorded.
    pub fn text(content: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            reasoning: None,
            model: model.into(),
            tool_calls: Vec::new(),
            usage: Usage::default(),
        }
    }

    /// Whether the model is asking for tool calls rather than finishing.
    pub fn wants_tools(&self) -> bool {
        !self.tool_calls.is_empty()
    }
}

/// One piece of an answer as it arrives on a streaming wire. The provider
/// still returns the whole `Completion`; deltas exist for the caller that has
/// to notice the first token or show the words while they are being written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    /// Answer text that arrived.
    Text(String),
    /// Thinking text that arrived.
    Reasoning(String),
    /// A fragment of one tool call: the id and name usually come first, the
    /// arguments in pieces after them. `index` orders the calls in the round.
    ToolCall {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    },
}
