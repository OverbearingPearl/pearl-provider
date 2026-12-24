//! wire --- how an intent becomes the fields a house actually reads on the
//! OpenAI-compatible `/chat/completions` wire.
//!
//! The human picks a rung on one ladder. Every house spells thinking
//! differently, and a rung spelled in the wrong dialect is not a weaker
//! setting -- it is a field the endpoint ignores or refuses. This is the only
//! place that translation lives, so the ladder and the request cannot
//! disagree about what a word means.

use pearl_provider::{
    ChatMessage, CompletionRequest, Dialect, Effort, RefusalKind, Role, ToolSpec,
};
use serde::{Serialize, Serializer};
use serde_json::{Map, Value, json};

/// The word for `reasoning_effort`, when this dialect uses that field at all.
pub fn effort_word(dialect: Dialect, effort: Option<Effort>) -> Option<String> {
    if dialect != Dialect::OpenAi {
        return None;
    }
    effort.map(|e| match e {
        Effort::Off => String::from("none"),
        other => String::from(other.as_str()),
    })
}

/// How much of a ladder one refusal takes with it.
///
/// The distinction is the whole difference between learning one thing and
/// learning five: an endpoint that does not know the field has rejected every
/// rung at once, and retrying `medium` after `high` was refused only earns
/// the same 400 in another spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Width {
    /// The field itself is not known here: no rung can be sent.
    Field,
    /// The field is understood and this value is not: one rung is gone.
    Rung,
}

/// Read a refusal for what it actually rejected. The narrow reading is the
/// default -- an unrecognised sentence is one rung's fault, not a ladder's --
/// because being wrong narrowly costs one more round trip and being wrong
/// widely throws away a setting the endpoint would have honoured.
pub fn refusal_width(message: &str) -> Width {
    let said = message.to_lowercase();
    const WHOLE_FIELD: [&str; 6] = [
        "unsupported parameter",
        "unknown parameter",
        "unrecognized",
        "unrecognised",
        "extra inputs",
        "not permitted",
    ];
    if WHOLE_FIELD.iter().any(|w| said.contains(w)) {
        Width::Field
    } else {
        Width::Rung
    }
}

/// Classify an endpoint refusal using the wording this wire family uses.
pub fn refusal_kind(message: &str) -> RefusalKind {
    if names_thinking(message) {
        if refusal_width(message) == Width::Field {
            RefusalKind::ThinkingField
        } else {
            RefusalKind::ThinkingRung
        }
    } else if names_overflow(message) {
        RefusalKind::ContextOverflow
    } else {
        RefusalKind::Other
    }
}

/// Whether a refusal is about the thinking field rather than the request as a
/// whole. The words are the houses' own names for it.
fn names_thinking(message: &str) -> bool {
    const FIELDS: [&str; 5] = [
        "reasoning_effort",
        "enable_thinking",
        "thinking_budget",
        "budget_tokens",
        "thinking",
    ];
    FIELDS.iter().any(|f| message.contains(f))
}

/// Whether a refusal says the prompt does not fit the endpoint's window.
fn names_overflow(message: &str) -> bool {
    const SAID: [&str; 6] = [
        "context length",
        "context_length_exceeded",
        "context window",
        "prompt is too long",
        "too many tokens",
        "exceeds the maximum number of tokens",
    ];
    SAID.iter().any(|s| message.contains(s))
}

/// The extra body fields this dialect needs. `None` means the request needs
/// nothing beyond what it already carries -- which is what `auto` always
/// means, and what a dialect with no rungs means at every rung.
pub fn thinking_fields(
    dialect: Dialect,
    effort: Option<Effort>,
    window: u32,
) -> Option<Map<String, Value>> {
    thinking_fields_for(dialect, "", effort, window)
}

/// The same translation, with the model id in hand for the one dialect whose
/// effort field is model-specific. A `deepseek-v4*` or `deepseek-flash*` model
/// takes a strength word beside the toggle; older DeepSeek models take only
/// the toggle, and an unknown/empty model name is treated as the newer shape
/// so a direct caller still gets a usable field map.
pub fn thinking_fields_for(
    dialect: Dialect,
    model: &str,
    effort: Option<Effort>,
    window: u32,
) -> Option<Map<String, Value>> {
    let e = effort?;
    let mut m = Map::new();
    match dialect {
        // `reasoning_effort` carries it; nothing else to say.
        Dialect::OpenAi => return None,
        // The model id decides. Sending a field would be a guess about a
        // house that has told us it does not take one.
        Dialect::Silent => return None,
        Dialect::DeepSeek => {
            if e == Effort::Off {
                m.insert(String::from("thinking"), json!({ "type": "disabled" }));
            } else {
                m.insert(String::from("thinking"), json!({ "type": "enabled" }));
                // DeepSeek rejects the word `off` as a reasoning_effort, so
                // off is expressed only by the thinking toggle above. Older
                // DeepSeek models take the toggle without a strength word.
                let slug = model
                    .rsplit('/')
                    .next()
                    .unwrap_or(model)
                    .split('@')
                    .next()
                    .unwrap_or(model)
                    .to_ascii_lowercase();
                if slug.is_empty()
                    || slug.starts_with("deepseek-v4")
                    || slug.starts_with("deepseek-flash")
                {
                    m.insert(String::from("reasoning_effort"), json!(e.as_str()));
                }
            }
        }
        Dialect::Qwen => {
            if e == Effort::Off {
                m.insert(String::from("enable_thinking"), json!(false));
            } else {
                m.insert(String::from("enable_thinking"), json!(true));
                m.insert(String::from("thinking_budget"), json!(budget(e)));
            }
        }
        Dialect::Glm => {
            let kind = if e == Effort::Off {
                "disabled"
            } else {
                "enabled"
            };
            m.insert(String::from("thinking"), json!({ "type": kind }));
        }
        Dialect::Anthropic => {
            if e != Effort::Off {
                // Anthropic wants `max_tokens` on every request and a budget
                // that leaves room under it, so the ceiling is ours to
                // respect. Without one, a high rung would be refused for
                // arithmetic and filed as a model that cannot think hard --
                // the ladder blaming the endpoint for our own sum.
                let ceiling = (window / 4).max(1_024);
                let asked = budget(e).min(ceiling);
                m.insert(String::from("max_tokens"), json!(ceiling * 2));
                m.insert(
                    String::from("thinking"),
                    json!({ "type": "enabled", "budget_tokens": asked }),
                );
            }
        }
    }
    if m.is_empty() { None } else { Some(m) }
}

/// A token budget for a rung, for the houses that ask for a number rather
/// than a word. The numbers are round and generous rather than tuned: they
/// are a starting point a house's own limits will clip, not a claim about
/// how much thinking a task needs.
fn budget(e: Effort) -> u32 {
    match e {
        Effort::Off => 0,
        Effort::Minimal => 1_024,
        Effort::Low => 4_096,
        Effort::Medium => 8_192,
        Effort::High => 16_384,
        Effort::XHigh => 24_576,
        Effort::Max => 32_768,
    }
}

/// The body of a `/chat/completions` request, built from the neutral request.
///
/// Kept separate from the HTTP client so the wire shape is tested without a
/// network.
#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
    /// Ask the endpoint for a final chunk carrying usage. Servers that do not
    /// know the field are retried without it by the streaming client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stream_options: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    /// Fields a house wants that the compatibility layer does not name:
    /// `enable_thinking`, `thinking`, a budget. Merged into the body as it
    /// stands, because the alternative is a field per vendor on a struct
    /// every provider shares.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    extra: Option<Map<String, Value>>,
}

impl<'a> WireRequest<'a> {
    fn from_request(request: &'a CompletionRequest, stream: bool) -> Self {
        Self {
            model: &request.model,
            messages: request
                .messages
                .iter()
                .map(|message| {
                    let replay = request.dialect.replays_reasoning(&request.model);
                    WireMessage {
                        message,
                        send_reasoning: replay,
                        fill_empty_reasoning: replay,
                    }
                })
                .collect(),
            stream,
            stream_options: stream.then(|| json!({ "include_usage": true })),
            tools: request.tools.iter().map(WireTool).collect(),
            reasoning_effort: effort_word(request.dialect, request.effort),
            extra: thinking_fields_for(
                request.dialect,
                &request.model,
                request.effort,
                request.window,
            ),
        }
    }
}

/// One tool in the shape `/chat/completions` reads.
struct WireTool<'a>(&'a ToolSpec);

impl Serialize for WireTool<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        #[derive(Serialize)]
        struct Function<'a> {
            name: &'a str,
            description: &'a str,
            parameters: &'a Value,
        }
        #[derive(Serialize)]
        struct Wire<'a> {
            #[serde(rename = "type")]
            kind: &'static str,
            function: Function<'a>,
        }
        Wire {
            kind: "function",
            function: Function {
                name: &self.0.name,
                description: &self.0.description,
                parameters: &self.0.parameters,
            },
        }
        .serialize(serializer)
    }
}

/// One message in the shape `/chat/completions` reads: text stays a string,
/// pictures become content parts beside the text.
struct WireMessage<'a> {
    message: &'a ChatMessage,
    /// Thinking-mode endpoints require prior thinking to be echoed back.
    send_reasoning: bool,
    /// DeepSeek rejects a tool-call turn with no `reasoning_content` field at
    /// all; an empty string is accepted and costs no prompt tokens.
    fill_empty_reasoning: bool,
}

impl Serialize for WireMessage<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeMap;
        let message = self.message;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("role", &message.role)?;
        if message.image_parts.is_empty() {
            map.serialize_entry("content", &message.content)?;
        } else {
            let mut parts = Vec::with_capacity(message.image_parts.len() + 1);
            parts.push(json!({ "type": "text", "text": message.content }));
            for part in &message.image_parts {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": part.data_url() },
                }));
            }
            map.serialize_entry("content", &parts)?;
        }
        if !message.tool_calls.is_empty() {
            map.serialize_entry("tool_calls", &message.tool_calls)?;
        }
        if let Some(id) = &message.tool_call_id {
            map.serialize_entry("tool_call_id", id)?;
        }
        if self.send_reasoning && message.role == Role::Assistant {
            if let Some(reasoning) = &message.reasoning_content {
                map.serialize_entry("reasoning_content", reasoning)?;
            } else if self.fill_empty_reasoning && !message.tool_calls.is_empty() {
                map.serialize_entry("reasoning_content", "")?;
            }
        }
        map.end()
    }
}

/// Build the JSON body sent to `/chat/completions`, asking for a stream when
/// `stream` is true and for one whole body when it is false.
pub fn request_body(request: &CompletionRequest, stream: bool) -> Result<Value, serde_json::Error> {
    serde_json::to_value(WireRequest::from_request(request, stream))
}

/// Serialize messages in their `/chat/completions` wire shape. Used by tests
/// and callers that need to inspect the exact messages that will be sent.
pub fn messages_json(messages: &[ChatMessage]) -> Result<String, serde_json::Error> {
    let wrapped: Vec<WireMessage> = messages
        .iter()
        .map(|message| WireMessage {
            message,
            send_reasoning: true,
            fill_empty_reasoning: false,
        })
        .collect();
    serde_json::to_string(&wrapped)
}
