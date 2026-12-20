//! wire --- the neutral request and reply mapped to Anthropic Messages.

use pearl_provider::types::{ChatMessage, CompletionRequest, Function, Role, ToolCall};
use pearl_provider::{Completion, Effort, ImagePart, ProviderError, RefusalKind, Usage};
use serde_json::{Value, json};

/// Build the body sent to `/v1/messages`, asking for a stream when `stream`
/// is true and for one whole body when it is false.
pub fn request_body(request: &CompletionRequest, stream: bool) -> Value {
    let mut system = Vec::new();
    let mut messages = Vec::new();

    for message in &request.messages {
        match message.role {
            Role::System => {
                if !message.content.is_empty() {
                    system.push(message.content.clone());
                }
            }
            Role::User => {
                let mut blocks = Vec::new();
                if !message.content.is_empty() || message.image_parts.is_empty() {
                    blocks.push(json!({"type": "text", "text": message.content}));
                }
                for image in &message.image_parts {
                    blocks.push(image_block(image));
                }
                push_blocks(&mut messages, "user", blocks);
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                if !message.content.is_empty() {
                    blocks.push(json!({"type": "text", "text": message.content}));
                }
                for call in &message.tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.function.name,
                        "input": tool_input(&call.function.arguments),
                    }));
                }
                if !blocks.is_empty() {
                    push_blocks(&mut messages, "assistant", blocks);
                }
            }
            Role::Tool => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                    "content": tool_result_content(message),
                });
                push_blocks(&mut messages, "user", vec![block]);
            }
        }
    }

    let (max_tokens, thinking) = generation_fields(request);
    let mut body = serde_json::Map::new();
    body.insert(String::from("model"), json!(request.model));
    body.insert(String::from("max_tokens"), json!(max_tokens));
    body.insert(String::from("messages"), Value::Array(messages));
    if !system.is_empty() {
        body.insert(String::from("system"), json!(system.join("\n\n")));
    }
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        body.insert(String::from("tools"), Value::Array(tools));
    }
    if let Some(thinking) = thinking {
        body.insert(String::from("thinking"), thinking);
    }
    if stream {
        body.insert(String::from("stream"), json!(true));
    }
    Value::Object(body)
}

fn push_blocks(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(content) = last.get_mut("content").and_then(Value::as_array_mut) {
                content.extend(blocks);
                return;
            }
        }
    }
    messages.push(json!({"role": role, "content": blocks}));
}

fn image_block(image: &ImagePart) -> Value {
    json!({
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": image.mime,
            "data": image.data(),
        },
    })
}

fn tool_result_content(message: &ChatMessage) -> Value {
    if message.image_parts.is_empty() {
        return json!(message.content);
    }
    let mut blocks = vec![json!({"type": "text", "text": message.content})];
    for image in &message.image_parts {
        blocks.push(image_block(image));
    }
    Value::Array(blocks)
}

fn tool_input(arguments: &str) -> Value {
    serde_json::from_str(arguments).unwrap_or_else(|_| json!({}))
}

fn generation_fields(request: &CompletionRequest) -> (u32, Option<Value>) {
    let ceiling = (request.window / 4).max(1_024);
    let max_tokens = ceiling.saturating_mul(2);
    let thinking = match request.effort {
        None | Some(Effort::Off) => None,
        Some(effort) => {
            let asked = budget(effort).min(ceiling);
            Some(json!({"type": "enabled", "budget_tokens": asked}))
        }
    };
    (max_tokens, thinking)
}

fn budget(effort: Effort) -> u32 {
    match effort {
        Effort::Off => 0,
        Effort::Minimal => 1_024,
        Effort::Low => 4_096,
        Effort::Medium => 8_192,
        Effort::High => 16_384,
        Effort::XHigh => 24_576,
        Effort::Max => 32_768,
    }
}

/// Parse a Messages API body into a neutral completion.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| ProviderError::Decode(e.to_string()))?;
    let blocks = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or(ProviderError::EmptyResponse)?;

    let mut content = String::new();
    let mut reasoning = Vec::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        match block
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "text" => {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    content.push_str(text);
                }
            }
            "thinking" => {
                if let Some(text) = block.get("thinking").and_then(Value::as_str) {
                    reasoning.push(text.to_string());
                }
            }
            "tool_use" => {
                let id = block.get("id").and_then(Value::as_str).unwrap_or_default();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                tool_calls.push(ToolCall {
                    id: id.to_string(),
                    kind: String::from("function"),
                    function: Function {
                        name: name.to_string(),
                        arguments: serde_json::to_string(&input)
                            .unwrap_or_else(|_| String::from("{}")),
                    },
                });
            }
            _ => {}
        }
    }

    let usage = value.get("usage").cloned().unwrap_or(Value::Null);
    let usage = Usage {
        prompt_tokens: usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        completion_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cached_tokens: usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cost_nano_usd: usage.get("cost").and_then(nano_usd),
    };
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let reasoning = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning.join("\n"))
    };

    Ok(Completion {
        content,
        reasoning,
        model,
        tool_calls,
        usage,
    })
}

fn nano_usd(value: &Value) -> Option<u64> {
    let n = match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    }?;
    if !n.is_finite() || n < 0.0 {
        return None;
    }
    Some((n * 1e9).round() as u64)
}

/// Classify an Anthropic refusal using this protocol's wording.
pub fn refusal_kind(message: &str) -> RefusalKind {
    let said = message.to_lowercase();
    if names_overflow(&said) {
        return RefusalKind::ContextOverflow;
    }
    if names_thinking(&said) {
        const WHOLE_FIELD: [&str; 6] = [
            "unsupported parameter",
            "unknown parameter",
            "unrecognized",
            "unrecognised",
            "extra inputs",
            "not permitted",
        ];
        if WHOLE_FIELD.iter().any(|w| said.contains(w)) {
            return RefusalKind::ThinkingField;
        }
        return RefusalKind::ThinkingRung;
    }
    RefusalKind::Other
}

fn names_overflow(said: &str) -> bool {
    const SAID: [&str; 6] = [
        "context length",
        "context_length_exceeded",
        "context window",
        "prompt is too long",
        "too many tokens",
        "exceeds the maximum number of tokens",
    ];
    SAID.iter().any(|s| said.contains(s))
}

fn names_thinking(said: &str) -> bool {
    const FIELDS: [&str; 5] = [
        "reasoning_effort",
        "enable_thinking",
        "thinking_budget",
        "budget_tokens",
        "thinking",
    ];
    FIELDS.iter().any(|f| said.contains(f))
}
