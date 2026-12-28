//! wire --- the neutrals to the OpenAI Responses API's request shape.

use pearl_provider::types::{ChatMessage, CompletionRequest, Function, Role, ToolCall};
use pearl_provider::{Completion, Effort, ProviderError, RefusalKind, Usage};
use serde_json::{Value, json};

/// Build the body sent to `/responses`, asking for a stream when `stream` is
/// true and for one whole body when it is false.
pub fn request_body(request: &CompletionRequest, stream: bool) -> Value {
    let mut body = serde_json::Map::new();
    body.insert(String::from("model"), json!(request.model));
    body.insert(
        String::from("input"),
        Value::Array(input_items(&request.messages)),
    );

    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect();
        body.insert(String::from("tools"), Value::Array(tools));
    }

    let effort = effort_word(request.effort);
    let summary = request.summary.map(|s| s.as_str());
    if effort.is_some() || summary.is_some() {
        let mut reasoning = serde_json::Map::new();
        if let Some(effort) = effort {
            reasoning.insert(String::from("effort"), json!(effort));
        }
        if let Some(summary) = summary {
            reasoning.insert(String::from("summary"), json!(summary));
        }
        body.insert(String::from("reasoning"), Value::Object(reasoning));
    }

    if stream {
        body.insert(String::from("stream"), json!(true));
    }

    Value::Object(body)
}

fn input_items(messages: &[ChatMessage]) -> Vec<Value> {
    let mut items = Vec::new();
    for message in messages {
        match message.role {
            Role::System => items.push(json!({
                "role": "system",
                "content": message.content,
            })),
            Role::User => {
                if message.image_parts.is_empty() {
                    items.push(json!({
                        "role": "user",
                        "content": message.content,
                    }));
                } else {
                    let mut parts = vec![json!({
                        "type": "input_text",
                        "text": message.content,
                    })];
                    for image in &message.image_parts {
                        parts.push(json!({
                            "type": "input_image",
                            "image_url": image.data_url(),
                        }));
                    }
                    items.push(json!({
                        "role": "user",
                        "content": parts,
                    }));
                }
            }
            Role::Assistant => {
                if !message.content.is_empty() {
                    items.push(json!({
                        "role": "assistant",
                        "content": message.content,
                    }));
                }
                for call in &message.tool_calls {
                    items.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }));
                }
            }
            Role::Tool => items.push(json!({
                "type": "function_call_output",
                "call_id": message.tool_call_id.clone().unwrap_or_default(),
                "output": message.content,
            })),
        }
    }
    items
}

fn effort_word(effort: Option<Effort>) -> Option<&'static str> {
    effort.map(|e| match e {
        Effort::Off => "none",
        other => other.as_str(),
    })
}

/// Parse a Responses API body into a neutral completion.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| ProviderError::Decode(e.to_string()))?;
    parse_value(&value)
}

/// The same parse from an already decoded response object, so a streaming
/// `response.completed` event is read by the one parser that owns the shape.
pub fn parse_value(value: &Value) -> Result<Completion, ProviderError> {
    let output = value
        .get("output")
        .and_then(Value::as_array)
        .ok_or(ProviderError::EmptyResponse)?;
    if output.is_empty() {
        return Err(ProviderError::EmptyResponse);
    }

    let mut content = String::new();
    let mut reasoning = Vec::new();
    let mut tool_calls = Vec::new();

    for item in output {
        match item.get("type").and_then(Value::as_str).unwrap_or_default() {
            "message" => {
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    for part in parts {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            content.push_str(text);
                        }
                    }
                }
            }
            "reasoning" => {
                for field in ["summary", "content"] {
                    if let Some(parts) = item.get(field).and_then(Value::as_array) {
                        for part in parts {
                            if let Some(text) = part.get("text").and_then(Value::as_str) {
                                reasoning.push(text.to_string());
                            }
                        }
                    }
                }
            }
            "function_call" => {
                let id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .or_else(|| item.get("id").and_then(Value::as_str))
                    .unwrap_or_default();
                let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
                let arguments = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                tool_calls.push(ToolCall {
                    id: id.to_string(),
                    kind: String::from("function"),
                    function: Function {
                        name: name.to_string(),
                        arguments: arguments.to_string(),
                    },
                });
            }
            _ => {}
        }
    }

    let usage = usage_from(value.get("usage"));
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

fn usage_from(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    Usage {
        prompt_tokens: usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        completion_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cached_tokens: usage
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cost_nano_usd: usage.get("cost").and_then(nano_usd),
    }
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

/// Classify an OpenAI Responses refusal using this wire family's wording.
pub fn refusal_kind(message: &str) -> RefusalKind {
    if names_thinking(message) {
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
