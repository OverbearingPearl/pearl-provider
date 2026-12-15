//! wire --- the neutral request and reply mapped to Gemini generateContent.

use std::collections::HashMap;

use pearl_provider::types::{CompletionRequest, Function, Role, ToolCall};
use pearl_provider::{Completion, Effort, ImagePart, ProviderError, RefusalKind, Usage};
use serde_json::{Value, json};

/// Build the body sent to `models/{model}:generateContent`.
pub fn request_body(request: &CompletionRequest) -> Value {
    let mut system = Vec::new();
    let mut contents = Vec::new();
    let mut call_names: HashMap<String, String> = HashMap::new();

    for message in &request.messages {
        match message.role {
            Role::System => {
                if !message.content.is_empty() {
                    system.push(message.content.clone());
                }
            }
            Role::User => {
                let mut parts = vec![json!({"text": message.content})];
                for image in &message.image_parts {
                    parts.push(inline_data(image));
                }
                push_parts(&mut contents, "user", parts);
            }
            Role::Assistant => {
                let mut parts = Vec::new();
                if !message.content.is_empty() {
                    parts.push(json!({"text": message.content}));
                }
                for call in &message.tool_calls {
                    call_names.insert(call.id.clone(), call.function.name.clone());
                    parts.push(json!({
                        "functionCall": {
                            "name": call.function.name,
                            "args": tool_input(&call.function.arguments),
                        }
                    }));
                }
                if !parts.is_empty() {
                    push_parts(&mut contents, "model", parts);
                }
            }
            Role::Tool => {
                let id = message.tool_call_id.clone().unwrap_or_default();
                let name = call_names.get(&id).cloned().unwrap_or_else(|| {
                    if id.is_empty() {
                        String::from("tool")
                    } else {
                        id.clone()
                    }
                });
                let response = match serde_json::from_str::<Value>(&message.content) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    _ => json!({"result": message.content}),
                };
                let mut parts = vec![json!({
                    "functionResponse": {
                        "name": name,
                        "response": response,
                    }
                })];
                for image in &message.image_parts {
                    parts.push(inline_data(image));
                }
                push_parts(&mut contents, "user", parts);
            }
        }
    }

    let mut body = serde_json::Map::new();
    body.insert(String::from("contents"), Value::Array(contents));
    if !system.is_empty() {
        body.insert(
            String::from("systemInstruction"),
            json!({"parts": [{"text": system.join("\n\n")}]}),
        );
    }
    if !request.tools.is_empty() {
        let declarations: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect();
        body.insert(
            String::from("tools"),
            json!([{"functionDeclarations": declarations}]),
        );
    }
    if let Some(config) = thinking_config(request.effort) {
        body.insert(
            String::from("generationConfig"),
            json!({"thinkingConfig": config}),
        );
    }
    Value::Object(body)
}

fn push_parts(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if let Some(last) = contents.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut) {
                existing.extend(parts);
                return;
            }
        }
    }
    contents.push(json!({"role": role, "parts": parts}));
}

fn inline_data(image: &ImagePart) -> Value {
    json!({
        "inline_data": {
            "mime_type": image.mime,
            "data": image.data(),
        }
    })
}

fn tool_input(arguments: &str) -> Value {
    serde_json::from_str(arguments).unwrap_or_else(|_| json!({}))
}

fn thinking_config(effort: Option<Effort>) -> Option<Value> {
    effort.map(|e| match e {
        Effort::Off => json!({"thinkingBudget": 0}),
        other => json!({"thinkingBudget": budget(other)}),
    })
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

/// Parse a generateContent body into a neutral completion.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| ProviderError::Decode(e.to_string()))?;
    let candidates = value
        .get("candidates")
        .and_then(Value::as_array)
        .ok_or(ProviderError::EmptyResponse)?;
    let candidate = candidates.first().ok_or(ProviderError::EmptyResponse)?;
    let parts = candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
        .ok_or(ProviderError::EmptyResponse)?;

    let mut content = String::new();
    let mut reasoning = Vec::new();
    let mut tool_calls = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        if let Some(call) = part.get("functionCall") {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{index}"));
            let name = call.get("name").and_then(Value::as_str).unwrap_or_default();
            let args = call.get("args").cloned().unwrap_or_else(|| json!({}));
            tool_calls.push(ToolCall {
                id,
                kind: String::from("function"),
                function: Function {
                    name: name.to_string(),
                    arguments: serde_json::to_string(&args).unwrap_or_else(|_| String::from("{}")),
                },
            });
        } else if let Some(text) = part.get("text").and_then(Value::as_str) {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                reasoning.push(text.to_string());
            } else {
                content.push_str(text);
            }
        }
    }

    let usage = value.get("usageMetadata").cloned().unwrap_or(Value::Null);
    let prompt_tokens = usage
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let candidates_tokens = usage
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let thought_tokens = usage
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let usage = Usage {
        prompt_tokens,
        completion_tokens: candidates_tokens.saturating_add(thought_tokens),
        cached_tokens: usage
            .get("cachedContentTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cost_nano_usd: usage.get("cost").and_then(nano_usd),
    };
    let model = value
        .get("modelVersion")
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

/// Classify a Gemini refusal using this protocol's wording.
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
        "thinkingbudget",
        "thinking",
    ];
    FIELDS.iter().any(|f| said.contains(f))
}
