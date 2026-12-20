//! generate --- the native Gemini generateContent client.

use futures_util::StreamExt;
use pearl_provider::auth::{host_of, provider_name};
use pearl_provider::sse::SseDecoder;
use pearl_provider::types::{Completion, CompletionRequest, Delta, Function, ToolCall, Usage};
use pearl_provider::{Houses, Provider, ProviderError};
use serde_json::Value;

/// A Gemini endpoint speaking native `generateContent`.
#[derive(Debug, Clone)]
pub struct GeminiProvider {
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

fn shared_client() -> reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(reqwest::Client::new).clone()
}

impl GeminiProvider {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim().trim_end_matches('/').to_string(),
            api_key: api_key.into().trim().to_string(),
            client: shared_client(),
        }
    }

    pub fn endpoint(&self, model: &str) -> String {
        self.model_endpoint(model, "generateContent")
    }

    /// The streaming endpoint of the same model, as SSE (`alt=sse`).
    pub fn stream_endpoint(&self, model: &str) -> String {
        self.model_endpoint(model, "streamGenerateContent?alt=sse")
    }

    fn model_endpoint(&self, model: &str, action: &str) -> String {
        let base = if self.base_url.ends_with("/v1beta")
            || self.base_url.ends_with("/v1")
            || self.base_url.ends_with("/v1alpha")
        {
            self.base_url.clone()
        } else {
            format!("{}/v1beta", self.base_url)
        };
        let model = model.strip_prefix("models/").unwrap_or(model);
        format!("{base}/models/{model}:{action}")
    }

    async fn post(
        &self,
        url: &reqwest::Url,
        body: &Value,
    ) -> Result<reqwest::Response, ProviderError> {
        let mut call = self.client.post(url.clone());
        if !self.api_key.is_empty() {
            let house = provider_name(&host_of(&self.base_url));
            let header = reqwest::header::HeaderValue::from_str(&self.api_key).map_err(|_| {
                ProviderError::Transport(format!(
                    "the key for {house} cannot travel in an HTTP header; it holds a line break or a character outside ASCII, so export it as one line"
                ))
            })?;
            call = call.header("x-goog-api-key", header);
        }
        call.json(body)
            .send()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))
    }
}

/// Parse a response body into a completion.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    crate::wire::parse_response(body)
}

impl GeminiProvider {
    /// Ask for one whole answer through `generateContent`: the fallback for an
    /// endpoint or proxy that does not answer `streamGenerateContent`. No
    /// delta is reported; the completion has the same shape as a streamed one.
    async fn stream_whole(&self, request: &CompletionRequest) -> Result<Completion, ProviderError> {
        let endpoint = self.endpoint(&request.model);
        let url = reqwest::Url::parse(&endpoint).map_err(|e| {
            ProviderError::Transport(format!(
                "the address {endpoint:?} is not a URL a request can go to ({e}); write it with https:// and no line break"
            ))
        })?;
        let body = crate::wire::request_body(request);
        let response = self.post(&url, &body).await?;
        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        if !status.is_success() {
            let message = refusal_message(&text);
            let kind = crate::wire::refusal_kind(&message);
            return Err(ProviderError::Refused {
                status: status.as_u16(),
                message,
                kind,
            });
        }
        parse_response(&text)
    }
}

impl Provider for GeminiProvider {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let endpoint = self.stream_endpoint(&request.model);
        let url = reqwest::Url::parse(&endpoint).map_err(|e| {
            ProviderError::Transport(format!(
                "the address {endpoint:?} is not a URL a request can go to ({e}); write it with https:// and no line break"
            ))
        })?;
        let body = crate::wire::request_body(&request);
        let response = self.post(&url, &body).await?;
        let status = response.status();
        if !status.is_success() {
            let text = response
                .text()
                .await
                .map_err(|e| ProviderError::Transport(e.to_string()))?;
            let message = refusal_message(&text);
            if pearl_provider::streaming_unsupported(status.as_u16(), &message) {
                return self.stream_whole(&request).await;
            }
            let kind = crate::wire::refusal_kind(&message);
            return Err(ProviderError::Refused {
                status: status.as_u16(),
                message,
                kind,
            });
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if content_type.contains("application/json") || content_type.contains("+json") {
            let body = response
                .text()
                .await
                .map_err(|e| ProviderError::Transport(e.to_string()))?;
            return parse_response(&body);
        }
        let mut state = StreamState::default();
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        let mut chunks = response.bytes_stream();
        while let Some(chunk) = chunks.next().await {
            let bytes = chunk.map_err(|e| ProviderError::Transport(e.to_string()))?;
            decoder.push(&bytes, &mut events);
            for event in events.drain(..) {
                state.consume(&event.data, on_delta)?;
            }
        }
        decoder.finish(&mut events);
        for event in events.drain(..) {
            state.consume(&event.data, on_delta)?;
        }
        state.finish()
    }
}

/// What one streaming Gemini round accumulates from its chunks.
#[derive(Default)]
struct StreamState {
    model: String,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    /// The running index given to a tool call without an id, matching the
    /// per-part numbering of the non-streaming parser.
    calls: usize,
    saw_candidates: bool,
    prompt_tokens: Option<u32>,
    candidate_tokens: Option<u32>,
    thought_tokens: Option<u32>,
    cached_tokens: Option<u32>,
    cost_nano: Option<u64>,
}

impl StreamState {
    fn consume(
        &mut self,
        data: &str,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<(), ProviderError> {
        let data = data.trim();
        if data.is_empty() {
            return Ok(());
        }
        let value: Value =
            serde_json::from_str(data).map_err(|e| ProviderError::Decode(e.to_string()))?;
        if let Some(error) = value.get("error").filter(|e| !e.is_null()) {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| error.to_string());
            return Err(ProviderError::Transport(format!("stream error: {message}")));
        }
        if let Some(model) = value.get("modelVersion").and_then(Value::as_str) {
            if !model.is_empty() {
                self.model = model.to_string();
            }
        }
        if let Some(usage) = value.get("usageMetadata") {
            if let Some(n) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                self.prompt_tokens = Some(n as u32);
            }
            if let Some(n) = usage.get("candidatesTokenCount").and_then(Value::as_u64) {
                self.candidate_tokens = Some(n as u32);
            }
            if let Some(n) = usage.get("thoughtsTokenCount").and_then(Value::as_u64) {
                self.thought_tokens = Some(n as u32);
            }
            if let Some(n) = usage.get("cachedContentTokenCount").and_then(Value::as_u64) {
                self.cached_tokens = Some(n as u32);
            }
            if let Some(cost) = usage.get("cost").and_then(nano_usd) {
                self.cost_nano = Some(cost);
            }
        }
        let Some(candidates) = value.get("candidates").and_then(Value::as_array) else {
            return Ok(());
        };
        if !candidates.is_empty() {
            self.saw_candidates = true;
        }
        let Some(candidate) = candidates.first() else {
            return Ok(());
        };
        let Some(parts) = candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        else {
            return Ok(());
        };
        for part in parts {
            if let Some(call) = part.get("functionCall") {
                let index = self.calls;
                self.calls += 1;
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{index}"));
                let name = call.get("name").and_then(Value::as_str).unwrap_or_default();
                let args = call
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let arguments = serde_json::to_string(&args).unwrap_or_else(|_| String::from("{}"));
                self.tool_calls.push(ToolCall {
                    id: id.clone(),
                    kind: String::from("function"),
                    function: Function {
                        name: name.to_string(),
                        arguments: arguments.clone(),
                    },
                });
                on_delta(Delta::ToolCall {
                    index,
                    id: Some(id),
                    name: (!name.is_empty()).then(|| name.to_string()),
                    arguments,
                });
            } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                if text.is_empty() {
                    continue;
                }
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    self.reasoning.push_str(text);
                    on_delta(Delta::Reasoning(text.to_string()));
                } else {
                    self.content.push_str(text);
                    on_delta(Delta::Text(text.to_string()));
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Completion, ProviderError> {
        if !self.saw_candidates {
            return Err(ProviderError::EmptyResponse);
        }
        let completion_tokens = self
            .candidate_tokens
            .unwrap_or(0)
            .saturating_add(self.thought_tokens.unwrap_or(0));
        Ok(Completion {
            content: self.content,
            reasoning: (!self.reasoning.is_empty()).then_some(self.reasoning),
            model: self.model,
            tool_calls: self.tool_calls,
            usage: Usage {
                prompt_tokens: self.prompt_tokens.unwrap_or(0),
                completion_tokens,
                cached_tokens: self.cached_tokens.unwrap_or(0),
                cost_nano_usd: self.cost_nano,
            },
        })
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

fn refusal_message(body: &str) -> String {
    if let Ok(Value::Object(v)) = serde_json::from_str::<Value>(body) {
        if let Some(message) = v
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
        {
            return message.to_string();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        String::from("no explanation given")
    } else {
        trimmed.chars().take(400).collect()
    }
}

/// Routes each request through endpoint/key resolution, using generateContent.
pub struct GeminiHouses<F> {
    houses: Houses<F>,
}

impl<F: Fn() -> String> GeminiHouses<F> {
    pub fn new(launch: impl Into<String>, choose: F) -> Self {
        Self {
            houses: Houses::new(launch, choose),
        }
    }

    pub fn with_authinfo(mut self, path: Option<std::path::PathBuf>) -> Self {
        self.houses = self.houses.with_authinfo(path);
        self
    }

    pub fn endpoint(&self) -> String {
        self.houses.endpoint()
    }
}

impl<F: Fn() -> String + Sync> Provider for GeminiHouses<F> {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let key = self.houses.credential().map(|c| c.key).unwrap_or_default();
        GeminiProvider::new(self.houses.endpoint(), key)
            .stream(request, on_delta)
            .await
    }

    fn house(&self) -> String {
        self.houses.house()
    }
}
