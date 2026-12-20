//! openai --- the OpenAI-compatible chat completions wire; DeepSeek is the
//! first endpoint.
//!
//! It sends the key it was given and takes the base URL: DeepSeek, a local
//! server, or any compatible endpoint is the same code. Finding the key at the
//! moment of the request is `Houses`' job, not this one's -- an empty key here
//! means the endpoint asked for none, and no Authorization header is sent.

use std::collections::BTreeMap;

use futures_util::StreamExt;
use pearl_provider::auth::{host_of, provider_name};
use pearl_provider::sse::SseDecoder;
use pearl_provider::types::{Completion, CompletionRequest, Delta, Function, ToolCall, Usage};
use pearl_provider::{Houses, Provider, ProviderError};
use serde::Deserialize;
use serde_json::Value;

/// An OpenAI-compatible endpoint.
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

/// One client for the process. A client owns the connection pool and the TLS
/// configuration, so building one per request pays a handshake on every round
/// trip and leaves the pool behind for the allocator to keep. The endpoint is
/// still read per request -- the model can change under a running window --
/// but the thing that carries it does not have to be rebuilt to do that.
fn shared_client() -> reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(reqwest::Client::new).clone()
}

impl OpenAiProvider {
    /// DeepSeek's public endpoint.
    pub fn deepseek(api_key: impl Into<String>) -> Self {
        Self::new("https://api.deepseek.com", api_key)
    }

    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        // A copied address or key arrives with the line break the terminal
        // appended, and reqwest reports that as the same opaque builder error
        // it uses for every malformed request. The break is never part of
        // either value, so it is trimmed here rather than refused.
        Self {
            base_url: base_url.into().trim().trim_end_matches('/').to_string(),
            api_key: api_key.into().trim().to_string(),
            client: shared_client(),
        }
    }

    fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    fn url(&self) -> Result<reqwest::Url, ProviderError> {
        let endpoint = self.endpoint();
        // Name the part that is wrong. reqwest turns a malformed address, a
        // header value it cannot carry, and a body it cannot serialize into
        // the same `builder error`, which says nothing about what to change.
        reqwest::Url::parse(&endpoint).map_err(|e| {
            ProviderError::Transport(format!(
                "the address {endpoint:?} is not a URL a request can go to ({e}); write it with https:// and no line break"
            ))
        })
    }

    async fn post(
        &self,
        url: &reqwest::Url,
        body: &Value,
    ) -> Result<reqwest::Response, ProviderError> {
        let mut call = self.client.post(url.clone());
        if !self.api_key.is_empty() {
            let house = provider_name(&host_of(&self.base_url));
            let header = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", self.api_key))
                .map_err(|_| {
                    ProviderError::Transport(format!(
                        "the key for {house} cannot travel in an HTTP header; it holds a line break or a character outside ASCII, so export it as one line"
                    ))
                })?;
            call = call.header(reqwest::header::AUTHORIZATION, header);
        }
        call.json(body)
            .send()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))
    }
}

/// Parse a response body into a completion. Split out so the wire shape is
/// tested without a network.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    let wire: WireResponse =
        serde_json::from_str(body).map_err(|e| ProviderError::Decode(e.to_string()))?;
    wire.into_completion().ok_or(ProviderError::EmptyResponse)
}

impl OpenAiProvider {
    /// Ask for one whole answer: the fallback for an endpoint that refuses a
    /// streaming request. No delta is reported; the caller sees an unmeasured
    /// round with the same completion shape.
    async fn stream_whole(
        &self,
        url: &reqwest::Url,
        request: &CompletionRequest,
    ) -> Result<Completion, ProviderError> {
        let body = crate::wire::request_body(request, false)
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        let response = self.post(url, &body).await?;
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

impl Provider for OpenAiProvider {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let mut body = crate::wire::request_body(&request, true)
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        let url = self.url()?;
        let mut response = self.post(&url, &body).await?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response
                .text()
                .await
                .map_err(|e| ProviderError::Transport(e.to_string()))?;
            let message = refusal_message(&text);
            // A compatible server that does not know `stream_options` refuses
            // the whole request for that one field; ask again without it and
            // let the runner's estimator cover the missing usage.
            let said = message.to_lowercase();
            if matches!(status.as_u16(), 400 | 404 | 422)
                && (said.contains("stream_options") || said.contains("include_usage"))
            {
                if let Some(map) = body.as_object_mut() {
                    map.remove("stream_options");
                }
                response = self.post(&url, &body).await?;
            } else if pearl_provider::streaming_unsupported(status.as_u16(), &message) {
                return self.stream_whole(&url, &request).await;
            } else {
                let kind = crate::wire::refusal_kind(&message);
                return Err(ProviderError::Refused {
                    status: status.as_u16(),
                    message,
                    kind,
                });
            }
        }
        if !response.status().is_success() {
            let status = response.status();
            let text = response
                .text()
                .await
                .map_err(|e| ProviderError::Transport(e.to_string()))?;
            let message = refusal_message(&text);
            if pearl_provider::streaming_unsupported(status.as_u16(), &message) {
                return self.stream_whole(&url, &request).await;
            }
            let kind = crate::wire::refusal_kind(&message);
            return Err(ProviderError::Refused {
                status: status.as_u16(),
                message,
                kind,
            });
        }
        // A compatible server that ignores `stream` answers one JSON body; a
        // body declared as JSON is read as one rather than silently seen as an
        // SSE stream with no events in it.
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
                if state.done {
                    break;
                }
            }
            if state.done {
                break;
            }
        }
        decoder.finish(&mut events);
        for event in events.drain(..) {
            state.consume(&event.data, on_delta)?;
            if state.done {
                break;
            }
        }
        state.finish()
    }
}

/// What one streaming round accumulates: the pieces reassembled into the same
/// completion the non-streaming parser returns.
#[derive(Default)]
struct StreamState {
    model: String,
    content: String,
    reasoning: String,
    tool_calls: BTreeMap<usize, PartialCall>,
    usage: Option<WireUsage>,
    saw_choice: bool,
    done: bool,
}

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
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
        if data == "[DONE]" {
            self.done = true;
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
        let chunk: StreamChunk = serde_json::from_value(value.clone())
            .map_err(|e| ProviderError::Decode(e.to_string()))?;
        if !chunk.choices.is_empty() {
            self.saw_choice = true;
        }
        if let Some(model) = chunk.model.filter(|m| !m.is_empty()) {
            self.model = model;
        }
        if let Some(usage) = chunk.usage {
            self.usage = Some(usage);
        }
        let Some(choice) = chunk.choices.into_iter().next() else {
            return Ok(());
        };
        let delta = choice.delta;
        if let Some(text) = delta.content.filter(|t| !t.is_empty()) {
            self.content.push_str(&text);
            on_delta(Delta::Text(text));
        }
        if let Some(thought) = delta.reasoning_content.filter(|t| !t.is_empty()) {
            self.reasoning.push_str(&thought);
            on_delta(Delta::Reasoning(thought));
        }
        for call in delta.tool_calls.unwrap_or_default() {
            let index = call.index;
            let id = call.id.filter(|s| !s.is_empty());
            let (name, arguments) = match call.function {
                Some(function) => (
                    function.name.filter(|s| !s.is_empty()),
                    function.arguments.unwrap_or_default(),
                ),
                None => (None, String::new()),
            };
            let entry = self.tool_calls.entry(index).or_default();
            if let Some(id) = &id {
                entry.id = id.clone();
            }
            if let Some(name) = &name {
                entry.name.push_str(name);
            }
            entry.arguments.push_str(&arguments);
            if id.is_some() || name.is_some() || !arguments.is_empty() {
                on_delta(Delta::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                });
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Completion, ProviderError> {
        if !self.saw_choice {
            return Err(ProviderError::EmptyResponse);
        }
        let tool_calls = self
            .tool_calls
            .into_values()
            .map(|call| ToolCall {
                id: call.id,
                kind: String::from("function"),
                function: Function {
                    name: call.name,
                    arguments: call.arguments,
                },
            })
            .collect();
        Ok(Completion {
            content: self.content,
            reasoning: (!self.reasoning.is_empty()).then_some(self.reasoning),
            model: self.model,
            tool_calls,
            usage: self.usage.map_or_else(Usage::default, usage_of),
        })
    }
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
}

#[derive(Deserialize, Default)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<StreamToolCall>>,
}

#[derive(Deserialize)]
struct StreamToolCall {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<StreamFunction>,
}

#[derive(Deserialize, Default)]
struct StreamFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

/// What the endpoint said, in its words. Most houses put it in
/// `error.message`; a proxy may put anything, so the body itself is the
/// fallback rather than a generic complaint of our own.
fn refusal_message(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(m) = v
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
        {
            return m.to_string();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        String::from("no explanation given")
    } else {
        trimmed.chars().take(400).collect()
    }
}

/// Routes each request through endpoint/key resolution, using this protocol.
pub struct OpenAiHouses<F> {
    houses: Houses<F>,
}

impl<F: Fn() -> String> OpenAiHouses<F> {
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

impl<F: Fn() -> String + Sync> Provider for OpenAiHouses<F> {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let key = self.houses.credential().map(|c| c.key).unwrap_or_default();
        OpenAiProvider::new(self.houses.endpoint(), key)
            .stream(request, on_delta)
            .await
    }

    fn house(&self) -> String {
        self.houses.house()
    }
}

/// The subset of the response JSON we read. Kept separate from the public
/// `Completion` so the wire shape can be tested without a network.
#[derive(Debug, Deserialize)]
struct WireResponse {
    pub model: String,
    pub choices: Vec<WireChoice>,
    #[serde(default)]
    pub usage: Option<WireUsage>,
}

/// The `usage` object as the OpenAI-compatible wire spells it. Servers that
/// omit it leave the loop on estimates, which is why it is optional.
#[derive(Debug, Deserialize)]
struct WireUsage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    /// DeepSeek's spelling: the prompt split into hit and miss.
    #[serde(default)]
    pub prompt_cache_hit_tokens: u32,
    /// OpenAI's spelling: a details object beside the totals.
    #[serde(default)]
    pub prompt_tokens_details: Option<CacheDetails>,
    /// OpenRouter's reporting of what the request actually cost, as a number
    /// in USD. A vendor that does not send it leaves this absent.
    #[serde(default)]
    pub cost: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct CacheDetails {
    #[serde(default)]
    pub cached_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct WireChoice {
    pub message: WireMessage,
}

#[derive(Debug, Deserialize)]
struct WireMessage {
    #[serde(default)]
    pub content: Option<String>,
    /// DeepSeek's spelling, and the shorter one other servers use.
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl WireResponse {
    fn into_completion(self) -> Option<Completion> {
        let choice = self.choices.into_iter().next()?;
        let usage = self.usage.map_or_else(Usage::default, usage_of);
        Some(Completion {
            content: choice.message.content.unwrap_or_default(),
            reasoning: choice.message.reasoning_content.filter(|r| !r.is_empty()),
            model: self.model,
            tool_calls: choice.message.tool_calls.unwrap_or_default(),
            usage,
        })
    }
}

fn usage_of(u: WireUsage) -> Usage {
    Usage {
        prompt_tokens: u.prompt_tokens,
        completion_tokens: u.completion_tokens,
        cost_nano_usd: u.cost.as_ref().and_then(nano_usd),
        cached_tokens: u
            .prompt_tokens_details
            .map(|d| d.cached_tokens)
            .unwrap_or(0)
            .max(u.prompt_cache_hit_tokens),
    }
}

/// Read a USD amount as integer billionths. A negative, infinite or malformed
/// amount is dropped rather than read as zero: a paid request must never be
/// shown as free because a vendor sent an odd number.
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

#[cfg(test)]
mod cost_tests {
    use super::*;

    #[test]
    fn given_a_reported_cost_when_the_answer_is_read_then_it_is_kept_as_nanos() {
        let body = r#"{"model":"m","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2,"cost":0.000123}}"#;
        let done = parse_response(body).unwrap();
        assert_eq!(done.usage.cost_nano_usd, Some(123_000));
    }

    #[test]
    fn given_no_reported_cost_when_the_answer_is_read_then_none_is_kept() {
        let body = r#"{"model":"m","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10}}"#;
        let done = parse_response(body).unwrap();
        assert_eq!(done.usage.cost_nano_usd, None);
    }
}
