//! messages --- the Anthropic Messages API client.

use std::collections::BTreeMap;

use futures_util::StreamExt;
use pearl_provider::auth::{host_of, provider_name};
use pearl_provider::sse::SseDecoder;
use pearl_provider::types::{Completion, CompletionRequest, Delta, Function, ToolCall, Usage};
use pearl_provider::{Houses, Provider, ProviderError};
use serde_json::Value;

/// An Anthropic endpoint speaking the Messages API.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

fn shared_client() -> reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(reqwest::Client::new).clone()
}

impl AnthropicProvider {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim().trim_end_matches('/').to_string(),
            api_key: api_key.into().trim().to_string(),
            client: shared_client(),
        }
    }

    pub fn endpoint(&self) -> String {
        if self.base_url.ends_with("/v1") {
            format!("{}/messages", self.base_url)
        } else {
            format!("{}/v1/messages", self.base_url)
        }
    }

    fn url(&self) -> Result<reqwest::Url, ProviderError> {
        let endpoint = self.endpoint();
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
        let mut call = self
            .client
            .post(url.clone())
            .header("anthropic-version", "2023-06-01");
        if !self.api_key.is_empty() {
            let house = provider_name(&host_of(&self.base_url));
            let header = reqwest::header::HeaderValue::from_str(&self.api_key).map_err(|_| {
                ProviderError::Transport(format!(
                    "the key for {house} cannot travel in an HTTP header; it holds a line break or a character outside ASCII, so export it as one line"
                ))
            })?;
            call = call.header("x-api-key", header);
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

impl AnthropicProvider {
    /// Ask for one whole answer: the fallback for an endpoint that refuses a
    /// streaming request. No delta is reported; the completion has the same
    /// shape as a streamed one.
    async fn stream_whole(
        &self,
        url: &reqwest::Url,
        request: &CompletionRequest,
    ) -> Result<Completion, ProviderError> {
        let body = crate::wire::request_body(request, false);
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

impl Provider for AnthropicProvider {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let url = self.url()?;
        let body = crate::wire::request_body(&request, true);
        let response = self.post(&url, &body).await?;
        let status = response.status();
        if !status.is_success() {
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
                state.consume(event.event.as_deref(), &event.data, on_delta)?;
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
            state.consume(event.event.as_deref(), &event.data, on_delta)?;
            if state.done {
                break;
            }
        }
        state.finish()
    }
}

/// One content block being assembled from its deltas.
enum Block {
    Text(String),
    Thinking(String),
    Tool {
        id: String,
        name: String,
        /// The concatenated `input_json_delta` fragments.
        json: String,
        /// Input sent whole in `content_block_start`, if the endpoint did.
        initial: String,
    },
}

/// What one streaming Messages round accumulates.
#[derive(Default)]
struct StreamState {
    model: String,
    prompt_tokens: Option<u32>,
    cached_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cost_nano: Option<u64>,
    blocks: BTreeMap<usize, Block>,
    tool_ord: BTreeMap<usize, usize>,
    next_tool: usize,
    saw_message: bool,
    done: bool,
}

impl StreamState {
    fn consume(
        &mut self,
        event_name: Option<&str>,
        data: &str,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<(), ProviderError> {
        let data = data.trim();
        if data.is_empty() {
            return Ok(());
        }
        let value: Value =
            serde_json::from_str(data).map_err(|e| ProviderError::Decode(e.to_string()))?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .or(event_name)
            .unwrap_or_default()
            .to_string();
        if kind == "error" || value.get("error").is_some_and(|e| !e.is_null()) {
            let error = value.get("error");
            let message = error
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| error.map(|e| e.to_string()))
                .unwrap_or_else(|| data.to_string());
            return Err(ProviderError::Transport(format!("stream error: {message}")));
        }
        match kind.as_str() {
            "message_start" => {
                self.saw_message = true;
                let message = value.get("message").cloned().unwrap_or(Value::Null);
                if let Some(model) = message.get("model").and_then(Value::as_str) {
                    self.model = model.to_string();
                }
                if let Some(usage) = message.get("usage") {
                    self.take_usage(usage);
                }
            }
            "content_block_start" => {
                self.saw_message = true;
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = value.get("content_block").cloned().unwrap_or(Value::Null);
                match block
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                {
                    "text" => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if !text.is_empty() {
                            on_delta(Delta::Text(text.clone()));
                        }
                        self.blocks.insert(index, Block::Text(text));
                    }
                    "thinking" => {
                        let text = block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if !text.is_empty() {
                            on_delta(Delta::Reasoning(text.clone()));
                        }
                        self.blocks.insert(index, Block::Thinking(text));
                    }
                    "tool_use" => {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let input = block.get("input").cloned().unwrap_or(Value::Null);
                        let initial = if input.as_object().is_some_and(|m| m.is_empty()) {
                            String::new()
                        } else {
                            serde_json::to_string(&input).unwrap_or_default()
                        };
                        let ord = self.next_tool;
                        self.next_tool += 1;
                        self.tool_ord.insert(index, ord);
                        if !id.is_empty() || !name.is_empty() {
                            on_delta(Delta::ToolCall {
                                index: ord,
                                id: (!id.is_empty()).then(|| id.clone()),
                                name: (!name.is_empty()).then(|| name.clone()),
                                arguments: String::new(),
                            });
                        }
                        self.blocks.insert(
                            index,
                            Block::Tool {
                                id,
                                name,
                                json: String::new(),
                                initial,
                            },
                        );
                    }
                    _ => {}
                }
            }
            "content_block_delta" => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = value.get("delta").cloned().unwrap_or(Value::Null);
                let kind = delta
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                match kind {
                    "text_delta" => {
                        let text = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if let Some(Block::Text(buffer)) = self.blocks.get_mut(&index) {
                            buffer.push_str(&text);
                        }
                        if !text.is_empty() {
                            on_delta(Delta::Text(text));
                        }
                    }
                    "thinking_delta" => {
                        let text = delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if let Some(Block::Thinking(buffer)) = self.blocks.get_mut(&index) {
                            buffer.push_str(&text);
                        }
                        if !text.is_empty() {
                            on_delta(Delta::Reasoning(text));
                        }
                    }
                    "input_json_delta" => {
                        let piece = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if let Some(Block::Tool { json, .. }) = self.blocks.get_mut(&index) {
                            json.push_str(&piece);
                        }
                        if !piece.is_empty() {
                            let ord = self.tool_ord.get(&index).copied().unwrap_or(0);
                            on_delta(Delta::ToolCall {
                                index: ord,
                                id: None,
                                name: None,
                                arguments: piece,
                            });
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(usage) = value.get("usage") {
                    self.take_usage(usage);
                }
            }
            "message_stop" => {
                self.done = true;
            }
            _ => {}
        }
        Ok(())
    }

    fn take_usage(&mut self, usage: &Value) {
        if let Some(n) = usage.get("input_tokens").and_then(Value::as_u64) {
            if n > 0 {
                self.prompt_tokens = Some(n as u32);
            }
        }
        if let Some(n) = usage.get("output_tokens").and_then(Value::as_u64) {
            self.output_tokens = Some(n as u32);
        }
        if let Some(n) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
            self.cached_tokens = Some(n as u32);
        }
        if let Some(cost) = usage.get("cost").and_then(nano_usd) {
            self.cost_nano = Some(cost);
        }
    }

    fn finish(self) -> Result<Completion, ProviderError> {
        if !self.saw_message && self.blocks.is_empty() {
            return Err(ProviderError::EmptyResponse);
        }
        let mut content = String::new();
        let mut reasoning: Vec<String> = Vec::new();
        let mut tools: Vec<(usize, ToolCall)> = Vec::new();
        for (index, block) in self.blocks {
            match block {
                Block::Text(text) => content.push_str(&text),
                Block::Thinking(text) => reasoning.push(text),
                Block::Tool {
                    id,
                    name,
                    json,
                    initial,
                } => {
                    let arguments = if !json.is_empty() {
                        match serde_json::from_str::<Value>(&json) {
                            Ok(value) => serde_json::to_string(&value).unwrap_or(json),
                            Err(_) => json,
                        }
                    } else if !initial.is_empty() {
                        initial
                    } else {
                        String::from("{}")
                    };
                    let ord = self.tool_ord.get(&index).copied().unwrap_or(0);
                    tools.push((
                        ord,
                        ToolCall {
                            id,
                            kind: String::from("function"),
                            function: Function { name, arguments },
                        },
                    ));
                }
            }
        }
        tools.sort_by_key(|(ord, _)| *ord);
        let reasoning = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.join("\n"))
        };
        Ok(Completion {
            content,
            reasoning,
            model: self.model,
            tool_calls: tools.into_iter().map(|(_, call)| call).collect(),
            usage: Usage {
                prompt_tokens: self.prompt_tokens.unwrap_or(0),
                completion_tokens: self.output_tokens.unwrap_or(0),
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

/// Routes each request through endpoint/key resolution, using Messages.
pub struct AnthropicHouses<F> {
    houses: Houses<F>,
}

impl<F: Fn() -> String> AnthropicHouses<F> {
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

impl<F: Fn() -> String + Sync> Provider for AnthropicHouses<F> {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let key = self.houses.credential().map(|c| c.key).unwrap_or_default();
        AnthropicProvider::new(self.houses.endpoint(), key)
            .stream(request, on_delta)
            .await
    }

    fn house(&self) -> String {
        self.houses.house()
    }
}
