//! responses --- the OpenAI Responses API client.

use std::collections::BTreeMap;

use futures_util::StreamExt;
use pearl_provider::auth::{host_of, provider_name};
use pearl_provider::sse::SseDecoder;
use pearl_provider::types::{Completion, CompletionRequest, Delta, Function, ToolCall};
use pearl_provider::{Houses, Provider, ProviderError};
use serde_json::Value;

/// An OpenAI endpoint speaking the Responses API.
#[derive(Debug, Clone)]
pub struct OpenAiResponsesProvider {
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

fn shared_client() -> reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(reqwest::Client::new).clone()
}

impl OpenAiResponsesProvider {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim().trim_end_matches('/').to_string(),
            api_key: api_key.into().trim().to_string(),
            client: shared_client(),
        }
    }

    pub fn endpoint(&self) -> String {
        format!("{}/responses", self.base_url)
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

/// Parse a response body into a completion.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    crate::wire::parse_response(body)
}

impl OpenAiResponsesProvider {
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

impl Provider for OpenAiResponsesProvider {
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

/// What one streaming Responses round accumulates, and what it hands back.
#[derive(Default)]
struct StreamState {
    model: String,
    content: String,
    reasoning: String,
    calls: BTreeMap<usize, PartialCall>,
    /// Which tool ordinal an item id belongs to, so a delta carrying only the
    /// item id lands on the right call.
    by_item: BTreeMap<String, usize>,
    /// The item id under each output index, for a delta that names only the
    /// index.
    by_output: BTreeMap<u64, String>,
    next_call: usize,
    completed: Option<Completion>,
    saw_event: bool,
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
        event_name: Option<&str>,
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
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .or(event_name)
            .unwrap_or_default()
            .to_string();
        self.saw_event = true;
        if let Some(response) = value.get("response") {
            if let Some(model) = response.get("model").and_then(Value::as_str) {
                if !model.is_empty() {
                    self.model = model.to_string();
                }
            }
        }
        match kind.as_str() {
            "error" | "response.failed" => {
                let error = value
                    .get("error")
                    .or_else(|| value.get("response").and_then(|r| r.get("error")));
                let message = error
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| error.map(|e| e.to_string()))
                    .unwrap_or_else(|| data.to_string());
                return Err(ProviderError::Transport(format!("stream error: {message}")));
            }
            "response.completed" => {
                if let Some(response) = value.get("response") {
                    if let Ok(done) = crate::wire::parse_value(response) {
                        self.completed = Some(done);
                    }
                }
                self.done = true;
            }
            "response.output_item.added" => {
                if let Some(item) = value.get("item") {
                    if item.get("type").and_then(Value::as_str) == Some("function_call") {
                        let key = item
                            .get("id")
                            .or_else(|| item.get("call_id"))
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("item_{}", self.next_call));
                        if let Some(output) = value.get("output_index").and_then(Value::as_u64) {
                            self.by_output.insert(output, key.clone());
                        }
                        let index = self.call_index(&key);
                        let call = self.calls.entry(index).or_default();
                        if let Some(id) = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                        {
                            call.id = id.to_string();
                        }
                        if let Some(name) = item.get("name").and_then(Value::as_str) {
                            call.name = name.to_string();
                        }
                        if let Some(args) = item.get("arguments").and_then(Value::as_str) {
                            call.arguments = args.to_string();
                        }
                    }
                }
            }
            "response.output_text.delta" => {
                if let Some(text) = value.get("delta").and_then(Value::as_str) {
                    if !text.is_empty() {
                        self.content.push_str(text);
                        on_delta(Delta::Text(text.to_string()));
                    }
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(text) = value.get("delta").and_then(Value::as_str) {
                    if !text.is_empty() {
                        self.reasoning.push_str(text);
                        on_delta(Delta::Reasoning(text.to_string()));
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                let key = value
                    .get("item_id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        value
                            .get("output_index")
                            .and_then(Value::as_u64)
                            .and_then(|i| self.by_output.get(&i).cloned())
                    })
                    .unwrap_or_else(|| format!("item_{}", self.next_call));
                let index = self.call_index(&key);
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let call = self.calls.entry(index).or_default();
                call.arguments.push_str(&delta);
                if !delta.is_empty() {
                    on_delta(Delta::ToolCall {
                        index,
                        id: (!call.id.is_empty()).then(|| call.id.clone()),
                        name: (!call.name.is_empty()).then(|| call.name.clone()),
                        arguments: delta,
                    });
                }
            }
            "response.output_item.done" => {
                if let Some(item) = value.get("item") {
                    if item.get("type").and_then(Value::as_str) == Some("function_call") {
                        let key = item
                            .get("id")
                            .or_else(|| item.get("call_id"))
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("item_{}", self.next_call));
                        if let Some(output) = value.get("output_index").and_then(Value::as_u64) {
                            self.by_output.insert(output, key.clone());
                        }
                        let index = self.call_index(&key);
                        let call = self.calls.entry(index).or_default();
                        if let Some(id) = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                        {
                            call.id = id.to_string();
                        }
                        if let Some(name) = item.get("name").and_then(Value::as_str) {
                            call.name = name.to_string();
                        }
                        if let Some(args) = item.get("arguments").and_then(Value::as_str) {
                            if !args.is_empty() {
                                call.arguments = args.to_string();
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn call_index(&mut self, key: &str) -> usize {
        if let Some(index) = self.by_item.get(key) {
            return *index;
        }
        let index = self.next_call;
        self.next_call += 1;
        self.by_item.insert(key.to_string(), index);
        index
    }

    fn finish(self) -> Result<Completion, ProviderError> {
        if let Some(done) = self.completed {
            return Ok(done);
        }
        if !self.saw_event {
            return Err(ProviderError::EmptyResponse);
        }
        let tool_calls = self
            .calls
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
            usage: pearl_provider::Usage::default(),
        })
    }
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

/// Routes each request through endpoint/key resolution, using Responses.
pub struct OpenAiResponsesHouses<F> {
    houses: Houses<F>,
}

impl<F: Fn() -> String> OpenAiResponsesHouses<F> {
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

impl<F: Fn() -> String + Sync> Provider for OpenAiResponsesHouses<F> {
    async fn stream(
        &self,
        request: CompletionRequest,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let key = self.houses.credential().map(|c| c.key).unwrap_or_default();
        OpenAiResponsesProvider::new(self.houses.endpoint(), key)
            .stream(request, on_delta)
            .await
    }

    fn house(&self) -> String {
        self.houses.house()
    }
}
