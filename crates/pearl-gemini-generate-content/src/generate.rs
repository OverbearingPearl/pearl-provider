//! generate --- the native Gemini generateContent client.

use pearl_provider::auth::{host_of, provider_name};
use pearl_provider::types::{Completion, CompletionRequest};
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
        let base = if self.base_url.ends_with("/v1beta")
            || self.base_url.ends_with("/v1")
            || self.base_url.ends_with("/v1alpha")
        {
            self.base_url.clone()
        } else {
            format!("{}/v1beta", self.base_url)
        };
        let model = model.strip_prefix("models/").unwrap_or(model);
        format!("{base}/models/{model}:generateContent")
    }
}

/// Parse a response body into a completion.
pub fn parse_response(body: &str) -> Result<Completion, ProviderError> {
    crate::wire::parse_response(body)
}

impl Provider for GeminiProvider {
    async fn complete(&self, request: CompletionRequest) -> Result<Completion, ProviderError> {
        if request.stream {
            return Err(ProviderError::Transport(String::from(
                "this protocol uses generateContent rather than streamGenerateContent; set stream=false",
            )));
        }
        let endpoint = self.endpoint(&request.model);
        let url = reqwest::Url::parse(&endpoint).map_err(|e| {
            ProviderError::Transport(format!(
                "the address {endpoint:?} is not a URL a request can go to ({e}); write it with https:// and no line break"
            ))
        })?;
        let mut call = self.client.post(url);
        if !self.api_key.is_empty() {
            let house = provider_name(&host_of(&self.base_url));
            let header = reqwest::header::HeaderValue::from_str(&self.api_key).map_err(|_| {
                ProviderError::Transport(format!(
                    "the key for {house} cannot travel in an HTTP header; it holds a line break or a character outside ASCII, so export it as one line"
                ))
            })?;
            call = call.header("x-goog-api-key", header);
        }
        let body = crate::wire::request_body(&request);
        let response = call
            .json(&body)
            .send()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        if !status.is_success() {
            let message = refusal_message(&body);
            let kind = crate::wire::refusal_kind(&message);
            return Err(ProviderError::Refused {
                status: status.as_u16(),
                message,
                kind,
            });
        }
        parse_response(&body)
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
    async fn complete(&self, request: CompletionRequest) -> Result<Completion, ProviderError> {
        let key = self.houses.credential().map(|c| c.key).unwrap_or_default();
        GeminiProvider::new(self.houses.endpoint(), key)
            .complete(request)
            .await
    }

    fn house(&self) -> String {
        self.houses.house()
    }
}
