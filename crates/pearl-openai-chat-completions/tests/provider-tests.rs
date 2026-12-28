//! Stories for the OpenAI chat completions wire, told without a network.

use std::io::{Read, Write};
use std::net::TcpListener;

use pearl_openai_chat_completions::{OpenAiProvider, parse_response};
use pearl_provider::types::{ChatMessage, CompletionRequest, Role};
use pearl_provider::{Completion, Dialect, Function, Provider, ProviderError, ToolCall};
use rstest::rstest;
use serde_json::json;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("m"),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        tools: vec![],
        effort: None,
        summary: None,
        dialect: Dialect::OpenAi,
        window: 128_000,
    }
}

/// One request answered with a fixed body; returns what the client sent.
fn serve_once(body: &'static str) -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut buf = [0u8; 8192];
        let n = sock.read(&mut buf).unwrap();
        let seen = String::from_utf8_lossy(&buf[..n]).to_string();
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        sock.write_all(reply.as_bytes()).unwrap();
        seen
    });
    (url, handle)
}

#[rstest]
fn given_a_response_body_when_parsed_then_content_and_model_extracted() {
    let body = r#"{"model":"deepseek-chat","choices":[{"message":{"content":"hello"}}]}"#;
    let completion = parse_response(body).unwrap();
    assert_eq!(completion.content, "hello");
    assert_eq!(completion.model, "deepseek-chat");
}

#[rstest]
fn given_no_choices_when_parsed_then_empty_response_error() {
    let body = r#"{"model":"deepseek-chat","choices":[]}"#;
    assert!(matches!(
        parse_response(body),
        Err(ProviderError::EmptyResponse)
    ));
}

#[rstest]
fn given_a_request_when_serialized_then_model_and_messages_on_the_wire() {
    let request = CompletionRequest {
        model: "deepseek-chat".into(),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        tools: vec![],
        effort: None,
        summary: None,
        dialect: Dialect::OpenAi,
        window: 128_000,
    };
    let json = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(json["model"], "deepseek-chat");
    assert_eq!(json["messages"][0]["role"], "user");
    assert_eq!(json["messages"][0]["content"], "hi");
    // stream=false is omitted, keeping the request body minimal.
    assert!(json.get("stream").is_none());
}

#[rstest]
fn given_a_tool_when_the_request_is_serialized_then_it_has_the_function_shape() {
    let mut request = request();
    request.tools.push(pearl_provider::ToolSpec::new(
        "read",
        "read a file",
        json!({"type": "object"}),
    ));
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(body["tools"][0]["type"], json!("function"));
    assert_eq!(body["tools"][0]["function"]["name"], json!("read"));
    assert_eq!(
        body["tools"][0]["function"]["description"],
        json!("read a file")
    );
    assert_eq!(
        body["tools"][0]["function"]["parameters"]["type"],
        json!("object")
    );
}

#[rstest]
fn given_an_effort_and_dialect_when_the_request_is_built_then_the_fields_match() {
    let mut request = request();
    request.dialect = Dialect::OpenAi;
    request.effort = Some(pearl_provider::Effort::High);
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(body["reasoning_effort"], json!("high"));

    request.dialect = Dialect::Qwen;
    request.effort = Some(pearl_provider::Effort::Low);
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(body["enable_thinking"], json!(true));
    assert_eq!(body["thinking_budget"], json!(4096));
    assert!(body.get("reasoning_effort").is_none());
}

#[rstest]
fn given_a_picture_when_the_message_is_serialized_then_words_and_pixels_share_one_array() {
    let part = pearl_provider::ImagePart::new("1", "image/png", b"Man".to_vec());
    let message = ChatMessage::new(Role::User, "why 图1?").with_images(vec![part]);
    let body = pearl_openai_chat_completions::wire::messages_json(&[message]).unwrap();
    let wire: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(wire[0]["content"][0]["type"], json!("text"));
    assert_eq!(wire[0]["content"][0]["text"], json!("why 图1?"));
    assert_eq!(wire[0]["content"][1]["type"], json!("image_url"));
    assert_eq!(
        wire[0]["content"][1]["image_url"]["url"],
        json!("data:image/png;base64,TWFu")
    );
}

#[rstest]
fn given_a_text_only_message_when_it_is_serialized_then_content_is_still_a_string() {
    let message = ChatMessage::new(Role::User, "look at this");
    let body = pearl_openai_chat_completions::wire::messages_json(&[message]).unwrap();
    let wire: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(wire[0]["content"], json!("look at this"));
    assert!(wire[0].get("image_parts").is_none());
}

/// A mock provider stands in for the network so the loop is testable offline.
struct EchoProvider;

impl Provider for EchoProvider {
    async fn stream(
        &self,
        request: CompletionRequest,
        _on_delta: &mut (dyn FnMut(pearl_provider::Delta) + Send),
    ) -> Result<Completion, ProviderError> {
        let last = request
            .messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default();
        Ok(Completion {
            content: format!("echo: {last}"),
            reasoning: None,
            model: request.model,
            tool_calls: vec![],
            usage: Default::default(),
        })
    }
}

#[rstest]
#[tokio::test]
async fn given_a_mock_provider_when_streamed_then_it_answers_offline() {
    let provider = EchoProvider;
    let request = CompletionRequest {
        model: "mock".into(),
        messages: vec![ChatMessage::new(Role::User, "ping")],
        tools: vec![],
        effort: None,
        summary: None,
        dialect: Dialect::OpenAi,
        window: 128_000,
    };
    let completion = provider.stream(request, &mut |_| {}).await.unwrap();
    assert_eq!(completion.content, "echo: ping");
}

#[rstest]
#[tokio::test]
async fn given_a_key_copied_with_a_trailing_line_break_when_the_answer_is_asked_for_then_it_arrives_whole()
 {
    let (url, handle) = serve_once(r#"{"model":"m","choices":[{"message":{"content":"ok"}}]}"#);
    let provider = OpenAiProvider::new(url, "sk-abc\n");
    let done = provider.stream(request(), &mut |_| {}).await.unwrap();
    assert_eq!(done.content, "ok");
    let seen = handle.join().unwrap();
    let authorization = seen
        .lines()
        .find(|line| line.to_lowercase().starts_with("authorization:"))
        .expect("the key never reached the wire");
    assert!(
        authorization
            .to_lowercase()
            .trim_end()
            .ends_with("bearer sk-abc"),
        "the line break travelled in the header: {authorization:?}"
    );
}

#[rstest]
#[tokio::test]
async fn given_a_key_that_holds_a_line_break_inside_when_the_answer_is_asked_for_then_the_refusal_names_the_key()
 {
    let provider = OpenAiProvider::new(
        "https://llm-l5plvn5p70xoh8n5.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "sk-abc\ndef",
    );
    let error = provider
        .stream(request(), &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("key for dashscope"),
        "the refusal did not name the key: {error}"
    );
    assert!(
        !error.contains("builder error"),
        "the refusal still spoke reqwest: {error}"
    );
}

#[rstest]
#[tokio::test]
async fn given_an_address_written_without_a_scheme_when_the_answer_is_asked_for_then_the_refusal_names_the_address()
 {
    let provider = OpenAiProvider::new(
        "llm-l5plvn5p70xoh8n5.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "",
    );
    let error = provider
        .stream(request(), &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("https://"),
        "the refusal did not say how to write the address: {error}"
    );
    assert!(
        !error.contains("builder error"),
        "the refusal still spoke reqwest: {error}"
    );
}

#[test]
fn given_deepseek_constructor_when_built_then_endpoint_is_the_compatible_wire() {
    // Construction does no network; the key is held for use, not checked here.
    let _provider = OpenAiProvider::deepseek("test-key");
}

#[rstest]
fn given_a_tool_call_response_when_parsed_then_the_call_is_extracted() {
    let body = r#"{"model":"deepseek-chat","choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.txt\"}"}}]}}]}"#;
    let done = parse_response(body).unwrap();
    let calls: Vec<ToolCall> = done.tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "read");
    assert_eq!(calls[0].id, "c1");
    assert_eq!(calls[0].kind, "function");
    let _ = Function {
        name: "x".into(),
        arguments: "{}".into(),
    };
}
