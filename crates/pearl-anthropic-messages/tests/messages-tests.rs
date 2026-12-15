//! Stories for the Anthropic Messages API wire, told without a network.

use std::io::{Read, Write};
use std::net::TcpListener;

use pearl_anthropic_messages::wire::{refusal_kind, request_body};
use pearl_anthropic_messages::{AnthropicProvider, parse_response};
use pearl_provider::types::{
    ChatMessage, CompletionRequest, Function, ImagePart, Role, ToolCall, ToolSpec,
};
use pearl_provider::{Dialect, Effort, Provider, RefusalKind};
use rstest::rstest;
use serde_json::json;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("claude-sonnet-4-5"),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        stream: false,
        tools: vec![],
        effort: None,
        dialect: Dialect::Anthropic,
        window: 128_000,
    }
}

fn serve_once(body: &'static str) -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut buf = [0u8; 16_384];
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
fn given_system_user_history_and_tools_when_serialized_then_anthropic_shape_is_used() {
    let mut req = request();
    req.messages
        .insert(0, ChatMessage::new(Role::System, "sys"));
    req.messages.push(
        ChatMessage::new(Role::User, "look").with_images(vec![ImagePart::new(
            "1",
            "image/png",
            b"Man".to_vec(),
        )]),
    );
    req.messages.push(ChatMessage {
        role: Role::Assistant,
        content: String::from("checking"),
        image_parts: vec![],
        tool_calls: vec![ToolCall {
            id: String::from("c1"),
            kind: String::from("function"),
            function: Function {
                name: String::from("read"),
                arguments: String::from(r#"{"path":"a"}"#),
            },
        }],
        tool_call_id: None,
    });
    req.messages
        .push(ChatMessage::tool_result("c1", "the notes"));
    req.tools.push(ToolSpec::new(
        "read",
        "read a file",
        json!({"type": "object"}),
    ));

    let body = request_body(&req);
    assert_eq!(body["model"], json!("claude-sonnet-4-5"));
    assert_eq!(body["system"], json!("sys"));
    assert!(body["max_tokens"].as_u64().unwrap() > 0);
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["role"], json!("user"));
    assert_eq!(messages[0]["content"][0]["text"], json!("hi"));
    assert_eq!(messages[0]["content"][1]["text"], json!("look"));
    assert_eq!(messages[0]["content"][2]["type"], json!("image"));
    assert_eq!(messages[0]["content"][2]["source"]["data"], json!("TWFu"));
    assert_eq!(messages[1]["role"], json!("assistant"));
    assert_eq!(messages[1]["content"][1]["type"], json!("tool_use"));
    assert_eq!(messages[1]["content"][1]["id"], json!("c1"));
    assert_eq!(messages[1]["content"][1]["input"]["path"], json!("a"));
    assert_eq!(messages[2]["role"], json!("user"));
    assert_eq!(messages[2]["content"][0]["type"], json!("tool_result"));
    assert_eq!(messages[2]["content"][0]["tool_use_id"], json!("c1"));
    assert_eq!(body["tools"][0]["name"], json!("read"));
    assert_eq!(body["tools"][0]["input_schema"]["type"], json!("object"));
}

#[rstest]
fn given_an_effort_when_serialized_then_the_thinking_budget_fits_under_max_tokens() {
    let mut req = request();
    req.effort = Some(Effort::Max);
    let body = request_body(&req);
    let max = body["max_tokens"].as_u64().unwrap();
    let budget = body["thinking"]["budget_tokens"].as_u64().unwrap();
    assert!(max > 0);
    assert!(budget * 2 <= max);
    assert_eq!(body["thinking"]["type"], json!("enabled"));

    req.effort = Some(Effort::Off);
    assert!(request_body(&req).get("thinking").is_none());

    req.effort = None;
    assert!(request_body(&req).get("thinking").is_none());
}

#[rstest]
fn given_a_messages_body_when_parsed_then_text_thinking_tool_use_and_usage_are_kept() {
    let body = r#"{
        "model":"claude-sonnet-4-5",
        "content":[
            {"type":"thinking","thinking":"weighing it"},
            {"type":"text","text":"the answer"},
            {"type":"tool_use","id":"c1","name":"read","input":{"path":"a"}}
        ],
        "usage":{"input_tokens":100,"output_tokens":20,"cache_read_input_tokens":40,"cost":0.0005}
    }"#;
    let done = parse_response(body).unwrap();
    assert_eq!(done.content, "the answer");
    assert_eq!(done.reasoning.as_deref(), Some("weighing it"));
    assert_eq!(done.model, "claude-sonnet-4-5");
    assert_eq!(done.tool_calls.len(), 1);
    assert_eq!(done.tool_calls[0].id, "c1");
    assert_eq!(done.tool_calls[0].function.name, "read");
    let args: serde_json::Value =
        serde_json::from_str(&done.tool_calls[0].function.arguments).unwrap();
    assert_eq!(args["path"], json!("a"));
    assert_eq!(done.usage.prompt_tokens, 100);
    assert_eq!(done.usage.completion_tokens, 20);
    assert_eq!(done.usage.cached_tokens, 40);
    assert_eq!(done.usage.cost_nano_usd, Some(500_000));
}

#[rstest]
fn given_missing_content_when_parsed_then_empty_response_error() {
    assert!(parse_response(r#"{"model":"m"}"#).is_err());
}

#[rstest]
fn given_refusal_wording_when_classified_then_the_contract_kind_is_clear() {
    assert_eq!(
        refusal_kind("unsupported parameter: thinking"),
        RefusalKind::ThinkingField
    );
    assert_eq!(
        refusal_kind("thinking.budget_tokens must be at least 1024"),
        RefusalKind::ThinkingRung
    );
    assert_eq!(
        refusal_kind("prompt is too long: 210000 tokens > 200000 maximum"),
        RefusalKind::ContextOverflow
    );
    assert_eq!(refusal_kind("invalid model"), RefusalKind::Other);
}

#[tokio::test]
async fn given_stream_when_requested_then_the_provider_refuses_before_the_network() {
    let mut req = request();
    req.stream = true;
    let provider = AnthropicProvider::new("http://127.0.0.1:1", "");
    let error = provider.complete(req).await.unwrap_err().to_string();
    assert!(error.contains("stream"), "{error}");
}

#[rstest]
fn given_a_base_with_a_version_when_the_endpoint_is_built_then_messages_is_appended_once() {
    let provider = AnthropicProvider::new("https://api.anthropic.com/v1", "k");
    assert_eq!(provider.endpoint(), "https://api.anthropic.com/v1/messages");
    let provider = AnthropicProvider::new("https://api.anthropic.com", "k");
    assert_eq!(provider.endpoint(), "https://api.anthropic.com/v1/messages");
}

#[tokio::test]
async fn given_a_provider_when_a_request_is_sent_then_messages_path_and_headers_arrive() {
    let (url, handle) = serve_once(
        r#"{"model":"claude-sonnet-4-5","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":3,"output_tokens":4}}"#,
    );
    let provider = AnthropicProvider::new(format!("{url}/v1"), "sk-ant-test");
    let done = provider.complete(request()).await.unwrap();
    assert_eq!(done.content, "ok");
    let seen = handle.join().unwrap();
    assert!(seen.starts_with("POST /v1/messages "), "{seen}");
    assert!(
        seen.to_lowercase().contains("x-api-key: sk-ant-test"),
        "{seen}"
    );
    assert!(
        seen.to_lowercase()
            .contains("anthropic-version: 2023-06-01"),
        "{seen}"
    );
}
