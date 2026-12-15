//! Stories for the native Gemini generateContent wire, told without a network.

use std::io::{Read, Write};
use std::net::TcpListener;

use pearl_gemini_generate_content::wire::{refusal_kind, request_body};
use pearl_gemini_generate_content::{GeminiProvider, parse_response};
use pearl_provider::types::{
    ChatMessage, CompletionRequest, Function, ImagePart, Role, ToolCall, ToolSpec,
};
use pearl_provider::{Dialect, Effort, Provider, RefusalKind};
use rstest::rstest;
use serde_json::json;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("gemini-2.5-flash"),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        stream: false,
        tools: vec![],
        effort: None,
        dialect: Dialect::OpenAi,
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
fn given_system_user_history_and_tools_when_serialized_then_gemini_shape_is_used() {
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
    assert_eq!(body["systemInstruction"]["parts"][0]["text"], json!("sys"));
    let contents = body["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 3);
    assert_eq!(contents[0]["role"], json!("user"));
    assert_eq!(contents[0]["parts"][0]["text"], json!("hi"));
    assert_eq!(contents[0]["parts"][1]["text"], json!("look"));
    assert_eq!(
        contents[0]["parts"][2]["inline_data"]["data"],
        json!("TWFu")
    );
    assert_eq!(contents[1]["role"], json!("model"));
    assert_eq!(
        contents[1]["parts"][1]["functionCall"]["name"],
        json!("read")
    );
    assert_eq!(
        contents[1]["parts"][1]["functionCall"]["args"]["path"],
        json!("a")
    );
    assert_eq!(contents[2]["role"], json!("user"));
    assert_eq!(
        contents[2]["parts"][0]["functionResponse"]["name"],
        json!("read")
    );
    assert_eq!(
        contents[2]["parts"][0]["functionResponse"]["response"]["result"],
        json!("the notes")
    );
    assert_eq!(
        body["tools"][0]["functionDeclarations"][0]["name"],
        json!("read")
    );
}

#[rstest]
fn given_an_effort_when_serialized_then_thinking_config_is_set() {
    let mut req = request();
    req.effort = Some(Effort::Low);
    assert_eq!(
        request_body(&req)["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        json!(4096)
    );
    req.effort = Some(Effort::Off);
    assert_eq!(
        request_body(&req)["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        json!(0)
    );
    req.effort = None;
    assert!(request_body(&req).get("generationConfig").is_none());
}

#[rstest]
fn given_a_candidate_body_when_parsed_then_text_thought_tool_call_and_usage_are_kept() {
    let body = r#"{
        "modelVersion":"gemini-2.5-flash",
        "candidates":[{"content":{"role":"model","parts":[
            {"thought":true,"text":"weighing it"},
            {"text":"the answer"},
            {"functionCall":{"name":"read","args":{"path":"a"}}}
        ]}}],
        "usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":20,"thoughtsTokenCount":5,"cachedContentTokenCount":40,"cost":0.0005}
    }"#;
    let done = parse_response(body).unwrap();
    assert_eq!(done.content, "the answer");
    assert_eq!(done.reasoning.as_deref(), Some("weighing it"));
    assert_eq!(done.model, "gemini-2.5-flash");
    assert_eq!(done.tool_calls.len(), 1);
    assert_eq!(done.tool_calls[0].id, "call_2");
    assert_eq!(done.tool_calls[0].function.name, "read");
    let args: serde_json::Value =
        serde_json::from_str(&done.tool_calls[0].function.arguments).unwrap();
    assert_eq!(args["path"], json!("a"));
    assert_eq!(done.usage.prompt_tokens, 100);
    assert_eq!(done.usage.completion_tokens, 25);
    assert_eq!(done.usage.cached_tokens, 40);
    assert_eq!(done.usage.cost_nano_usd, Some(500_000));
}

#[rstest]
fn given_missing_candidates_when_parsed_then_empty_response_error() {
    assert!(parse_response(r#"{"error":{"message":"x"}}"#).is_err());
    assert!(parse_response(r#"{"candidates":[]}"#).is_err());
}

#[rstest]
fn given_refusal_wording_when_classified_then_the_contract_kind_is_clear() {
    assert_eq!(
        refusal_kind("unsupported parameter: thinkingConfig"),
        RefusalKind::ThinkingField
    );
    assert_eq!(
        refusal_kind("thinkingBudget is not supported for this model"),
        RefusalKind::ThinkingRung
    );
    assert_eq!(
        refusal_kind("The input token count exceeds the maximum number of tokens"),
        RefusalKind::ContextOverflow
    );
    assert_eq!(refusal_kind("API key not valid"), RefusalKind::Other);
}

#[tokio::test]
async fn given_stream_when_requested_then_the_provider_refuses_before_the_network() {
    let mut req = request();
    req.stream = true;
    let provider = GeminiProvider::new("http://127.0.0.1:1", "");
    let error = provider.complete(req).await.unwrap_err().to_string();
    assert!(error.contains("stream"), "{error}");
}

#[rstest]
fn given_a_base_url_when_the_endpoint_is_built_then_the_version_and_model_path_are_right() {
    let provider = GeminiProvider::new("https://generativelanguage.googleapis.com", "k");
    assert_eq!(
        provider.endpoint("gemini-2.5-flash"),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    );
    let provider = GeminiProvider::new("https://generativelanguage.googleapis.com/v1beta", "k");
    assert_eq!(
        provider.endpoint("models/gemini-2.5-flash"),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    );
}

#[tokio::test]
async fn given_a_provider_when_a_request_is_sent_then_the_generate_path_and_key_arrive() {
    let (url, handle) = serve_once(
        r#"{"modelVersion":"gemini-2.5-flash","candidates":[{"content":{"parts":[{"text":"ok"}]}}]}"#,
    );
    let provider = GeminiProvider::new(url, "gem-key");
    let done = provider.complete(request()).await.unwrap();
    assert_eq!(done.content, "ok");
    let seen = handle.join().unwrap();
    assert!(
        seen.starts_with("POST /v1beta/models/gemini-2.5-flash:generateContent "),
        "{seen}"
    );
    assert!(
        seen.to_lowercase().contains("x-goog-api-key: gem-key"),
        "{seen}"
    );
}
