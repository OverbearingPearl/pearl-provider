//! Stories for the OpenAI Responses API wire, told without a network.

use std::io::{Read, Write};
use std::net::TcpListener;

use pearl_openai_responses::wire::{refusal_kind, request_body};
use pearl_openai_responses::{OpenAiResponsesProvider, parse_response};
use pearl_provider::types::{
    ChatMessage, CompletionRequest, Function, ImagePart, Role, ToolCall, ToolSpec,
};
use pearl_provider::{Dialect, Effort, Provider, RefusalKind, Summary};
use rstest::rstest;
use serde_json::json;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("gpt-4.1"),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        tools: vec![],
        effort: None,
        summary: None,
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
fn given_a_request_when_serialized_then_model_and_input_items_use_the_responses_shape() {
    let mut req = request();
    req.messages
        .insert(0, ChatMessage::new(Role::System, "be brief"));
    let body = request_body(&req, false);
    assert_eq!(body["model"], json!("gpt-4.1"));
    assert!(body.get("messages").is_none());
    assert_eq!(body["input"][0]["role"], json!("system"));
    assert_eq!(body["input"][0]["content"], json!("be brief"));
    assert_eq!(body["input"][1]["role"], json!("user"));
    assert_eq!(body["input"][1]["content"], json!("hi"));
    assert!(body.get("stream").is_none());
}

#[rstest]
fn given_images_tool_calls_and_tools_when_serialized_then_input_and_tools_match() {
    let mut req = request();
    req.messages.push(
        ChatMessage::new(Role::User, "look at this").with_images(vec![ImagePart::new(
            "1",
            "image/png",
            b"Man".to_vec(),
        )]),
    );
    req.messages
        .push(ChatMessage::assistant_calls(vec![ToolCall {
            id: String::from("c1"),
            kind: String::from("function"),
            function: Function {
                name: String::from("read"),
                arguments: String::from(r#"{"path":"a.txt"}"#),
            },
        }]));
    req.messages
        .push(ChatMessage::tool_result("c1", "the notes"));
    req.tools.push(ToolSpec::new(
        "read",
        "read a file",
        json!({"type": "object"}),
    ));

    let body = request_body(&req, false);
    assert_eq!(body["input"][1]["content"][1]["type"], json!("input_image"));
    assert_eq!(
        body["input"][1]["content"][1]["image_url"],
        json!("data:image/png;base64,TWFu")
    );
    assert_eq!(body["input"][2]["type"], json!("function_call"));
    assert_eq!(body["input"][2]["call_id"], json!("c1"));
    assert_eq!(body["input"][2]["name"], json!("read"));
    assert_eq!(body["input"][3]["type"], json!("function_call_output"));
    assert_eq!(body["input"][3]["call_id"], json!("c1"));
    assert_eq!(body["input"][3]["output"], json!("the notes"));
    assert_eq!(body["tools"][0]["type"], json!("function"));
    assert_eq!(body["tools"][0]["name"], json!("read"));
    assert_eq!(body["tools"][0]["parameters"]["type"], json!("object"));
}

#[rstest]
fn given_an_effort_when_serialized_then_reasoning_effort_is_set() {
    let mut req = request();
    req.effort = Some(Effort::High);
    assert_eq!(
        request_body(&req, false)["reasoning"]["effort"],
        json!("high")
    );

    req.effort = Some(Effort::Off);
    assert_eq!(
        request_body(&req, false)["reasoning"]["effort"],
        json!("none")
    );

    req.effort = None;
    assert!(request_body(&req, false).get("reasoning").is_none());
}

#[rstest]
fn given_a_summary_when_serialized_then_reasoning_summary_is_set_alone_or_with_effort() {
    let mut req = request();
    req.summary = Some(Summary::Concise);
    assert_eq!(
        request_body(&req, false)["reasoning"]["summary"],
        json!("concise")
    );
    assert!(
        request_body(&req, false)["reasoning"]
            .get("effort")
            .is_none()
    );

    req.effort = Some(Effort::High);
    req.summary = Some(Summary::Detailed);
    assert_eq!(
        request_body(&req, false)["reasoning"],
        json!({"effort": "high", "summary": "detailed"})
    );

    req.summary = Some(Summary::Auto);
    assert_eq!(
        request_body(&req, false)["reasoning"]["summary"],
        json!("auto")
    );

    req.summary = None;
    req.effort = None;
    assert!(request_body(&req, false).get("reasoning").is_none());
}

#[rstest]
fn given_a_response_body_when_parsed_then_content_reasoning_tool_calls_and_usage_are_kept() {
    let body = r#"{
        "model":"gpt-4.1",
        "output":[
            {"type":"reasoning","summary":[{"type":"summary_text","text":"thinking it over"}]},
            {"type":"message","content":[{"type":"output_text","text":"the answer"}]},
            {"type":"function_call","call_id":"c1","name":"read","arguments":"{\"path\":\"a\"}"}
        ],
        "usage":{"input_tokens":100,"output_tokens":20,"input_tokens_details":{"cached_tokens":40},"cost":0.0005}
    }"#;
    let done = parse_response(body).unwrap();
    assert_eq!(done.content, "the answer");
    assert_eq!(done.reasoning.as_deref(), Some("thinking it over"));
    assert_eq!(done.model, "gpt-4.1");
    assert_eq!(done.tool_calls.len(), 1);
    assert_eq!(done.tool_calls[0].id, "c1");
    assert_eq!(done.tool_calls[0].function.name, "read");
    assert_eq!(done.usage.prompt_tokens, 100);
    assert_eq!(done.usage.completion_tokens, 20);
    assert_eq!(done.usage.cached_tokens, 40);
    assert_eq!(done.usage.cost_nano_usd, Some(500_000));
}

#[rstest]
fn given_no_output_when_parsed_then_empty_response_error() {
    assert!(parse_response(r#"{"model":"m","output":[]}"#).is_err());
    assert!(parse_response(r#"{"model":"m"}"#).is_err());
}

#[rstest]
fn given_refusal_wording_when_classified_then_the_contract_kind_is_clear() {
    assert_eq!(
        refusal_kind("Unsupported parameter: 'reasoning_effort' is not supported"),
        RefusalKind::ThinkingField
    );
    assert_eq!(
        refusal_kind("Invalid value for 'reasoning_effort': 'high' is not supported"),
        RefusalKind::ThinkingRung
    );
    assert_eq!(
        refusal_kind("This model's maximum context length is 128000 tokens"),
        RefusalKind::ContextOverflow
    );
    assert_eq!(refusal_kind("Invalid 'model'"), RefusalKind::Other);
}

#[tokio::test]
async fn given_a_provider_when_a_request_is_sent_then_the_responses_path_and_bearer_arrive() {
    let (url, handle) = serve_once(
        r#"{"model":"gpt-4.1","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}"#,
    );
    let provider = OpenAiResponsesProvider::new(format!("{url}/v1"), "sk-test");
    let done = provider.stream(request(), &mut |_| {}).await.unwrap();
    assert_eq!(done.content, "ok");
    let seen = handle.join().unwrap();
    assert!(seen.starts_with("POST /v1/responses "), "{seen}");
    assert!(
        seen.to_lowercase()
            .contains("authorization: bearer sk-test"),
        "{seen}"
    );
}
