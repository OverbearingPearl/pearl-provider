//! Stories for the native Gemini streaming path.

use std::io::Write;
use std::net::TcpListener;

use pearl_gemini_generate_content::GeminiProvider;
use pearl_provider::types::{ChatMessage, CompletionRequest, Delta, Role};
use pearl_provider::{Dialect, Provider};
use rstest::rstest;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("gemini-test"),
        messages: vec![ChatMessage::new(Role::User, "hi")],
        tools: vec![],
        effort: None,
        summary: None,
        dialect: Dialect::OpenAi,
        window: 128_000,
    }
}

fn read_request(sock: &mut std::net::TcpStream) -> String {
    use std::io::Read;
    let mut data = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = sock.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
        if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..pos]).to_ascii_lowercase();
            let len = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= pos + 4 + len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&data).to_string()
}

fn serve_sse(body: &'static str) -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let seen = read_request(&mut sock);
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        sock.write_all(reply.as_bytes()).unwrap();
        seen
    });
    (url, handle)
}

const STREAM: &str = concat!(
    "data: {\"modelVersion\":\"gemini-test\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"think\",\"thought\":true}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hel\"}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"lo\"},{\"functionCall\":{\"name\":\"read\",\"args\":{\"path\":\"a.txt\"}}}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"parts\":[]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":4,\"thoughtsTokenCount\":1,\"cachedContentTokenCount\":3}}\n\n",
);

#[rstest]
#[tokio::test]
async fn given_a_gemini_stream_when_read_then_chunks_are_dispatched_and_usage_lands() {
    let (url, handle) = serve_sse(STREAM);
    let provider = GeminiProvider::new(url, "");
    let mut deltas: Vec<Delta> = Vec::new();
    let completion = provider
        .stream(request(), &mut |delta| deltas.push(delta))
        .await
        .unwrap();
    let seen = handle.join().unwrap();
    assert!(
        seen.contains("streamGenerateContent?alt=sse"),
        "the streaming endpoint was not used:\n{seen}"
    );
    assert_eq!(
        deltas,
        vec![
            Delta::Reasoning(String::from("think")),
            Delta::Text(String::from("Hel")),
            Delta::Text(String::from("lo")),
            Delta::ToolCall {
                index: 0,
                id: Some(String::from("call_0")),
                name: Some(String::from("read")),
                arguments: String::from("{\"path\":\"a.txt\"}"),
            },
        ]
    );
    assert_eq!(completion.content, "Hello");
    assert_eq!(completion.reasoning.as_deref(), Some("think"));
    assert_eq!(completion.model, "gemini-test");
    assert_eq!(completion.tool_calls.len(), 1);
    assert_eq!(completion.tool_calls[0].function.name, "read");
    assert_eq!(
        completion.tool_calls[0].function.arguments,
        "{\"path\":\"a.txt\"}"
    );
    assert_eq!(completion.usage.prompt_tokens, 10);
    assert_eq!(completion.usage.completion_tokens, 5);
    assert_eq!(completion.usage.cached_tokens, 3);
}

/// A server that refuses the streaming request once, then answers the whole
/// request with one JSON body; returns both request heads it saw.
fn serve_fallback(
    refusal_status: u16,
    refusal: &'static str,
    whole: &'static str,
) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for (status, body) in [(refusal_status, refusal), (200u16, whole)] {
            let (mut sock, _) = listener.accept().unwrap();
            seen.push(read_request(&mut sock));
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(response.as_bytes());
        }
        seen
    });
    (url, handle)
}

#[rstest]
#[tokio::test]
async fn given_a_server_that_refuses_streaming_when_read_then_generate_content_answers_whole_with_no_deltas()
 {
    let whole = r#"{"modelVersion":"gemini-test","candidates":[{"content":{"parts":[{"text":"whole answer"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}"#;
    let (url, handle) = serve_fallback(404, r#"{"error":{"message":"not found"}}"#, whole);
    let provider = GeminiProvider::new(url, "");
    let mut deltas: Vec<Delta> = Vec::new();
    let completion = provider
        .stream(request(), &mut |delta| deltas.push(delta))
        .await
        .unwrap();
    let seen = handle.join().unwrap();
    assert!(
        deltas.is_empty(),
        "a whole fallback reported deltas: {deltas:?}"
    );
    assert_eq!(completion.content, "whole answer");
    assert_eq!(completion.usage.prompt_tokens, 10);
    assert_eq!(completion.usage.completion_tokens, 2);
    assert!(
        seen[0].contains(":streamGenerateContent?alt=sse"),
        "the first request did not try to stream:\n{}",
        seen[0]
    );
    assert!(
        seen[1].contains(":generateContent"),
        "the fallback did not use generateContent:\n{}",
        seen[1]
    );
}
