//! Stories for the Anthropic Messages streaming path.

use std::io::Write;
use std::net::TcpListener;

use pearl_anthropic_messages::{AnthropicProvider, parse_response};
use pearl_provider::types::{ChatMessage, CompletionRequest, Delta, Role};
use pearl_provider::{Dialect, Provider};
use rstest::rstest;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("claude-test"),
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

const WHOLE: &str = r#"{"model":"claude-test","content":[{"type":"thinking","thinking":"think"},{"type":"text","text":"Hello"},{"type":"tool_use","id":"toolu_1","name":"read","input":{"path":"a.txt"}}],"usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":4}}"#;

const STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-test\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1,\"cache_read_input_tokens\":4}}}\n\n",
    "event: ping\n",
    "data: {\"type\":\"ping\"}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"think\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read\",\"input\":{}}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"a.txt\\\"}\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

#[rstest]
#[tokio::test]
async fn given_an_anthropic_stream_when_read_then_deltas_arrive_and_the_completion_matches_the_whole_parse()
 {
    let (url, handle) = serve_sse(STREAM);
    let provider = AnthropicProvider::new(url, "");
    let mut deltas: Vec<Delta> = Vec::new();
    let completion = provider
        .stream(request(), &mut |delta| deltas.push(delta))
        .await
        .unwrap();
    let seen = handle.join().unwrap();
    assert!(seen.contains("\"stream\":true"), "no stream flag:\n{seen}");
    assert!(
        seen.to_lowercase().contains("anthropic-version"),
        "no version header:\n{seen}"
    );
    assert_eq!(
        deltas,
        vec![
            Delta::Reasoning(String::from("think")),
            Delta::Text(String::from("Hel")),
            Delta::Text(String::from("lo")),
            Delta::ToolCall {
                index: 0,
                id: Some(String::from("toolu_1")),
                name: Some(String::from("read")),
                arguments: String::new(),
            },
            Delta::ToolCall {
                index: 0,
                id: None,
                name: None,
                arguments: String::from("{\"path\":"),
            },
            Delta::ToolCall {
                index: 0,
                id: None,
                name: None,
                arguments: String::from("\"a.txt\"}"),
            },
        ]
    );
    assert_eq!(completion, parse_response(WHOLE).unwrap());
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
async fn given_a_server_that_refuses_streaming_when_read_then_the_whole_answer_returns_with_no_deltas()
 {
    let (url, handle) = serve_fallback(
        400,
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"streaming is not supported by this server"}}"#,
        WHOLE,
    );
    let provider = AnthropicProvider::new(url, "");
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
    assert_eq!(completion, parse_response(WHOLE).unwrap());
    assert!(
        seen[0].contains("\"stream\":true"),
        "the first request did not try to stream:\n{}",
        seen[0]
    );
    assert!(
        !seen[1].contains("\"stream\":true"),
        "the fallback request asked for a stream:\n{}",
        seen[1]
    );
}
