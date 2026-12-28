//! Stories for the OpenAI-compatible chat completions streaming path.

use std::io::Write;
use std::net::TcpListener;

use pearl_openai_chat_completions::{OpenAiProvider, parse_response};
use pearl_provider::types::{ChatMessage, Completion, CompletionRequest, Delta, Role};
use pearl_provider::{Dialect, Provider};
use rstest::rstest;

fn request() -> CompletionRequest {
    CompletionRequest {
        model: String::from("deepseek-chat"),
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
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"a.txt\\\"}\"}}]}}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: {\"model\":\"deepseek-chat\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"prompt_cache_hit_tokens\":4}}\n\n",
    "data: [DONE]\n\n",
);

#[rstest]
#[tokio::test]
async fn given_a_stream_when_read_then_deltas_arrive_and_the_whole_completion_matches_the_non_streaming_parse()
 {
    let (url, handle) = serve_sse(STREAM);
    let provider = OpenAiProvider::new(url, "");
    let mut deltas: Vec<Delta> = Vec::new();
    let completion: Completion = provider
        .stream(request(), &mut |delta| deltas.push(delta))
        .await
        .unwrap();
    let seen = handle.join().unwrap();
    assert!(
        seen.contains("\"stream\":true"),
        "the request did not ask for a stream:\n{seen}"
    );
    assert!(
        seen.contains("stream_options") && seen.contains("include_usage"),
        "the request did not ask the endpoint for usage:\n{seen}"
    );
    assert_eq!(
        deltas,
        vec![
            Delta::Reasoning(String::from("think ")),
            Delta::Text(String::from("Hel")),
            Delta::Text(String::from("lo")),
            Delta::ToolCall {
                index: 0,
                id: Some(String::from("call_1")),
                name: Some(String::from("read")),
                arguments: String::from("{\"pa"),
            },
            Delta::ToolCall {
                index: 0,
                id: None,
                name: None,
                arguments: String::from("th\":\"a.txt\"}"),
            },
        ]
    );
    let whole = r#"{"model":"deepseek-chat","choices":[{"message":{"content":"Hello","reasoning_content":"think ","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.txt\"}"}}]}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_cache_hit_tokens":4}}"#;
    assert_eq!(completion, parse_response(whole).unwrap());
}

#[rstest]
#[tokio::test]
async fn given_a_role_only_chunk_when_streamed_then_it_is_not_reported_as_content() {
    let body: &'static str = "data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: [DONE]\n\n";
    let (url, handle) = serve_sse(body);
    let provider = OpenAiProvider::new(url, "");
    let mut deltas: Vec<Delta> = Vec::new();
    provider
        .stream(request(), &mut |delta| deltas.push(delta))
        .await
        .unwrap();
    handle.join().unwrap();
    assert!(
        deltas.is_empty(),
        "a role-only chunk was reported as content: {deltas:?}"
    );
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
    let whole = r#"{"model":"deepseek-chat","choices":[{"message":{"content":"whole answer"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#;
    let (url, handle) = serve_fallback(
        400,
        r#"{"error":{"message":"stream is not supported by this server"}}"#,
        whole,
    );
    let provider = OpenAiProvider::new(url, "");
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
    assert_eq!(completion, parse_response(whole).unwrap());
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
