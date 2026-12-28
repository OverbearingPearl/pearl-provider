//! Stories for the OpenAI Responses streaming path.

use std::io::Write;
use std::net::TcpListener;

use pearl_openai_responses::{OpenAiResponsesProvider, parse_response};
use pearl_provider::types::{ChatMessage, CompletionRequest, Delta, Role};
use pearl_provider::{Dialect, Provider};
use rstest::rstest;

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

const WHOLE: &str = r#"{"model":"gpt-4.1","output":[{"type":"message","content":[{"type":"output_text","text":"Hello"}]},{"type":"reasoning","summary":[{"type":"summary_text","text":"think"}]},{"type":"function_call","call_id":"call_1","name":"read","arguments":"{\"path\":\"a.txt\"}"}],"usage":{"input_tokens":10,"output_tokens":5,"input_tokens_details":{"cached_tokens":4}}}"#;

fn stream_body() -> String {
    format!(
        concat!(
            "event: response.created\n",
            "data: {{\"type\":\"response.created\",\"response\":{{\"model\":\"gpt-4.1\"}}}}\n\n",
            "event: response.output_text.delta\n",
            "data: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"Hel\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"lo\"}}\n\n",
            "event: response.reasoning_summary_text.delta\n",
            "data: {{\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_1\",\"delta\":\"think\"}}\n\n",
            "event: response.output_item.added\n",
            "data: {{\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"read\",\"arguments\":\"\"}}}}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":2,\"delta\":\"{{\\\"path\\\":\"}}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":2,\"delta\":\"\\\"a.txt\\\"}}\"}}\n\n",
            "event: response.output_item.done\n",
            "data: {{\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"read\",\"arguments\":\"{{\\\"path\\\":\\\"a.txt\\\"}}\"}}}}\n\n",
            "event: response.completed\n",
            "data: {{\"type\":\"response.completed\",\"response\":{}}}\n\n",
        ),
        WHOLE
    )
}

#[rstest]
#[tokio::test]
async fn given_a_responses_stream_when_read_then_deltas_arrive_and_the_completion_matches_the_whole_parse()
 {
    let body: &'static str = Box::leak(stream_body().into_boxed_str());
    let (url, handle) = serve_sse(body);
    let provider = OpenAiResponsesProvider::new(url, "");
    let mut deltas: Vec<Delta> = Vec::new();
    let completion = provider
        .stream(request(), &mut |delta| deltas.push(delta))
        .await
        .unwrap();
    let seen = handle.join().unwrap();
    assert!(seen.contains("\"stream\":true"), "no stream flag:\n{seen}");
    assert_eq!(
        deltas,
        vec![
            Delta::Text(String::from("Hel")),
            Delta::Text(String::from("lo")),
            Delta::Reasoning(String::from("think")),
            Delta::ToolCall {
                index: 0,
                id: Some(String::from("call_1")),
                name: Some(String::from("read")),
                arguments: String::from("{\"path\":"),
            },
            Delta::ToolCall {
                index: 0,
                id: Some(String::from("call_1")),
                name: Some(String::from("read")),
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
        r#"{"error":{"message":"streaming is not supported by this server"}}"#,
        WHOLE,
    );
    let provider = OpenAiResponsesProvider::new(url, "");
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
