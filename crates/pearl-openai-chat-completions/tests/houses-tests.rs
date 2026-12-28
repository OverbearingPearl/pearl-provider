//! Stories for choosing where a request goes, and who pays for it, through
//! the OpenAI-compatible chat completions wire.

use std::io::{Read, Write};
use std::net::TcpListener;

use pearl_openai_chat_completions::OpenAiHouses;
use pearl_provider::types::{ChatMessage, CompletionRequest, Role};
use pearl_provider::{Dialect, Houses, Provider};
use rstest::rstest;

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

#[tokio::test]
async fn given_a_keyless_local_endpoint_when_a_request_is_sent_then_it_arrives_with_no_authorization()
 {
    let (url, handle) = serve_once(r#"{"model":"m","choices":[{"message":{"content":"ok"}}]}"#);
    let h = OpenAiHouses::new(url, String::new).with_authinfo(None);
    let done = h.stream(request(), &mut |_| {}).await.unwrap();
    assert_eq!(done.content, "ok");
    let seen = handle.join().unwrap();
    assert!(
        !seen.to_lowercase().contains("authorization"),
        "a keyless endpoint was sent a header: {seen}"
    );
}

#[tokio::test]
async fn given_a_launch_address_copied_with_a_trailing_line_break_when_the_answer_is_asked_for_then_the_request_reaches_the_host()
 {
    let (url, handle) = serve_once(r#"{"model":"m","choices":[{"message":{"content":"ok"}}]}"#);
    let h = OpenAiHouses::new(format!("{url}\n"), String::new).with_authinfo(None);
    let done = h.stream(request(), &mut |_| {}).await.unwrap();
    assert_eq!(
        done.content, "ok",
        "the pasted line break broke the address"
    );
    let _ = handle.join().unwrap();
}

#[tokio::test]
async fn given_two_endpoints_when_the_choice_moves_then_the_request_follows_it() {
    let (url, handle) = serve_once(r#"{"model":"m","choices":[{"message":{"content":"second"}}]}"#);
    let h = OpenAiHouses::new("http://127.0.0.1:1/v1", move || url.clone()).with_authinfo(None);
    let done = h.stream(request(), &mut |_| {}).await.unwrap();
    assert_eq!(
        done.content, "second",
        "the request went to the launch endpoint instead"
    );
    let _ = handle.join().unwrap();
}

#[rstest]
fn given_a_plain_house_when_its_house_is_asked_for_then_it_names_the_endpoint_owner() {
    let h = Houses::new("https://api.deepseek.com", String::new);
    assert_eq!(h.house(), "deepseek");
}
