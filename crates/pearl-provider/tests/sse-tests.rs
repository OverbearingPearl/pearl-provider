//! Stories for the shared SSE frame decoder.

use pearl_provider::{SseDecoder, SseEvent};

#[test]
fn given_bytes_split_across_chunks_when_decoded_then_lines_and_events_rejoin() {
    let mut decoder = SseDecoder::new();
    let mut out: Vec<SseEvent> = Vec::new();
    let body = concat!(
        "event: message_start\r\n",
        "data: {\"a\":1}\r\n",
        "\r\n",
        ": keepalive\r\n",
        "\r\n",
        "data: {\"b\":\r\n",
        "data: 2}\r\n",
        "\r\n",
    );
    for chunk in body.as_bytes().chunks(3) {
        decoder.push(chunk, &mut out);
    }
    decoder.finish(&mut out);
    assert_eq!(
        out,
        vec![
            SseEvent {
                event: Some(String::from("message_start")),
                data: String::from("{\"a\":1}"),
            },
            SseEvent {
                event: None,
                data: String::from("{\"b\":\n2}"),
            },
        ]
    );
}

#[test]
fn given_a_trailing_event_without_a_blank_line_when_finished_then_it_is_not_dropped() {
    let mut decoder = SseDecoder::new();
    let mut out: Vec<SseEvent> = Vec::new();
    decoder.push(b"data: {\"last\":true}", &mut out);
    assert!(out.is_empty(), "an open line was dispatched early");
    decoder.finish(&mut out);
    assert_eq!(
        out,
        vec![SseEvent {
            event: None,
            data: String::from("{\"last\":true}"),
        }]
    );
}
