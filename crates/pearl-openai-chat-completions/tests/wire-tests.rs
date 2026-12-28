//! Stories for the fields the wire carries, and for how much of a ladder one
//! refusal takes with it.
//!
//! A rung on a ladder is a word the human picked; the wire wants a field, and
//! sometimes a number. Getting that arithmetic wrong blames the endpoint for
//! our own sum.

use pearl_openai_chat_completions::wire::{
    Width, effort_word, refusal_kind, refusal_width, thinking_fields, thinking_fields_for,
};
use pearl_provider::{Dialect, Effort, RefusalKind};
use rstest::rstest;

#[rstest]
fn given_a_sentence_about_the_parameter_when_it_is_read_then_the_whole_ladder_is_meant() {
    let said = "Unsupported parameter: 'reasoning_effort' is not supported with this model.";
    assert_eq!(refusal_width(said), Width::Field);
}

#[rstest]
fn given_a_sentence_about_a_value_when_it_is_read_then_one_rung_is_meant() {
    let said = "Invalid value for 'reasoning_effort': 'high' is not supported. Try low, medium.";
    assert_eq!(refusal_width(said), Width::Rung);
}

#[rstest]
fn given_a_sentence_nobody_expected_when_it_is_read_then_the_narrow_reading_wins() {
    // Being wrong narrowly costs one more round trip; being wrong widely
    // throws away a setting the endpoint would have honoured.
    assert_eq!(refusal_width("400 Bad Request"), Width::Rung);
}

#[rstest]
fn given_an_anthropic_style_endpoint_when_a_rung_is_asked_for_then_the_budget_leaves_room_under_max_tokens()
 {
    let fields = thinking_fields(Dialect::Anthropic, Some(Effort::Max), 128_000).unwrap();
    let max = fields["max_tokens"].as_u64().unwrap();
    let budget = fields["thinking"]["budget_tokens"].as_u64().unwrap();
    assert!(max > 0, "the endpoint requires a ceiling and none was sent");
    assert!(
        budget * 2 <= max,
        "the budget would be refused by the endpoint's own rule"
    );
    assert_eq!(fields["thinking"]["type"], "enabled");
}

#[rstest]
fn given_a_narrow_window_when_a_high_rung_is_asked_for_then_the_budget_is_clamped_rather_than_sent()
{
    let fields = thinking_fields(Dialect::Anthropic, Some(Effort::Max), 8_192).unwrap();
    let max = fields["max_tokens"].as_u64().unwrap();
    let budget = fields["thinking"]["budget_tokens"].as_u64().unwrap();
    assert!(budget * 2 <= max, "{budget} does not fit under {max}");
    assert!(
        budget >= 1_024,
        "the endpoint refuses a budget below its floor: {budget}"
    );
}

#[rstest]
fn given_auto_when_the_request_is_built_then_no_thinking_field_is_sent() {
    assert_eq!(thinking_fields(Dialect::Anthropic, None, 128_000), None);
    assert_eq!(thinking_fields(Dialect::Qwen, None, 128_000), None);
}

#[rstest]
fn given_one_rung_when_the_budget_houses_and_the_word_houses_are_asked_then_they_mean_the_same_strength()
 {
    // One ladder, one meaning per rung: the number a budget house gets is the
    // rung's place in the same order the word houses read as a word, so
    // `xhigh` sits above `high` and below `max` wherever it lands.
    let ladder = pearl_provider::Effort::ladder();
    let mut last = 0;
    for rung in ladder {
        let fields = thinking_fields(Dialect::Anthropic, Some(*rung), 128_000);
        let asked = match &fields {
            None => 0,
            Some(m) => {
                if let Some(thinking) = m.get("thinking") {
                    thinking["budget_tokens"].as_u64().unwrap()
                } else {
                    0
                }
            }
        };
        assert!(
            asked >= last,
            "{} asked for less than the rung below it",
            rung.as_str()
        );
        last = asked;
    }
}

#[rstest]
fn given_the_whole_ladder_when_each_dialect_is_asked_then_the_number_houses_say_all_of_it() {
    let whole = pearl_provider::Effort::ladder().len();
    // A budget house has somewhere to put every rung; a word house says the
    // words that exist and nothing more.
    for dialect in [Dialect::DeepSeek, Dialect::Qwen, Dialect::Anthropic] {
        assert_eq!(
            dialect.rungs().len(),
            whole,
            "{} lost a rung it could carry",
            dialect.as_str()
        );
    }
    assert_eq!(
        Dialect::OpenAi.rungs().len(),
        whole - 1,
        "openai has no word for max"
    );
    assert!(Dialect::Glm.rungs().len() < whole);
    assert!(Dialect::Silent.rungs().is_empty());
}

#[rstest]
fn given_the_newest_rung_when_a_word_house_is_asked_then_it_arrives_as_the_word_it_invented() {
    // `xhigh` is not a word every endpoint knows, but the one that invented it
    // reads it as itself -- dropping the rung would lose a strength this
    // house can be asked for.
    assert_eq!(
        effort_word(Dialect::OpenAi, Some(Effort::XHigh)).as_deref(),
        Some("xhigh")
    );
    assert_eq!(
        effort_word(Dialect::OpenAi, Some(Effort::Off)).as_deref(),
        Some("none")
    );
    assert_eq!(effort_word(Dialect::Qwen, Some(Effort::XHigh)), None);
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
    assert_eq!(
        refusal_kind("Invalid 'model': no such model exists"),
        RefusalKind::Other
    );
}

#[rstest]
fn given_a_deepseek_dialect_when_off_is_asked_then_the_thinking_toggle_is_disabled_without_an_off_word()
 {
    let fields = thinking_fields(Dialect::DeepSeek, Some(Effort::Off), 128_000).unwrap();
    assert_eq!(fields["thinking"]["type"], "disabled");
    assert!(
        fields.get("reasoning_effort").is_none(),
        "DeepSeek rejects the literal effort word `off`"
    );
    assert_eq!(
        effort_word(Dialect::DeepSeek, Some(Effort::Off)),
        None,
        "the toggle carries off, not the word field"
    );
}

#[rstest]
fn given_a_deepseek_dialect_when_a_rung_is_asked_then_thinking_is_enabled_with_that_strength() {
    for rung in [
        Effort::Minimal,
        Effort::Low,
        Effort::Medium,
        Effort::High,
        Effort::XHigh,
        Effort::Max,
    ] {
        let fields = thinking_fields(Dialect::DeepSeek, Some(rung), 128_000).unwrap();
        assert_eq!(fields["thinking"]["type"], "enabled");
        assert_eq!(fields["reasoning_effort"], rung.as_str());
    }
    assert_eq!(thinking_fields(Dialect::DeepSeek, None, 128_000), None);
}

#[rstest]
fn given_an_older_deepseek_model_when_a_rung_is_asked_then_only_the_toggle_is_sent() {
    let fields = thinking_fields_for(
        Dialect::DeepSeek,
        "deepseek-reasoner",
        Some(Effort::High),
        128_000,
    )
    .unwrap();
    assert_eq!(fields["thinking"]["type"], "enabled");
    assert!(
        fields.get("reasoning_effort").is_none(),
        "older DeepSeek models take the toggle without a strength word"
    );
}

fn completion_request(
    dialect: Dialect,
    model: &str,
    messages: Vec<pearl_provider::ChatMessage>,
) -> pearl_provider::CompletionRequest {
    pearl_provider::CompletionRequest {
        model: model.to_string(),
        messages,
        tools: Vec::new(),
        effort: Some(Effort::High),
        summary: None,
        dialect,
        window: 128_000,
    }
}

fn call_message(reasoning: Option<&str>) -> pearl_provider::ChatMessage {
    let call = pearl_provider::ToolCall {
        id: String::from("call_1"),
        kind: String::from("function"),
        function: pearl_provider::Function {
            name: String::from("read"),
            arguments: String::from("{}"),
        },
    };
    let mut message = pearl_provider::ChatMessage::assistant_calls(vec![call]);
    if let Some(reasoning) = reasoning {
        message = message.with_reasoning(reasoning);
    }
    message
}

#[rstest]
fn given_a_deepseek_tool_call_without_reasoning_when_serialized_then_the_field_is_an_empty_string()
{
    let request = completion_request(
        Dialect::DeepSeek,
        "deepseek-flash",
        vec![call_message(None)],
    );
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(body["messages"][0]["reasoning_content"], "");
}

#[rstest]
fn given_a_deepseek_tool_call_with_reasoning_when_serialized_then_the_thinking_is_replayed() {
    let request = completion_request(
        Dialect::DeepSeek,
        "deepseek-flash",
        vec![call_message(Some("weighing the read"))],
    );
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(
        body["messages"][0]["reasoning_content"],
        "weighing the read"
    );
}

#[rstest]
fn given_a_deepseek_model_under_another_house_when_serialized_then_reasoning_is_still_replayed() {
    let request = completion_request(
        Dialect::Qwen,
        "deepseek-v4.1-flash-1017",
        vec![call_message(None)],
    );
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert_eq!(body["messages"][0]["reasoning_content"], "");
}

#[rstest]
fn given_a_non_deepseek_tool_call_when_serialized_then_no_reasoning_field_leaks() {
    let request = completion_request(
        Dialect::OpenAi,
        "gpt-5",
        vec![call_message(Some("private thinking"))],
    );
    let body = pearl_openai_chat_completions::wire::request_body(&request, false).unwrap();
    assert!(body["messages"][0].get("reasoning_content").is_none());
}
