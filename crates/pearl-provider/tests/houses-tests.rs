//! Stories for choosing where a request goes, and who pays for it.
//!
//! The endpoint is part of the model choice, so it has to be read per request:
//! a client built at launch would send the new model's name to the old model's
//! server. A local endpoint that wants no key is a normal answer, not a reason
//! to refuse to run.

use std::sync::Mutex;

use pearl_provider::Houses;
use rstest::rstest;

#[rstest]
fn given_a_candidate_that_names_no_endpoint_when_it_is_chosen_then_the_launch_endpoint_stands() {
    let h = Houses::new("https://api.deepseek.com/v1", String::new);
    assert_eq!(h.endpoint(), "https://api.deepseek.com/v1");
}

#[rstest]
fn given_a_chosen_endpoint_when_the_choice_changes_then_the_next_request_goes_elsewhere() {
    let chosen = std::sync::Arc::new(std::sync::Mutex::new(String::from("http://a:1/v1")));
    let read = chosen.clone();
    let h = Houses::new("https://api.deepseek.com/v1", move || {
        read.lock().unwrap().clone()
    });
    assert_eq!(h.endpoint(), "http://a:1/v1");
    *chosen.lock().unwrap() = String::from("http://b:2/v1");
    assert_eq!(
        h.endpoint(),
        "http://b:2/v1",
        "the endpoint was decided once and never read again"
    );
}

#[rstest]
fn given_an_endpoint_with_no_key_anywhere_when_it_is_asked_then_nothing_is_borrowed() {
    let h = Houses::new("http://127.0.0.1:11434/v1", String::new).with_authinfo(None);
    assert!(
        h.credential().is_none(),
        "a keyless endpoint was handed somebody else's key"
    );
}

/// The environment is a key set for this run, so it wins over a file that
/// serves every tool on the machine -- and it is read under the house's own
/// name, so the surface and the request cannot spell the lookup differently.
static ENV_LOCK: Mutex<()> = Mutex::new(());

#[rstest]
fn given_a_key_in_the_environment_and_one_in_the_file_when_the_credential_is_asked_for_then_the_environment_serves_it()
 {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("authinfo");
    std::fs::write(
        &path,
        "machine api.deepseek.com login me password sk-from-the-file\n",
    )
    .unwrap();
    let _held = ENV_LOCK.lock().unwrap();
    let old = std::env::var("DEEPSEEK_API_KEY").ok();
    // Edition 2024 marks env mutation unsafe; the lock is what makes it sound.
    unsafe { std::env::set_var("DEEPSEEK_API_KEY", "sk-from-the-shell") };
    let h = Houses::new("https://api.deepseek.com", String::new).with_authinfo(Some(path));
    let got = h
        .credential()
        .expect("the key in the environment was not found");
    assert_eq!(
        got.key, "sk-from-the-shell",
        "the file's key shadowed the one set for this run"
    );
    assert_eq!(
        got.provider, "deepseek",
        "the house the key belongs to was not named"
    );
    match old {
        Some(v) => unsafe { std::env::set_var("DEEPSEEK_API_KEY", v) },
        None => unsafe { std::env::remove_var("DEEPSEEK_API_KEY") },
    }
}
