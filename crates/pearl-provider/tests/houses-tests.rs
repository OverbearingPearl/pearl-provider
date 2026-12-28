//! Stories for choosing where a request goes, and who pays for it.
//!
//! The endpoint is part of the model choice, so it has to be read per request:
//! a client built at launch would send the new model's name to the old model's
//! server. A local endpoint that wants no key is a normal answer, not a reason
//! to refuse to run.

use std::sync::Mutex;

use pearl_provider::Houses;
use rstest::rstest;

/// The environment is a key set for this run, so it wins over a file that
/// serves every tool on the machine -- and it is read under the house's own
/// name, so the surface and the request cannot spell the lookup differently.
static ENV_LOCK: Mutex<()> = Mutex::new(());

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
    // This story also reads the environment, so it holds the same lock as the
    // stories that set a key there.
    let _held = ENV_LOCK.lock().unwrap();
    let old = std::env::var("PEARL_API_KEY").ok();
    let old_local = std::env::var("127_API_KEY").ok();
    unsafe { std::env::remove_var("PEARL_API_KEY") };
    unsafe { std::env::remove_var("127_API_KEY") };
    let h = Houses::new("http://127.0.0.1:11434/v1", String::new).with_authinfo(None);
    assert!(
        h.credential().is_none(),
        "a keyless endpoint was handed somebody else's key"
    );
    restore("PEARL_API_KEY", old);
    restore("127_API_KEY", old_local);
}

/// The environment is a key set for this run, so it wins over a file that
/// serves every tool on the machine -- and it is read under the house's own
/// name, so the surface and the request cannot spell the lookup differently.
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

#[rstest]
fn given_a_bare_ip_endpoint_when_the_credential_is_asked_for_then_the_fixed_variable_serves_it() {
    let _held = ENV_LOCK.lock().unwrap();
    let old = std::env::var("PEARL_API_KEY").ok();
    let old_192 = std::env::var("192_API_KEY").ok();
    // Edition 2024 marks env mutation unsafe; the lock is what makes it sound.
    unsafe { std::env::set_var("PEARL_API_KEY", "sk-from-the-lan") };
    let h = Houses::new("http://192.168.1.9:8000/v1", String::new).with_authinfo(None);
    let got = h
        .credential()
        .expect("the key for a bare IP was not found under PEARL_API_KEY");
    assert_eq!(
        got.key, "sk-from-the-lan",
        "the environment's key was not read"
    );
    restore("PEARL_API_KEY", old);
    restore("192_API_KEY", old_192);
}

#[rstest]
fn given_a_hyphenated_host_when_the_credential_is_asked_for_then_the_fixed_variable_serves_it() {
    let _held = ENV_LOCK.lock().unwrap();
    let old = std::env::var("PEARL_API_KEY").ok();
    let old_box = std::env::var("LLM_BOX_API_KEY").ok();
    // Edition 2024 marks env mutation unsafe; the lock is what makes it sound.
    unsafe { std::env::set_var("PEARL_API_KEY", "sk-from-the-box") };
    let h = Houses::new("http://llm-box.lan:8000/v1", String::new).with_authinfo(None);
    let got = h
        .credential()
        .expect("the key for a hyphenated host was not found under PEARL_API_KEY");
    assert_eq!(
        got.key, "sk-from-the-box",
        "the environment's key was not read"
    );
    restore("PEARL_API_KEY", old);
    restore("LLM_BOX_API_KEY", old_box);
}

#[rstest]
fn given_a_house_host_when_the_fixed_variable_is_set_then_the_houses_own_variable_still_wins() {
    let _held = ENV_LOCK.lock().unwrap();
    let old_pearl = std::env::var("PEARL_API_KEY").ok();
    let old_deep = std::env::var("DEEPSEEK_API_KEY").ok();
    // Edition 2024 marks env mutation unsafe; the lock is what makes it sound.
    unsafe { std::env::set_var("PEARL_API_KEY", "sk-for-a-lan") };
    unsafe { std::env::set_var("DEEPSEEK_API_KEY", "sk-for-deepseek") };
    let h = Houses::new("https://api.deepseek.com", String::new).with_authinfo(None);
    let got = h.credential().expect("the house's own key was not found");
    assert_eq!(
        got.key, "sk-for-deepseek",
        "the fixed variable was borrowed by a house that has its own"
    );
    restore("PEARL_API_KEY", old_pearl);
    restore("DEEPSEEK_API_KEY", old_deep);
}

fn restore(var: &str, old: Option<String>) {
    match old {
        Some(v) => unsafe { std::env::set_var(var, v) },
        None => unsafe { std::env::remove_var(var) },
    }
}
