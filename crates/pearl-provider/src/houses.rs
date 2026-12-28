//! houses --- the endpoint and the key, found at the moment of the request.
//!
//! A model choice is an endpoint and an id, and the human may change it while
//! the work runs. A client built once at launch cannot follow that: it would
//! send the new model's name to the old model's server. So the loop holds one
//! of these instead, and each request asks where it is going and who is paying
//! before it opens a connection. A local server that wants no key is answered
//! the same way -- no key is a valid answer, not a failure to start.
//!
//! This type resolves *where* and *who*; turning that into a request is the
//! job of a protocol crate.

use std::path::PathBuf;

use crate::auth::{self, Credential};

/// Routes each request to the endpoint in force, resolving its key at use.
pub struct Houses<F> {
    launch: String,
    choose: F,
    authinfo: Option<PathBuf>,
}

impl<F: Fn() -> String> Houses<F> {
    /// `launch` is where a candidate that names no endpoint goes; `choose`
    /// reads the endpoint in force, and may return empty to mean that one.
    pub fn new(launch: impl Into<String>, choose: F) -> Self {
        Self {
            launch: launch.into(),
            choose,
            authinfo: auth::default_path(),
        }
    }

    /// Read credentials from somewhere other than `~/.authinfo`.
    pub fn with_authinfo(mut self, path: Option<PathBuf>) -> Self {
        self.authinfo = path;
        self
    }

    /// The base URL this request will be sent to.
    pub fn endpoint(&self) -> String {
        let chosen = (self.choose)();
        let endpoint = if chosen.is_empty() {
            self.launch.clone()
        } else {
            chosen
        };
        // The house is read off this string before the request is built, so a
        // pasted trailing line break has to leave before the key lookup, not
        // only before the send.
        endpoint.trim().to_string()
    }

    /// The key for that endpoint, or none. The house's own env var wins over
    /// the file: a key set for this run is a deliberate override of a file
    /// that serves every tool on the machine. No other house's key is
    /// borrowed -- a wrong key is worse than no key, because it is sent.
    pub fn credential(&self) -> Option<Credential> {
        let host = auth::host_of(&self.endpoint());
        let var = key_var(&host);
        if let Some(key) = std::env::var(&var).ok().filter(|k| !k.is_empty()) {
            return Some(Credential {
                key,
                provider: auth::provider_name(&host),
            });
        }
        let path = self.authinfo.clone()?;
        auth::resolve(&host, None, &path)
    }

    /// The house this endpoint belongs to.
    pub fn house(&self) -> String {
        let endpoint = self.endpoint();
        auth::provider_name(&auth::host_of(&endpoint))
    }
}

/// The variable a host's key is read from: the house's name in capitals, or
/// `PEARL_API_KEY` when that name is no shell variable. A bare IP gives
/// `192_API_KEY` and a hyphenated host `LLM-BOX_API_KEY`; neither can be
/// exported, so a key sent to one of those servers has to arrive some other
/// way -- and one fixed name is the only way an environment can offer it.
fn key_var(host: &str) -> String {
    let house = auth::provider_name(host);
    let legal = house
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
        && house.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if legal {
        format!("{}_API_KEY", house.to_uppercase())
    } else {
        String::from("PEARL_API_KEY")
    }
}
