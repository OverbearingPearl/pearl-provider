//! summary --- how much of its thinking the model should hand back.
//!
//! Effort says how hard to think; this says whether the endpoint should also
//! send a summary of that thinking back with the answer. `None` on the request
//! is the off switch: send nothing and let the endpoint's default stand.

/// How much reasoning summary to ask for, as the human means it. `None` is
/// `off`: send nothing and leave the choice to the endpoint. Which of these a
/// given endpoint can actually express is the protocol crate's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Summary {
    /// Let the endpoint decide whether, and how much, to summarise.
    Auto,
    /// A short summary of the thinking.
    Concise,
    /// The fullest summary the endpoint will give.
    Detailed,
}

impl Summary {
    /// Every choice the switch offers, for a list that shows all of them.
    pub const ALL: [Summary; 3] = [Summary::Auto, Summary::Concise, Summary::Detailed];

    /// Every choice, in menu order.
    pub fn all() -> &'static [Summary] {
        &Summary::ALL
    }

    /// The word on the wire and in the prompt.
    pub fn as_str(self) -> &'static str {
        match self {
            Summary::Auto => "auto",
            Summary::Concise => "concise",
            Summary::Detailed => "detailed",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "auto" => Some(Summary::Auto),
            "concise" => Some(Summary::Concise),
            "detailed" => Some(Summary::Detailed),
            _ => None,
        }
    }
}
