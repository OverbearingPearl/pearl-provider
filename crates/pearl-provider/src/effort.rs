//! effort --- how hard the model should think, as the human means it.
//!
//! One ladder is shared by every provider and every surface. A protocol crate
//! translates a rung into the field that endpoint understands; the rung itself
//! never changes meaning.

/// How hard the model should think, as the human means it. `None` is `auto`:
/// send nothing and leave the choice to the endpoint. Which of these a given
/// endpoint can actually express is `Dialect`'s answer, not this enum's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// The model does not think. Not the same as `auto`, which sends nothing
    /// and leaves the decision to the endpoint.
    Off,
    Minimal,
    Low,
    Medium,
    High,
    /// Above `high` on the houses that invented a word for it.
    XHigh,
    /// Everything the endpoint will give. Not every house has a word for it.
    Max,
}

impl Effort {
    /// The one ladder: every rung any house speaks, weakest first. A dialect
    /// says some of it; the words never change meaning, which is what lets the
    /// same menu stand in front of every endpoint.
    pub const LADDER: [Effort; 7] = [
        Effort::Off,
        Effort::Minimal,
        Effort::Low,
        Effort::Medium,
        Effort::High,
        Effort::XHigh,
        Effort::Max,
    ];

    /// Every rung on the ladder, for a list that shows all of them.
    pub fn ladder() -> &'static [Effort] {
        &Effort::LADDER
    }

    /// The word on the wire and in the prompt.
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
            Effort::Max => "max",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "off" => Some(Effort::Off),
            "minimal" => Some(Effort::Minimal),
            "low" => Some(Effort::Low),
            "medium" => Some(Effort::Medium),
            "high" => Some(Effort::High),
            "xhigh" => Some(Effort::XHigh),
            "max" => Some(Effort::Max),
            _ => None,
        }
    }
}
