use std::fmt;
use std::str::FromStr;

/// Which language to transcribe in.
///
/// English and Dutch are first-class; any other Whisper language code works
/// through [`Language::Other`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Language {
    /// Detect from the song itself (see `transcribe` for how songs that open
    /// with a long intro are handled).
    #[default]
    Auto,
    English,
    Dutch,
    /// Dutch and English in one song: transcribe in both, keep the better
    /// version of each line (see [`crate::mixed`]). About twice the Whisper time.
    Mixed,
    Other(String),
}

impl Language {
    /// The Whisper language code, or `None` for auto-detect.
    pub fn code(&self) -> Option<&str> {
        match self {
            Language::Auto | Language::Mixed => None,
            Language::English => Some("en"),
            Language::Dutch => Some("nl"),
            Language::Other(code) => Some(code.as_str()),
        }
    }

    pub fn from_code(code: &str) -> Language {
        match code {
            "en" => Language::English,
            "nl" => Language::Dutch,
            other => Language::Other(other.to_string()),
        }
    }

    /// A short prompt that nudges Whisper towards lyric-style output in the
    /// right language instead of subtitle boilerplate.
    pub fn lyrics_prompt(code: &str) -> &'static str {
        match code {
            "nl" => "Songtekst van een Nederlandstalig nummer.",
            _ => "Song lyrics.",
        }
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Language::Auto => f.write_str("auto"),
            Language::Mixed => f.write_str("mixed"),
            other => f.write_str(other.code().unwrap_or("auto")),
        }
    }
}

impl FromStr for Language {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        Ok(match s.as_str() {
            "" | "auto" => Language::Auto,
            "en" | "english" | "engels" => Language::English,
            "nl" | "dutch" | "nederlands" | "vlaams" | "flemish" => Language::Dutch,
            "mixed" | "mix" | "nl+en" | "en+nl" | "gemengd" => Language::Mixed,
            code if code.len() == 2 || code.len() == 3 => Language::from_code(code),
            _ => {
                return Err(format!(
                    "unknown language '{s}' (use auto, en, nl or a Whisper code)"
                ))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names_and_codes() {
        assert_eq!("NL".parse::<Language>().unwrap(), Language::Dutch);
        assert_eq!("english".parse::<Language>().unwrap(), Language::English);
        assert_eq!("auto".parse::<Language>().unwrap(), Language::Auto);
        assert_eq!("nl+en".parse::<Language>().unwrap(), Language::Mixed);
        assert_eq!(
            "de".parse::<Language>().unwrap(),
            Language::Other("de".into())
        );
        assert!("klingon".parse::<Language>().is_err());
    }
}
