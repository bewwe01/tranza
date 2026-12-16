//! Turn raw Whisper segments into readable lyrics.
//!
//! Whisper was trained largely on subtitled video, so on music it tends to
//! emit subtitle boilerplate ("Thanks for watching!"), sound tags (`[Music]`,
//! `♪`) and, on long instrumentals, the same line over and over. This module
//! removes those and groups lines into stanzas using the pauses between them.

use crate::{Segment, Transcript};

/// Gap between two lines that starts a new stanza.
pub const STANZA_GAP_MS: u64 = 2_500;
/// How many identical lines in a row are kept. Choruses repeat, Whisper loops
/// repeat a lot more.
pub const MAX_REPEATS: usize = 4;

/// Phrases Whisper invents on music or silence (lower-case, matched as substrings).
const HALLUCINATIONS: &[&str] = &[
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "subtitled by",
    "captions by",
    "transcribed by",
    "amara.org",
    "bedankt voor het kijken",
    "bedankt om te kijken",
    "ondertiteling",
    "ondertiteld door",
    "tv gelderland",
    "abonneer",
];

/// A tidied line, still carrying its timing (used for `.lrc`).
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    /// True when a stanza break comes before this line.
    pub new_stanza: bool,
}

/// Clean a transcript into lyric lines.
pub fn tidy(transcript: &Transcript) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    let mut repeats = 0usize;
    let mut last_end: Option<u64> = None;

    for seg in &transcript.segments {
        let Some(text) = clean_text(&seg.text) else { continue };

        let is_repeat = lines.last().map(|l| same_line(&l.text, &text)).unwrap_or(false);
        if is_repeat {
            repeats += 1;
            if repeats >= MAX_REPEATS {
                last_end = Some(seg.end_ms);
                continue;
            }
        } else {
            repeats = 0;
        }

        let new_stanza = match last_end {
            Some(end) => seg.start_ms.saturating_sub(end) >= STANZA_GAP_MS,
            None => false,
        };
        lines.push(Line { start_ms: seg.start_ms, end_ms: seg.end_ms, text, new_stanza });
        last_end = Some(seg.end_ms);
    }
    lines
}

/// Clean one segment's text; `None` when nothing worth keeping is left.
pub fn clean_text(raw: &str) -> Option<String> {
    let mut text = strip_tags(raw);
    text = text.replace(['♪', '♫', '♬', '🎵', '🎶'], " ");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let text = text.trim_matches(|c: char| c == '-' || c == '"' || c.is_whitespace()).to_string();

    if text.is_empty() || !text.chars().any(char::is_alphanumeric) {
        return None;
    }
    let lower = text.to_lowercase();
    if HALLUCINATIONS.iter().any(|h| lower.contains(h)) {
        return None;
    }
    Some(capitalise_first(&text))
}

/// Remove `[Music]`, `(applause)`, `*instrumental*` style annotations.
fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut closing: Option<char> = None;
    for c in s.chars() {
        match closing {
            Some(end) if c == end => closing = None,
            Some(_) => {}
            None => match c {
                '[' => closing = Some(']'),
                '(' if looks_like_annotation(s) => closing = Some(')'),
                '*' => closing = Some('*'),
                _ => out.push(c),
            },
        }
    }
    // An unclosed bracket swallowed the rest; keep the original text in that case.
    if closing.is_some() {
        return s.to_string();
    }
    out
}

/// Parentheses are also used for real backing vocals, e.g. "Say it (say it)".
/// Only treat them as annotations when they hold a known sound tag.
fn looks_like_annotation(s: &str) -> bool {
    const TAGS: &[&str] = &[
        "(music", "(muziek", "(applause", "(applaus", "(instrumental", "(laughs", "(lacht", "(singing", "(zingt",
        "(upbeat", "(soft music", "(inaudible", "(onverstaanbaar",
    ];
    let lower = s.to_lowercase();
    TAGS.iter().any(|t| lower.contains(t))
}

fn same_line(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>();
    norm(a) == norm(b)
}

fn capitalise_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Convenience for building segments in tests and callers.
pub fn seg(start_ms: u64, end_ms: u64, text: &str) -> Segment {
    Segment { start_ms, end_ms, text: text.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(segs: Vec<Segment>) -> Transcript {
        Transcript { language: "en".into(), segments: segs }
    }

    #[test]
    fn drops_tags_and_boilerplate() {
        let lines = tidy(&t(vec![
            seg(0, 1000, " [Music]"),
            seg(1000, 2000, " ♪ hello darkness ♪"),
            seg(2000, 3000, " Thanks for watching!"),
            seg(3000, 4000, " (applause) my old friend"),
            seg(4000, 5000, " Ondertiteling door TV Gelderland"),
        ]));
        let texts: Vec<_> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["Hello darkness", "My old friend"]);
    }

    #[test]
    fn keeps_backing_vocals_in_parentheses() {
        assert_eq!(clean_text("say it (say it)").unwrap(), "Say it (say it)");
    }

    #[test]
    fn caps_loops_but_keeps_choruses() {
        let mut segs = Vec::new();
        for i in 0..20 {
            segs.push(seg(i * 1000, i * 1000 + 900, "na na na"));
        }
        segs.push(seg(30_000, 31_000, "Hey Jude"));
        let lines = tidy(&t(segs));
        assert_eq!(lines.len(), MAX_REPEATS + 1);
        assert!(lines.last().unwrap().new_stanza);
    }

    #[test]
    fn stanza_breaks_on_long_pauses() {
        let lines = tidy(&t(vec![seg(0, 1000, "a"), seg(1500, 2000, "b"), seg(6000, 7000, "c")]));
        assert_eq!(lines.iter().map(|l| l.new_stanza).collect::<Vec<_>>(), [false, false, true]);
    }
}
