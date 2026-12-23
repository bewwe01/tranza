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
    // Caption-style labels the Dutch pass writes over English singing.
    "zang en muziek",
    // Echoes of the optional lyrics prompt.
    "song lyrics",
    "songtekst van een",
];

/// Whole lines Whisper produces on silence or fade-outs. Matched exactly
/// (ignoring case and punctuation), so a lyric that merely contains them stays.
const HALLUCINATED_LINES: &[&str] = &[
    "thank you",
    "thanks",
    "thank you very much",
    "bye",
    "you",
    "dank je",
    "dank u",
    "bedankt",
    "music",
    "muziek",
    "zang",
    "applause",
    "applaus",
];

/// A line shorter than this (in words) is joined to its neighbour instead of
/// standing alone, so "Oh, I need a win" stays one line.
const MIN_LINE_WORDS: usize = 3;

/// Split one Whisper segment (often 5–10 s, several sung lines) into lyric
/// lines, at punctuation and where a capitalised word follows a lower-case
/// one without punctuation ("…so alone Why am I…"). Timing is shared out by
/// length, which is close enough for `.lrc`.
pub fn split_timed(text: &str, start_ms: u64, end_ms: u64) -> Vec<(String, u64, u64)> {
    let pieces = split_lines(text);
    let total: usize = pieces
        .iter()
        .map(|p| p.chars().count())
        .sum::<usize>()
        .max(1);
    let span = end_ms.saturating_sub(start_ms);
    let mut out = Vec::with_capacity(pieces.len());
    let mut done = 0usize;
    for piece in pieces {
        let len = piece.chars().count();
        let s = start_ms + span * done as u64 / total as u64;
        done += len;
        let e = start_ms + span * done as u64 / total as u64;
        out.push((piece, s, e));
    }
    out
}

/// [`split_timed`], but each line starts when its first word is sung, from
/// the segment's word timings. Lines whose first word can't be found in them
/// (cleanup changed it) keep the proportional estimate.
pub fn split_timed_words(text: &str, seg: &crate::Segment) -> Vec<(String, u64, u64)> {
    let mut lines = split_timed(text, seg.start_ms, seg.end_ms);
    if seg.words.is_empty() {
        return lines;
    }
    let words: Vec<String> = seg.words.iter().map(|w| word_key(&w.text)).collect();
    let mut next = 0usize;
    for (piece, start, _) in lines.iter_mut() {
        let piece_words: Vec<String> = piece.split_whitespace().map(word_key).collect();
        let Some(first) = piece_words.first() else {
            continue;
        };
        // Look a few words ahead: cleanup may have dropped some ("[Music]", "♪").
        if let Some(k) = (next..(next + 6).min(words.len())).find(|&k| &words[k] == first) {
            *start = seg.words[k].start_ms;
            next = k + piece_words.len();
        }
    }
    // Ends: the next line's start, the segment end for the last.
    for i in 0..lines.len() {
        let end = lines.get(i + 1).map(|l| l.1).unwrap_or(seg.end_ms);
        lines[i].2 = end.max(lines[i].1);
    }
    lines
}

/// A word reduced to letters and digits, for matching cleaned text to tokens.
fn word_key(w: &str) -> String {
    w.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// The text part of [`split_timed`].
pub fn split_lines(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut pieces: Vec<Vec<&str>> = vec![Vec::new()];
    for (i, word) in words.iter().enumerate() {
        pieces.last_mut().unwrap().push(word);
        let Some(next) = words.get(i + 1) else { break };
        let punct = word.ends_with([',', ';', '.', '!', '?']);
        let new_capital = word.chars().last().is_some_and(char::is_lowercase)
            && next.chars().next().is_some_and(char::is_uppercase)
            && !is_pronoun_i(next);
        if punct || new_capital {
            pieces.push(Vec::new());
        }
    }

    // Join pieces that are too short to be a line on their own.
    let mut merged: Vec<Vec<&str>> = Vec::new();
    let mut carry: Vec<&str> = Vec::new();
    for piece in pieces.into_iter().filter(|p| !p.is_empty()) {
        carry.extend(piece);
        if carry.len() >= MIN_LINE_WORDS {
            merged.push(std::mem::take(&mut carry));
        }
    }
    if !carry.is_empty() {
        match merged.last_mut() {
            Some(last) => last.extend(carry),
            None => merged.push(carry),
        }
    }

    merged
        .into_iter()
        .map(|p| capitalise_first(p.join(" ").trim_end_matches([',', ';'])))
        .collect()
}

fn is_pronoun_i(word: &str) -> bool {
    let w = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’');
    matches!(
        w,
        "I" | "I'm" | "I'll" | "I'd" | "I've" | "I’m" | "I’ll" | "I’d" | "I’ve"
    )
}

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
        let Some(text) = clean_text(&seg.text) else {
            continue;
        };

        for (i, (piece, start_ms, end_ms)) in split_timed_words(&text, seg).into_iter().enumerate()
        {
            let is_repeat = lines
                .last()
                .map(|l| same_line(&l.text, &piece))
                .unwrap_or(false);
            if is_repeat {
                repeats += 1;
                if repeats >= MAX_REPEATS {
                    last_end = Some(end_ms);
                    continue;
                }
            } else {
                repeats = 0;
            }

            let new_stanza = match last_end {
                Some(end) if i == 0 => start_ms.saturating_sub(end) >= STANZA_GAP_MS,
                _ => false,
            };
            lines.push(Line {
                start_ms,
                end_ms,
                text: piece,
                new_stanza,
            });
            last_end = Some(end_ms);
        }
    }
    drop_looped_blocks(&mut lines);
    lines
}

/// Whisper sometimes loops over two or three lines ("I want to go away /
/// Far from here / I want to go away / ..." for a minute). Keep a block of
/// up to three lines at most `MAX_REPEATS` times in a row.
fn drop_looped_blocks(lines: &mut Vec<Line>) {
    for k in 2..=3 {
        let mut i = 0;
        while i + 2 * k <= lines.len() {
            // How many times does lines[i..i+k] repeat back to back from i?
            let same_block = |a: usize, b: usize, lines: &[Line]| {
                (0..k).all(|j| same_line(&lines[a + j].text, &lines[b + j].text))
            };
            let distinct = (1..k).any(|j| !same_line(&lines[i].text, &lines[i + j].text));
            let mut reps = 1;
            while distinct
                && i + (reps + 1) * k <= lines.len()
                && same_block(i, i + reps * k, lines)
            {
                reps += 1;
            }
            if reps > MAX_REPEATS {
                let from = i + MAX_REPEATS * k;
                let to = i + reps * k;
                lines.drain(from..to);
            }
            i += 1;
        }
    }
}

/// Clean one segment's text; `None` when nothing worth keeping is left.
pub fn clean_text(raw: &str) -> Option<String> {
    let mut text = strip_tags(raw);
    text = text.replace(['♪', '♫', '♬', '🎵', '🎶'], " ");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let text = text
        .trim_matches(|c: char| c == '-' || c == '"' || c.is_whitespace())
        .to_string();

    // Lines without a single letter ("1.", "...") are never lyrics.
    if text.is_empty() || !text.chars().any(char::is_alphabetic) {
        return None;
    }
    let lower = text.to_lowercase();
    if HALLUCINATIONS.iter().any(|h| lower.contains(h)) {
        return None;
    }
    let bare: String = lower
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect();
    if HALLUCINATED_LINES.contains(&bare.trim()) {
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
        "(music",
        "(muziek",
        "(applause",
        "(applaus",
        "(instrumental",
        "(laughs",
        "(lacht",
        "(singing",
        "(zingt",
        "(upbeat",
        "(soft music",
        "(inaudible",
        "(onverstaanbaar",
    ];
    let lower = s.to_lowercase();
    TAGS.iter().any(|t| lower.contains(t))
}

fn same_line(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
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
    Segment {
        start_ms,
        end_ms,
        text: text.to_string(),
        words: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(segs: Vec<Segment>) -> Transcript {
        Transcript {
            language: "en".into(),
            segments: segs,
        }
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
    fn alternating_loops_are_cut() {
        let mut segs = vec![seg(0, 1000, "Ik moet nu weg")];
        for i in 0..20u64 {
            let t = 1000 + i * 1000;
            let text = if i % 2 == 0 {
                "I want to go away"
            } else {
                "Far from here"
            };
            segs.push(seg(t, t + 1000, text));
        }
        segs.push(seg(30_000, 31_000, "Einde"));
        let t = Transcript {
            language: "nl".into(),
            segments: segs,
        };
        let texts: Vec<String> = tidy(&t).into_iter().map(|l| l.text).collect();
        assert_eq!(texts.len(), 1 + 2 * MAX_REPEATS + 1);
        assert_eq!(texts.last().unwrap(), "Einde");
    }

    #[test]
    fn splits_long_segments_into_lines() {
        assert_eq!(
            split_lines(
                "Staring at the sky, looking at the sun Why am I starting to feel so alone"
            ),
            [
                "Staring at the sky",
                "Looking at the sun",
                "Why am I starting to feel so alone"
            ]
        );
        // Short bits stay attached; "I" never starts a split.
        assert_eq!(
            split_lines("Oh, I need a win, oh, I need a win"),
            ["Oh, I need a win", "Oh, I need a win"]
        );
        assert_eq!(split_lines("Mijn moeite weg"), ["Mijn moeite weg"]);
    }

    #[test]
    fn split_timing_covers_segment() {
        let parts = split_timed("one two three, four five six", 1000, 3000);
        let mut timed = seg(1000, 3000, "one two three, four five six");
        timed.words = ["One", "two", "three,", "four", "five", "six"]
            .iter()
            .zip([1000, 1200, 1400, 2300, 2500, 2700])
            .map(|(w, t)| crate::Word {
                start_ms: t,
                end_ms: t + 200,
                text: w.to_string(),
            })
            .collect();
        let by_word = split_timed_words("one two three, four five six", &timed);
        assert_eq!(by_word[1].1, 2300, "second line starts at its first word");
        assert_eq!(by_word[0].2, 2300);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].1, 1000);
        assert_eq!(parts[1].2, 3000);
        assert!(parts[0].2 == parts[1].1);
    }

    #[test]
    fn drops_numbers_and_prompt_echo() {
        assert_eq!(clean_text("1."), None);
        assert_eq!(clean_text("Song lyrics."), None);
        assert_eq!(clean_text("Thank you."), None);
        assert_eq!(
            clean_text("Thank you for the love").unwrap(),
            "Thank you for the love"
        );
    }

    #[test]
    fn stanza_breaks_on_long_pauses() {
        let lines = tidy(&t(vec![
            seg(0, 1000, "a"),
            seg(1500, 2000, "b"),
            seg(6000, 7000, "c"),
        ]));
        assert_eq!(
            lines.iter().map(|l| l.new_stanza).collect::<Vec<_>>(),
            [false, false, true]
        );
    }
}
