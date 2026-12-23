//! Lyrics the user already has: from the song's tags, a file next to it, or
//! pasted text. Used to make a timed `.lrc` without transcribing.

use std::path::{Path, PathBuf};

use crate::cleanup::Line;

/// Where known lyrics came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// The song's own tags (ID3 USLT, Vorbis LYRICS, MP4 ©lyr, ...).
    Embedded,
    /// A text or .lrc file.
    File(PathBuf),
    /// Typed or pasted by the user.
    Pasted,
}

impl Source {
    pub fn describe(&self) -> String {
        match self {
            Source::Embedded => "lyrics in the song's tags".into(),
            Source::File(p) => p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.display().to_string()),
            Source::Pasted => "pasted lyrics".into(),
        }
    }
}

/// Lyric lines from plain text or an `.lrc` file. Timestamps, `.lrc` header
/// tags and section labels like `[Chorus]` are dropped; a blank line marks a
/// new stanza. The lines carry no timing yet (all zero).
pub fn parse(text: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut gap = false;
    for raw in text.trim_start_matches('\u{feff}').lines() {
        let text = strip_tags(raw);
        if text.is_empty() {
            gap = !lines.is_empty();
            continue;
        }
        lines.push(Line {
            start_ms: 0,
            end_ms: 0,
            text,
            new_stanza: gap,
        });
        gap = false;
    }
    lines
}

/// One line without its leading `[...]` tags. A line that is only a tag or a
/// label (`[Chorus]`, `[ar:Artist]`, `[Verse 2: Name]`) gives "".
fn strip_tags(raw: &str) -> String {
    let mut s = raw.trim();
    while let Some(rest) = s.strip_prefix('[') {
        match rest.find(']') {
            Some(end) => s = rest[end + 1..].trim_start(),
            None => break,
        }
    }
    strip_word_times(s)
}

/// Word-level `.lrc` (`<00:12.34>word`): drop the inline stamps.
pub(crate) fn strip_word_times(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' {
            let rest: String = chars.clone().take_while(|&c| c != '>').collect();
            if !rest.is_empty()
                && rest
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == ':' || c == '.')
            {
                for _ in 0..=rest.chars().count() {
                    chars.next();
                }
                continue;
            }
        }
        out.push(c);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Lyrics for `audio`: the song's tags first, else a `.txt` or `.lrc` with the
/// same name next to it (or in `extra_dir`, where Tranza may have saved one).
pub fn find(
    audio: &Path,
    embedded: Option<&str>,
    extra_dir: Option<&Path>,
) -> Option<(Vec<Line>, Source)> {
    if let Some(text) = embedded {
        let lines = parse(text);
        if !lines.is_empty() {
            return Some((lines, Source::Embedded));
        }
    }
    let stem = audio.file_stem()?;
    let mut dirs: Vec<&Path> = Vec::new();
    if let Some(d) = audio.parent() {
        dirs.push(d);
    }
    if let Some(d) = extra_dir {
        dirs.push(d);
    }
    for dir in dirs {
        for ext in ["txt", "lrc"] {
            let path = dir.join(crate::export::named(stem, ext));
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let lines = parse(&text);
            if !lines.is_empty() {
                return Some((lines, Source::File(path)));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_with_stanzas() {
        let lines = parse("First line\nSecond line\n\n\nThird line\n");
        let texts: Vec<_> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["First line", "Second line", "Third line"]);
        assert!(!lines[0].new_stanza && !lines[1].new_stanza && lines[2].new_stanza);
    }

    #[test]
    fn lrc_tags_and_labels_are_dropped() {
        let text = "\u{feff}[ar:Someone]\n[ti:Song]\n[00:01.20]Hello there\n[Chorus]\n[00:05.00][00:30.00] Again  and again\n[01:00.00]<01:00.10>Word <01:00.50>by word\n";
        let texts: Vec<_> = parse(text).into_iter().map(|l| l.text).collect();
        assert_eq!(texts, ["Hello there", "Again and again", "Word by word"]);
    }

    #[test]
    fn finds_a_text_file_next_to_the_song() {
        let dir = std::env::temp_dir().join(format!("tranza-lyrics-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let song = dir.join("Song.flac");
        std::fs::write(dir.join("Song.txt"), "La la\n").unwrap();
        let (lines, source) = find(&song, None, None).unwrap();
        assert_eq!(lines[0].text, "La la");
        assert_eq!(source, Source::File(dir.join("Song.txt")));
        // Tags win over the file.
        let (lines, source) = find(&song, Some("From tags"), None).unwrap();
        assert_eq!(
            (lines[0].text.as_str(), source),
            ("From tags", Source::Embedded)
        );
        // A dot in the name is part of the name.
        std::fs::write(dir.join("7. Dots.txt"), "Dotted\n").unwrap();
        let (lines, _) = find(&dir.join("7. Dots.flac"), None, None).unwrap();
        assert_eq!(lines[0].text, "Dotted");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
