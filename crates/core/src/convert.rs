//! Lyrics files (`.lrc` or `.txt`) into text for Genius, without the song.
//!
//! Section labels that are already in the file are kept: a person's
//! `[Verse 1: Name]` beats anything worked out from repeats. Without labels
//! the parts come from [`crate::genius`], helped by the times of an `.lrc`.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use crate::cleanup::Line;
use crate::export::{self, Format, SongInfo};
use crate::genius;
use crate::lyrics::strip_word_times;

/// Longer than any song's lyrics.
const MAX_BYTES: u64 = 1_000_000;
/// An `.lrc` says when a line starts, not when it ends: assume this at most.
const LINE_MS: u64 = 4_000;

/// Whether `path` is a lyrics file this can read (and not our own output).
pub fn is_supported(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    (name.ends_with(".lrc") || name.ends_with(".txt")) && !name.ends_with(".genius.txt")
}

/// A song often has both an `.lrc` and a `.txt`. They would give the same
/// file, so keep the `.lrc`: its pauses help to find the parts.
pub fn one_per_song(files: Vec<PathBuf>) -> Vec<PathBuf> {
    let is = |p: &Path, ext: &str| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext));
    let timed: std::collections::HashSet<PathBuf> = files
        .iter()
        .filter(|p| is(p, "lrc"))
        .map(|p| p.with_extension(""))
        .collect();
    files
        .into_iter()
        .filter(|p| !is(p, "txt") || !timed.contains(&p.with_extension("")))
        .collect()
}

/// Where the Genius text of `input` goes: `Song.lrc` gives `Song.genius.txt`.
pub fn output_path(input: &Path, out_dir: Option<&Path>) -> PathBuf {
    export::output_path(input, out_dir, Format::Genius)
}

/// Read a lyrics file and lay it out for Genius.
pub fn file_to_genius(path: &Path) -> Result<String> {
    if !is_supported(path) {
        bail!("not an .lrc or .txt lyrics file");
    }
    let size = std::fs::metadata(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .len();
    if size > MAX_BYTES {
        bail!("that file is too large to be lyrics");
    }
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    to_genius(&decode(&bytes), &stem)
}

/// Text from a file in whatever encoding lyrics files come in: UTF-8, UTF-16
/// with a byte order mark, or Windows' Western European code page.
pub fn decode(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], unit: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = rest.chunks_exact(2).map(|c| unit([c[0], c[1]])).collect();
        String::from_utf16_lossy(&units)
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => return utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => return utf16(rest, u16::from_be_bytes),
        _ => {}
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.trim_start_matches('\u{feff}').to_string(),
        Err(_) => bytes
            .iter()
            .map(|&b| match b {
                0x80 => '€',
                0x85 => '…',
                0x91 | 0x92 => '\'',
                0x93 | 0x94 => '"',
                0x96 | 0x97 => '-',
                _ => b as char,
            })
            .collect(),
    }
}

/// `stem` is the file's name, used for the title when the file has none.
pub fn to_genius(text: &str, stem: &str) -> Result<String> {
    let doc = read(text);
    let lines: Vec<Line> = doc.entries.iter().filter_map(Entry::line).collect();
    if lines.is_empty() {
        bail!("there are no lyrics in this file");
    }
    let mut info = doc.info;
    if info.title.is_none() {
        let (artist, title) = names_from_stem(stem);
        info.title = Some(title);
        info.artist = info.artist.or(artist);
    }
    let labelled = doc
        .entries
        .iter()
        .any(|e| matches!(e, Entry::Label(l) if !l.is_title));
    if labelled {
        return Ok(genius::render_labelled(
            &sections(&doc.entries),
            &info,
            &doc.language,
        ));
    }
    Ok(genius::render(
        &lines,
        &info,
        &doc.language,
        has_own_stanzas(&lines, doc.blank_lines),
    ))
}

// ------------------------------------------------------------------- reading

#[derive(Debug, Clone)]
struct Label {
    /// What goes between the brackets.
    text: String,
    /// `[Songtekst van "..."]`, which heads the page and not a part.
    is_title: bool,
    /// "[Chorus x2]": how often its lines are sung.
    times: usize,
}

#[derive(Debug, Clone)]
enum Entry {
    Label(Label),
    Line(Line),
}

impl Entry {
    fn line(&self) -> Option<Line> {
        match self {
            Entry::Line(l) => Some(l.clone()),
            Entry::Label(_) => None,
        }
    }
}

#[derive(Default)]
struct Document {
    entries: Vec<Entry>,
    info: SongInfo,
    language: String,
    /// The file has blank lines (not the empty timed ones of an `.lrc`).
    blank_lines: bool,
}

fn read(text: &str) -> Document {
    let mut doc = Document::default();
    // (time, entry); an empty timed line is a line without text for now.
    let mut found: Vec<(Option<u64>, Entry)> = Vec::new();
    let mut gap = false;
    for raw in text.lines() {
        let (times, rest) = take_times(raw.trim());
        let rest = strip_word_times(rest);
        if times.is_empty() {
            if rest.is_empty() {
                gap = !found.is_empty();
                continue;
            }
            if read_tag(&rest, &mut doc) {
                continue;
            }
        }
        let entry = match label(&rest) {
            Some(l) => Entry::Label(l),
            None => {
                doc.blank_lines |= gap;
                Entry::Line(Line {
                    start_ms: 0,
                    end_ms: 0,
                    text: rest,
                    new_stanza: std::mem::take(&mut gap),
                })
            }
        };
        if times.is_empty() {
            found.push((None, entry));
        } else {
            found.extend(times.iter().map(|&t| (Some(t), entry.clone())));
        }
    }

    // "[00:10][01:20]Again" puts a line in two places: sort by time, where a
    // label without a time belongs to the line after it.
    let timed = found.iter().any(|(t, _)| t.is_some());
    if timed {
        let mut next = u64::MAX;
        for (t, _) in found.iter_mut().rev() {
            next = *t.get_or_insert(next);
        }
        found.sort_by_key(|(t, _)| *t);
        let starts: Vec<u64> = found.iter().map(|(t, _)| t.unwrap_or(0)).collect();
        for (i, (_, entry)) in found.iter_mut().enumerate() {
            if let Entry::Line(l) = entry {
                l.start_ms = starts[i];
                let next = starts.get(i + 1).copied().unwrap_or(u64::MAX);
                l.end_ms = next.min(l.start_ms.saturating_add(LINE_MS));
            }
        }
    }
    let mut last_end = None;
    for (_, mut entry) in found {
        if let Entry::Line(l) = &mut entry {
            // Only there to show where the singing stops.
            if l.text.is_empty() {
                continue;
            }
            if let Some(end) = last_end.filter(|_| timed) {
                l.new_stanza |= l.start_ms.saturating_sub(end) >= crate::cleanup::STANZA_GAP_MS;
            }
            last_end = Some(l.end_ms);
        }
        doc.entries.push(entry);
    }
    doc
}

/// The `[mm:ss.xx]` stamps at the start of a line, and what follows them.
fn take_times(line: &str) -> (Vec<u64>, &str) {
    let mut times = Vec::new();
    let mut rest = line;
    while let Some((stamp, after)) = rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
        let Some(t) = parse_time(stamp) else { break };
        times.push(t);
        rest = after.trim_start();
    }
    (times, rest)
}

/// "01:02.34", "01:02:34" and "1:02" to milliseconds.
fn parse_time(s: &str) -> Option<u64> {
    let (min, rest) = s.trim().split_once(':')?;
    let (sec, frac) = rest.split_once(['.', ':']).unwrap_or((rest, ""));
    let digits = |s: &str| !s.is_empty() && s.len() <= 4 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(min) || !digits(sec) || !(frac.is_empty() || digits(frac)) {
        return None;
    }
    let frac_ms: u64 = format!("{frac:0<3}")[..3].parse().ok()?;
    Some(min.parse::<u64>().ok()? * 60_000 + sec.parse::<u64>().ok()? * 1_000 + frac_ms)
}

/// `[ti:Title]` and the other `.lrc` header lines.
fn read_tag(line: &str, doc: &mut Document) -> bool {
    let Some((key, value)) = line
        .strip_prefix('[')
        .and_then(|l| l.strip_suffix(']'))
        .and_then(|l| l.split_once(':'))
    else {
        return false;
    };
    let value = value.trim();
    let some = (!value.is_empty()).then(|| value.to_string());
    match key.trim().to_lowercase().as_str() {
        "ti" => doc.info.title = some,
        "ar" => doc.info.artist = some,
        "la" => {
            // Only what the layout knows; "eng" or a typo is better guessed.
            let v = value.to_lowercase();
            if ["en", "nl", "nl+en", "en+nl"].contains(&v.as_str()) {
                doc.language = v;
            }
        }
        "al" | "au" | "lr" | "by" | "re" | "ve" | "tool" | "offset" | "length" | "#" | "id" => {}
        _ => return false,
    }
    true
}

/// Names of song parts and what Genius calls them. Dutch pages use the
/// English names too.
const PARTS: &[(&str, &str)] = &[
    ("intro", "Intro"),
    ("verse", "Verse"),
    ("vers", "Verse"),
    ("couplet", "Verse"),
    ("strofe", "Verse"),
    ("chorus", "Chorus"),
    ("refrein", "Chorus"),
    ("refrain", "Refrain"),
    ("hook", "Hook"),
    ("pre-chorus", "Pre-Chorus"),
    ("prechorus", "Pre-Chorus"),
    ("pre chorus", "Pre-Chorus"),
    ("pre-refrein", "Pre-Chorus"),
    ("post-chorus", "Post-Chorus"),
    ("postchorus", "Post-Chorus"),
    ("post chorus", "Post-Chorus"),
    ("pre-hook", "Pre-Hook"),
    ("bridge", "Bridge"),
    ("brug", "Bridge"),
    ("interlude", "Interlude"),
    ("tussenstuk", "Interlude"),
    ("skit", "Skit"),
    ("break", "Break"),
    ("drop", "Drop"),
    ("build", "Build"),
    ("part", "Part"),
    ("deel", "Part"),
    ("outro", "Outro"),
    ("instrumental", "Instrumental"),
    ("instrumentaal", "Instrumental"),
];

/// A line that names a song part: `[Refrein]`, `[Verse 2: Name]`, `Chorus:`
/// or `(Bridge)`. In square brackets any other name counts as well.
fn label(line: &str) -> Option<Label> {
    let inside = |open: char, close: char| {
        line.strip_prefix(open)
            .and_then(|l| l.strip_suffix(close))
            .filter(|l| !l.contains([open, close]))
            .map(str::trim)
    };
    let square = inside('[', ']');
    let name = square
        .or_else(|| inside('(', ')'))
        .or_else(|| line.strip_suffix(':'))
        .unwrap_or(line)
        .trim()
        .trim_end_matches(':');
    if let Some(l) = known_part(name) {
        // Without square brackets it may be sung: "Drop" is a fine ad-lib, and
        // "Chorus: Name" can't be told from a lyric line.
        let word = l.text.split(' ').next().unwrap_or("");
        let clear = !l.text.contains(':')
            && !["Drop", "Break", "Build", "Part", "Skit", "Hook"].contains(&word);
        return (square.is_some() || clear).then_some(l);
    }
    let name = square?;
    // "[?]" is a word nobody could make out, not a part.
    if !name.chars().any(char::is_alphabetic) {
        return None;
    }
    Some(Label {
        text: name.to_string(),
        is_title: name.to_lowercase().starts_with("songtekst van"),
        times: 1,
    })
}

fn known_part(name: &str) -> Option<Label> {
    let (head, singers) = match name.split_once(':') {
        Some((h, s)) => (h.trim(), Some(s.trim())),
        None => (name, None),
    };
    let lower = head.to_lowercase();
    // The longest name first: "pre-chorus" before nothing shorter matches.
    let (key, part) = PARTS
        .iter()
        .filter(|(k, _)| {
            lower
                .strip_prefix(k)
                .is_some_and(|r| r.is_empty() || r.starts_with([' ', '#']))
        })
        .max_by_key(|(k, _)| k.len())?;
    let mut text = part.to_string();
    let mut times = 1;
    let rest = lower[key.len()..].replace(['(', ')', '#'], " ");
    for word in rest.split_whitespace() {
        let count = word
            .strip_prefix(['x', '×'])
            .or_else(|| word.strip_suffix(['x', '×']))
            .and_then(|n| n.parse::<usize>().ok());
        if let Some(n) = count {
            times = n.clamp(1, 8);
        } else if word.parse::<u32>().is_ok() || ["i", "ii", "iii", "iv", "v"].contains(&word) {
            text.push(' ');
            text.push_str(&word.to_uppercase());
        } else if *part == "Instrumental" && ["break", "intro", "outro"].contains(&word) {
            text.push_str(&format!(" {}{}", word[..1].to_uppercase(), &word[1..]));
        } else {
            // "Bridge over troubled water" is a lyric.
            return None;
        }
    }
    if let Some(s) = singers.filter(|s| !s.is_empty()) {
        text.push_str(": ");
        text.push_str(s);
    }
    Some(Label {
        text,
        is_title: false,
        times,
    })
}

// ------------------------------------------------------------------ the parts

/// The file's own parts. Genius wants repeats typed out, so a label with
/// nothing under it gets the lines it had before.
fn sections(entries: &[Entry]) -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    let mut times = 1;
    let finish = |out: &mut Vec<(String, Vec<String>)>, times: usize| {
        let Some((name, lines)) = out.last().cloned() else {
            return;
        };
        let mut lines = lines;
        if lines.is_empty() {
            let part = |n: &str| n.split(':').next().unwrap_or(n).trim().to_string();
            let earlier = out[..out.len() - 1]
                .iter()
                .rev()
                .find(|(n, l)| part(n) == part(&name) && !l.is_empty());
            if let Some((_, l)) = earlier {
                lines = l.clone();
            }
        }
        out.last_mut().unwrap().1 = vec![lines; times].concat();
    };
    for e in entries {
        match e {
            Entry::Label(l) => {
                finish(&mut out, times);
                times = l.times;
                out.push((l.text.clone(), Vec::new()));
            }
            Entry::Line(l) => {
                if out.is_empty() {
                    out.push(("Intro".into(), Vec::new()));
                }
                out.last_mut().unwrap().1.push(l.text.clone());
            }
        }
    }
    finish(&mut out, times);
    out
}

/// Whether the blank lines look like a person's verses. Tranza's own `.txt`
/// has one at every pause, which leaves many lines on their own.
fn has_own_stanzas(lines: &[Line], blank_lines: bool) -> bool {
    if !blank_lines {
        return false;
    }
    let mut lengths = vec![0usize];
    for l in lines {
        if l.new_stanza && lengths[0] > 0 {
            lengths.push(0);
        }
        *lengths.last_mut().unwrap() += 1;
    }
    lengths.iter().filter(|&&n| n < 2).count() <= 1 && lines.len() >= 3 * lengths.len()
}

/// "02 - VOORBIJ DE ZON" → title; "kruzer - VOORBIJ DE ZON" → artist, title.
fn names_from_stem(stem: &str) -> (Option<String>, String) {
    let after_number = stem.trim_start_matches(|c: char| c.is_ascii_digit() || c == '-');
    let name = match after_number.trim_start().strip_prefix(['-', '.', '_']) {
        Some(rest) if after_number.len() < stem.len() => rest.trim(),
        _ if after_number.starts_with(' ') && stem.starts_with('0') => after_number.trim(),
        _ => stem.trim(),
    };
    let name = if name.is_empty() { stem } else { name };
    match name.split_once(" - ") {
        Some((artist, title)) if !title.trim().is_empty() => {
            (Some(artist.trim().into()), title.trim().into())
        }
        _ => (None, name.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(text: &str) -> String {
        to_genius(text, "02 - Song").unwrap()
    }
    fn headers(out: &str) -> Vec<&str> {
        out.lines().filter(|l| l.starts_with('[')).collect()
    }

    const VERSE: &str = "Morning light on the kitchen floor\nCoffee cold by the open door\nLetters piled where you used to stand\nKeys still warm in the palm of my hand\n";
    const CHORUS: &str = "Carry me over the water tonight\nCarry me under the silver light\nNobody else is going to hear\n";

    #[test]
    fn timed_lyrics() {
        // A chorus stored once with two times, a pause line, word times.
        let out = conv(
            "[ti:Weg (feat. Hiltje)]\n[ar:kruzer]\n[la:nl]\n[re:Tranza]\n[offset:+100]\n\
             [00:10.00][00:40.00]Neem me mee naar de overkant.\n\
             [00:13.00][00:43.00]Neem me mee naar het witte strand,\n\
             [00:16.00]\n\
             [00:20.00]Ochtend licht op de keuken vloer\n\
             [00:23.00]Koffie koud bij de open deur\n\
             [00:26.00]<00:26.00>Brieven <00:26.50>liggen waar jij toen stond\n\
             [00:29.00]Sleutels warm in mijn open hand\n",
        );
        assert_eq!(
            out,
            "[Songtekst van \"Weg\" ft. Hiltje]\n\n\
             [Chorus]\nNeem me mee naar de overkant\nNeem me mee naar het witte strand\n\n\
             [Verse]\nOchtend licht op de keuken vloer\nKoffie koud bij de open deur\n\
             Brieven liggen waar jij toen stond\nSleutels warm in mijn open hand\n\n\
             [Chorus]\nNeem me mee naar de overkant\nNeem me mee naar het witte strand\n"
        );
    }

    #[test]
    fn plain_text() {
        let short_verse = "Seven streets and a broken sign\nEvery window looks like mine\n";
        let out = conv(&format!(
            "{VERSE}\n{CHORUS}\n{short_verse}\n{CHORUS}\nNobody else\nNobody\nNot tonight\n"
        ));
        assert_eq!(
            headers(&out),
            ["[Verse 1]", "[Chorus]", "[Verse 2]", "[Chorus]", "[Outro]"],
            "{out}"
        );
        // A person's own verses stay apart without a chorus to go by.
        let short =
            "One little line of a song\nTwo little lines of a song\nThree little birds in a tree\n";
        let own = format!("{VERSE}\n{short}");
        assert_eq!(headers(&conv(&own)), ["[Verse 1]", "[Verse 2]"]);
        // A blank line at every pause is not a verse each.
        let pauses = "One little line\n\nTwo little birds\n\nThree tall trees\nFour old men\n";
        assert_eq!(headers(&conv(pauses)), ["[Verse]"]);
        assert!(to_genius("[ti:x]\n[00:01.00]\n\n", "x").is_err());
    }

    #[test]
    fn labels_in_the_file_are_kept() {
        let out = conv(&format!(
            "Yeah yeah\n\n[Couplet 1: kruzer]\n{VERSE}\nRefrein:\n{CHORUS}\n(Verse 2)\nI heard [?] tonight,\n[?] and then\n\n[Refrein]\n\n[Gitaarsolo]\n(Drop)\n\n[Chorus x2]\nBridge over the river\n"
        ));
        assert_eq!(
            headers(&out),
            [
                "[Intro]",
                "[Verse 1: kruzer]",
                "[Chorus]",
                "[Verse 2]",
                "[?] and then",
                "[Chorus]",
                "[Gitaarsolo]",
                "[Chorus]"
            ],
            "{out}"
        );
        assert_eq!(out.matches("Nobody else").count(), 2);
        assert!(out.ends_with("[Chorus]\nBridge over the river\nBridge over the river\n"));
        assert!(out.contains("I heard [?] tonight\n"));
        // A finished page goes through unchanged.
        assert_eq!(conv(&out), out);
        let dutch = "[Songtekst van \"Weg\" ft. Hiltje]\n\n[Verse]\nIk weet het niet\nMaar het is niet voorbij\n";
        assert_eq!(conv(dutch), dutch);
    }

    #[test]
    fn encodings() {
        let text = "Één café";
        let mut le = vec![0xFF, 0xFE];
        le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        assert_eq!(decode(&le), text);
        assert_eq!(decode(format!("\u{feff}{text}").as_bytes()), text);
        assert_eq!(decode(b"\xC9\xE9n caf\xE9, it\x92s"), "Één café, it's");
    }

    #[test]
    fn names_and_files() {
        let t = |s| names_from_stem(s);
        assert_eq!(t("02 - VOORBIJ DE ZON"), (None, "VOORBIJ DE ZON".into()));
        assert_eq!(t("01-02 - Weg"), (None, "Weg".into()));
        assert_eq!(t("7. Violent Crimes"), (None, "Violent Crimes".into()));
        assert_eq!(t("03 Weg"), (None, "Weg".into()));
        assert_eq!(t("kruzer - Weg"), (Some("kruzer".into()), "Weg".into()));
        assert_eq!(t("99 Problems"), (None, "99 Problems".into()));
        assert_eq!(t("1999"), (None, "1999".into()));

        assert!(is_supported(Path::new("a/7. Song.LRC")));
        assert!(!is_supported(Path::new("a/Song.genius.txt")));
        assert!(!is_supported(Path::new("a/Song.flac")));
        assert_eq!(
            output_path(Path::new("a/7. Song.lrc"), None),
            Path::new("a/7. Song.genius.txt")
        );
        let files = ["a/1.lrc", "a/1.txt", "a/2.txt", "b/1.txt"].map(PathBuf::from);
        assert_eq!(
            one_per_song(files.to_vec()),
            ["a/1.lrc", "a/2.txt", "b/1.txt"].map(PathBuf::from)
        );
    }
}
