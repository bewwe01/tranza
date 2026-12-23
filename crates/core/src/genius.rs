//! Lyrics laid out the way Genius asks for, ready to paste into its editor.
//!
//! What Genius wants (its transcription guide, as collected with sources at
//! lyriclint.com/guidelines): every song part under a bracketed header with
//! verses numbered, one blank line between parts and none inside them,
//! repeated parts typed out in full, a part sung twice in a row under one
//! header, ad-libs as `(Yeah)`, small numbers in words, straight quotes, one
//! `!` at a time, and standard spellings such as "'cause" and "tryna". Dutch
//! pages use the English part names and open with `[Songtekst van "Title"]`.
//!
//! The words come from the transcript as they are; which part is which is
//! worked out from what repeats, so it is a draft to check, not a verdict.

use std::ops::Range;

use crate::cleanup::Line;
use crate::export::SongInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Intro,
    Verse,
    Chorus,
    Bridge,
    Outro,
}

/// A silence this long inside a verse region starts a new verse.
const PART_GAP_MS: u64 = 8_000;
/// Verses shorter than this are joined to the one before.
const MIN_VERSE_LINES: usize = 4;
/// A repeated block needs this many words to count as a chorus.
const MIN_CHORUS_WORDS: usize = 6;
const MAX_CHORUS_LINES: usize = 14;
/// How much of two blocks must match; Whisper rarely hears a chorus the same
/// way twice.
const MIN_MATCH: f32 = 0.65;
/// Beyond this it isn't a song, and comparing all blocks gets slow.
const MAX_LINES: usize = 400;

/// `language` is the transcript's ("en", "nl", "nl+en"); empty means guess.
/// `own_stanzas`: the blank lines were put there by a person, so keep them as
/// part breaks. Otherwise they are just pauses.
pub fn render(lines: &[Line], info: &SongInfo, language: &str, own_stanzas: bool) -> String {
    let guessed;
    let language = if language.is_empty() {
        guessed = guess_language(lines);
        guessed
    } else {
        language
    };
    let mut parts: Vec<String> = Vec::new();
    if language.starts_with("nl") {
        parts.extend(dutch_title(info));
    }
    if lines.is_empty() {
        parts.push("[Instrumental]".into());
        return parts.join("\n\n") + "\n";
    }
    let found = split_parts(lines, own_stanzas);
    let verses = found.iter().filter(|(p, _)| *p == Part::Verse).count();
    let mut verse = 0;
    for (part, range) in found {
        let mut text = match part {
            Part::Intro => "[Intro]".to_string(),
            Part::Chorus => "[Chorus]".to_string(),
            Part::Bridge => "[Bridge]".to_string(),
            Part::Outro => "[Outro]".to_string(),
            Part::Verse if verses == 1 => "[Verse]".to_string(),
            Part::Verse => {
                verse += 1;
                format!("[Verse {verse}]")
            }
        };
        for line in &lines[range] {
            text.push('\n');
            text.push_str(&format_line(&line.text, language));
        }
        parts.push(text);
    }
    parts.join("\n\n") + "\n"
}

/// Like [`render`], for lyrics that come with their own part names. Headers
/// are used as they are; the lines get the same treatment.
pub fn render_labelled(parts: &[(String, Vec<String>)], info: &SongInfo, language: &str) -> String {
    let lines: Vec<Line> = parts
        .iter()
        .flat_map(|(_, lines)| lines)
        .map(|text| Line {
            start_ms: 0,
            end_ms: 0,
            text: text.clone(),
            new_stanza: false,
        })
        .collect();
    let language = if language.is_empty() {
        guess_language(&lines)
    } else {
        language
    };
    let mut out: Vec<String> = Vec::new();
    let has_title = parts
        .first()
        .is_some_and(|(name, _)| name.to_lowercase().starts_with("songtekst van"));
    if language.starts_with("nl") && !has_title {
        out.extend(dutch_title(info));
    }
    for (name, lines) in parts {
        let mut text = format!("[{}]", straight_quotes(name));
        for line in lines {
            text.push('\n');
            text.push_str(&format_line(line, language));
        }
        out.push(text);
    }
    out.join("\n\n") + "\n"
}

/// `[Songtekst van "Title" ft. A & B]`, the first line of Dutch pages.
fn dutch_title(info: &SongInfo) -> Option<String> {
    let title = straight_quotes(info.title.as_deref()?.trim());
    let (title, mut guests) = split_featured(&title);
    if title.is_empty() {
        return None;
    }
    // Several artists in the tag: the first is the page's artist.
    if let Some(artist) = &info.artist {
        let artist = straight_quotes(artist);
        let (main, featured) = split_featured(&artist);
        let mut names = main.split(['•', ';']).map(str::trim);
        names.next();
        guests.extend(names.filter(|n| !n.is_empty()).map(str::to_string));
        guests.extend(featured);
    }
    let mut unique: Vec<String> = Vec::new();
    for g in guests {
        if !unique.iter().any(|u| u.eq_ignore_ascii_case(&g)) {
            unique.push(g);
        }
    }
    let ft = match unique.split_last() {
        None => String::new(),
        Some((last, [])) => format!(" ft. {last}"),
        Some((last, rest)) => format!(" ft. {} & {last}", rest.join(", ")),
    };
    Some(format!("[Songtekst van \"{title}\"{ft}]"))
}

/// "Song (feat. A & B)" → ("Song", [A, B]).
fn split_featured(s: &str) -> (String, Vec<String>) {
    // ASCII lower-casing keeps byte positions the same.
    let lower = s.to_ascii_lowercase();
    for tag in [
        "(feat. ", "(feat ", "(ft. ", "(ft ", "[feat. ", "[ft. ", " feat. ", " ft. ",
    ] {
        let Some(at) = lower.find(tag) else { continue };
        let rest = &s[at + tag.len()..];
        let bracketed = tag.starts_with(['(', '[']);
        let end = if bracketed {
            rest.find([')', ']']).unwrap_or(rest.len())
        } else {
            rest.len()
        };
        let names = rest[..end]
            .split([',', '&', '•', ';'])
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .collect();
        let after = rest[end..].trim_start_matches([')', ']']);
        return (format!("{}{after}", s[..at].trim_end()), names);
    }
    (s.to_string(), Vec::new())
}

/// Dutch or English, from common words. Only for lyrics that come without a
/// language (the user's own text).
fn guess_language(lines: &[Line]) -> &'static str {
    const NL: &[&str] = &[
        "ik", "je", "het", "een", "niet", "van", "dat", "en", "maar", "voor", "mijn", "zijn",
        "wat", "ben", "naar", "jij", "ze", "nog", "met", "op",
    ];
    const EN: &[&str] = &[
        "i", "you", "the", "a", "and", "to", "my", "it", "that", "of", "don't", "i'm", "your",
        "this", "for", "on", "but", "be", "with", "what",
    ];
    let (mut nl, mut en) = (0, 0);
    for w in lines.iter().flat_map(|l| l.text.split_whitespace()) {
        let w = w
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        nl += NL.contains(&w.as_str()) as usize;
        en += EN.contains(&w.as_str()) as usize;
    }
    match (nl, en) {
        (0, 0) => "",
        _ if nl >= en * 3 => "nl",
        // Dutch songs borrow plenty of English, hardly ever the other way.
        _ if nl >= 3 && nl * 4 >= en => "nl+en",
        _ => "en",
    }
}

// ----------------------------------------------------------------- song parts

fn split_parts(lines: &[Line], own_stanzas: bool) -> Vec<(Part, Range<usize>)> {
    // A person's stanzas are whole parts; if none of them comes back, the
    // chorus may still be inside one.
    let mut choruses = Vec::new();
    if own_stanzas {
        choruses = find_choruses(lines, true);
    }
    if choruses.is_empty() {
        choruses = find_choruses(lines, false);
    }
    let mut parts: Vec<(Part, Range<usize>)> = Vec::new();
    if choruses.is_empty() {
        let breaks = |i: usize| lines[i].new_stanza;
        for r in split_region(0..lines.len(), breaks, own_stanzas) {
            parts.push((Part::Verse, r));
        }
        return parts;
    }

    let long_pause = |i: usize| {
        if own_stanzas {
            lines[i].new_stanza
        } else {
            lines[i].start_ms.saturating_sub(lines[i - 1].end_ms) >= PART_GAP_MS
        }
    };
    let mut at = 0;
    let mut verses = 0;
    let mut chorus_groups = 0;
    let ends = choruses.iter().cloned().map(Some).chain([None]);
    for chorus in ends {
        let end = chorus.as_ref().map_or(lines.len(), |c| c.start);
        let first = parts.is_empty();
        if at < end {
            let len = end - at;
            if first && len < MIN_VERSE_LINES {
                parts.push((Part::Intro, at..end));
            } else if chorus.is_none() && len <= MIN_VERSE_LINES {
                parts.push((Part::Outro, at..end));
            } else if !own_stanzas && (len == 1 || (chorus.is_some() && len < MIN_VERSE_LINES)) {
                // Too short to be a verse: a part of the chorus that was
                // heard differently, or a hook that alternates with it.
                parts.last_mut().unwrap().1.end = end;
            } else if chorus.is_some() && chorus_groups >= 2 && verses >= 2 && len <= 8 {
                parts.push((Part::Bridge, at..end));
            } else {
                for r in split_region(at..end, long_pause, own_stanzas) {
                    verses += 1;
                    parts.push((Part::Verse, r));
                }
            }
        }
        if let Some(c) = chorus {
            at = c.end;
            match parts.last_mut() {
                // Sung again right away: same header.
                Some((Part::Chorus, r)) => r.end = c.end,
                _ => {
                    chorus_groups += 1;
                    parts.push((Part::Chorus, c));
                }
            }
        }
    }
    parts
}

/// Cut a stretch of lines at breaks, keeping every piece long enough to be a
/// verse (a person's own breaks are kept whatever their length).
fn split_region(
    region: Range<usize>,
    is_break: impl Fn(usize) -> bool,
    own: bool,
) -> Vec<Range<usize>> {
    let min = if own { 1 } else { MIN_VERSE_LINES };
    let mut out = Vec::new();
    let mut start = region.start;
    for i in region.start + 1..region.end {
        if is_break(i) && i - start >= min && region.end - i >= min {
            out.push(start..i);
            start = i;
        }
    }
    out.push(start..region.end);
    out
}

/// The block of lines that repeats most, everywhere it occurs. Empty if
/// nothing comes back after something else was sung. `whole_stanzas`: only
/// look at blocks that are exactly one stanza.
fn find_choruses(lines: &[Line], whole_stanzas: bool) -> Vec<Range<usize>> {
    let n = lines.len();
    if !(5..=MAX_LINES).contains(&n) {
        return Vec::new();
    }
    // Words as numbers, all lines in a row, so blocks are plain slices.
    let mut ids = std::collections::HashMap::new();
    let mut words: Vec<u32> = Vec::new();
    let mut line_at = vec![0usize];
    for l in lines {
        for w in l.text.split_whitespace() {
            let key: String = w
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect();
            if !key.is_empty() {
                let next = ids.len() as u32;
                words.push(*ids.entry(key).or_insert(next));
            }
        }
        line_at.push(words.len());
    }
    let allowed = |r: &Range<usize>| {
        !whole_stanzas
            || ((r.start == 0 || lines[r.start].new_stanza)
                && (r.end == n || lines[r.end].new_stanza)
                && !lines[r.start + 1..r.end].iter().any(|l| l.new_stanza))
    };
    let block = |r: &Range<usize>| &words[line_at[r.start]..line_at[r.end]];

    // How well the block starting at line `j` matches `a`: matched words
    // minus half the unmatched ones.
    let best_at = |a: &[u32], a_sorted: &[u32], a_lines: usize, j: usize| {
        let mut best: Option<(f32, Range<usize>)> = None;
        for m in a_lines.saturating_sub(2).max(1)..=a_lines + 2 {
            if j + m > n {
                break;
            }
            let r = j..j + m;
            if !allowed(&r) {
                continue;
            }
            let b = block(&r);
            let longest = a.len().max(b.len()) as f32;
            if (a.len().min(b.len()) as f32) < longest * MIN_MATCH
                || (shared(a_sorted, b) as f32) < longest * MIN_MATCH
            {
                continue;
            }
            let same = common(a, b) as f32;
            if same < longest * MIN_MATCH {
                continue;
            }
            let value = same - 0.5 * (a.len() + b.len()) as f32 + same;
            if best.as_ref().is_none_or(|(v, _)| value > *v) {
                best = Some((value, r));
            }
        }
        best
    };

    let mut best: (f32, Vec<Range<usize>>) = (0.0, Vec::new());
    for len in 2..=MAX_CHORUS_LINES.min(n / 2) {
        for i in 0..=n - len {
            let a = block(&(i..i + len));
            if a.len() < MIN_CHORUS_WORDS || !allowed(&(i..i + len)) {
                continue;
            }
            let mut a_sorted = a.to_vec();
            a_sorted.sort_unstable();
            let mut found: Vec<Range<usize>> = Vec::new();
            let mut total = 0.0;
            let mut j = 0;
            while j < n {
                let Some((value, r)) = best_at(a, &a_sorted, len, j) else {
                    j += 1;
                    continue;
                };
                // One or two lines further may fit better.
                let later = (1..=2)
                    .any(|d| best_at(a, &a_sorted, len, j + d).is_some_and(|(v, _)| v > value));
                if later {
                    j += 1;
                    continue;
                }
                total += value;
                j = r.end;
                found.push(r);
            }
            // It has to come back after something else.
            let returns = found.windows(2).any(|w| w[1].start > w[0].end + 1);
            let score = total - a.len() as f32;
            if returns && score > best.0 {
                best = (score, found);
            }
        }
    }
    best.1
}

/// Words the two blocks share, in any order: a quick upper bound for `common`.
fn shared(a_sorted: &[u32], b: &[u32]) -> usize {
    let mut b = b.to_vec();
    b.sort_unstable();
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a_sorted.len() && j < b.len() {
        match a_sorted[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

/// Length of the longest common subsequence.
fn common(a: &[u32], b: &[u32]) -> usize {
    let mut row = vec![0usize; b.len() + 1];
    for x in a {
        let mut diag = 0;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = if x == y { diag + 1 } else { up.max(row[j]) };
            diag = up;
        }
    }
    row[b.len()]
}

// ------------------------------------------------------------------ the lines

/// Genius's standard spellings, where no reading of the word is lost.
const SPELLINGS: &[(&str, &str)] = &[
    ("i'mma", "I'ma"),
    ("imma", "I'ma"),
    ("trynna", "tryna"),
    ("skrt", "skrrt"),
    ("ya'll", "y'all"),
    ("yall", "y'all"),
    ("whoa", "woah"),
    ("boujee", "bougie"),
    ("boujie", "bougie"),
    ("oughtta", "oughta"),
    ("li'l", "lil'"),
    ("cuz", "'cause"),
    ("coz", "'cause"),
    ("tho", "though"),
    ("aye", "ayy"),
];
/// Only in songs without Dutch, where these are (or look like) other words.
const ENGLISH_SPELLINGS: &[(&str, &str)] = &[
    ("ima", "I'ma"),
    ("ok", "okay"),
    ("til", "'til"),
    ("ay", "ayy"),
    ("lil", "lil'"),
    ("idk", "I don't know"),
    ("naïve", "naive"),
];

const NUMBERS_EN: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
];
const NUMBERS_NL: &[&str] = &[
    "nul", "één", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen", "tien",
];

fn format_line(text: &str, language: &str) -> String {
    let text = straight_quotes(text).replace('…', "...");
    // Ad-libs: a space before the bracket, a capital after it.
    let mut spaced = String::with_capacity(text.len() + 4);
    let mut chars = text.chars().peekable();
    let mut capital = false;
    while let Some(c) = chars.next() {
        if c == '(' && spaced.chars().last().is_some_and(char::is_alphanumeric) {
            spaced.push(' ');
        }
        // "!!" and "??" become one mark.
        if matches!(c, '!' | '?') && chars.peek() == Some(&c) {
            continue;
        }
        if capital && c.is_alphabetic() {
            spaced.extend(c.to_uppercase());
        } else {
            spaced.push(c);
        }
        capital = c == '(';
    }

    let words: Vec<&str> = spaced.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    for (i, word) in words.iter().enumerate() {
        out.push(format_word(
            word,
            i.checked_sub(1).map(|p| words[p]),
            words.get(i + 1).copied(),
            language,
        ));
    }
    let mut line = capitalise(&out.join(" "));
    // Commas and full stops at the end of a line say nothing. Dots of an
    // abbreviation (a.m.) and a trailing "..." do.
    while line.ends_with([',', ';'])
        || (line.ends_with('.') && !line.ends_with("..") && !ends_in_abbreviation(&line))
    {
        line.pop();
    }
    line
}

fn format_word(word: &str, prev: Option<&str>, next: Option<&str>, language: &str) -> String {
    let dutch = language.contains("nl");
    let english = language.contains("en");
    if word == "&" {
        return match (english, dutch) {
            (true, false) => "and".into(),
            (false, true) => "en".into(),
            _ => word.into(),
        };
    }
    // The bare word, without the punctuation around it.
    let is_edge = |c: char| !c.is_alphanumeric();
    let start = word.len() - word.trim_start_matches(is_edge).len();
    let end = word.trim_end_matches(is_edge).len();
    if start >= end {
        return word.into();
    }
    let (before, bare, after) = (&word[..start], &word[start..end], &word[end..]);
    let glue = |s: &str| {
        // The word may bring its own apostrophe where one stands already.
        let before = if s.starts_with('\'') {
            before.trim_end_matches('\'')
        } else {
            before
        };
        let after = if s.ends_with('\'') {
            after.trim_start_matches('\'')
        } else {
            after
        };
        format!("{before}{s}{after}")
    };

    // Small numbers in words, unless they belong to a time, a price or a name.
    let numbers = match (english, dutch) {
        (true, false) => Some(NUMBERS_EN),
        (false, true) => Some(NUMBERS_NL),
        _ => None,
    };
    if let (Some(names), Ok(value)) = (numbers, bare.parse::<usize>()) {
        let next = next.unwrap_or("").trim_matches(is_edge).to_lowercase();
        let unit = [
            "o'clock", "a.m", "p.m", "am", "pm", "percent", "procent", "uur",
        ]
        .contains(&next.as_str());
        let name = prev.is_some_and(|p| {
            let p = p.trim_matches(is_edge);
            p.chars().next().is_some_and(char::is_uppercase) && p != "I" && !p.starts_with("I'")
        }) && !before.contains('(');
        // At the start of a line every word has a capital, so that isn't a name.
        let plain = before.chars().all(|c| matches!(c, '(' | '"' | '\''))
            && after
                .chars()
                .all(|c| matches!(c, ')' | '"' | ',' | '.' | '!' | '?'));
        if plain && !unit && !name && bare.len() == value.to_string().len() {
            if let Some(n) = names.get(value) {
                return glue(n);
            }
        }
        return word.into();
    }

    if !english && !dutch {
        return word.into();
    }
    let lower = bare.to_lowercase();
    let find = |t: &[(&str, &'static str)]| t.iter().find(|(k, _)| *k == lower).map(|(_, v)| *v);
    let Some(new) = find(SPELLINGS).or_else(|| (!dutch).then(|| find(ENGLISH_SPELLINGS)).flatten())
    else {
        return word.into();
    };
    let capital = bare.chars().next().is_some_and(char::is_uppercase);
    // "Lil Wayne" is a name, "lil homie" isn't.
    if new == "lil'"
        && capital
        && next.is_some_and(|n| n.chars().next().is_some_and(char::is_uppercase))
    {
        return word.into();
    }
    // An acronym in capitals is sung as letters.
    if bare.chars().count() > 1 && bare.chars().all(char::is_uppercase) && lower != "ok" {
        return word.into();
    }
    if capital {
        glue(&capitalise_word(new))
    } else {
        glue(new)
    }
}

fn straight_quotes(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '‘' | '’' | '‚' | '`' => '\'',
            '“' | '”' | '„' => '"',
            _ => c,
        })
        .collect()
}

/// Capital at the start of a line, also behind a bracket or quote. Dutch
/// "'t is" keeps its small letter.
fn capitalise(s: &str) -> String {
    match s.find(|c: char| !matches!(c, '(' | '"')) {
        Some(at) => {
            let mut chars = s[at..].chars();
            let first = chars.next().unwrap();
            format!("{}{}{}", &s[..at], first.to_uppercase(), chars.as_str())
        }
        None => s.to_string(),
    }
}

/// [`capitalise`], but "'cause" becomes "'Cause".
fn capitalise_word(s: &str) -> String {
    match s.strip_prefix('\'') {
        Some(rest) => format!("'{}", capitalise(rest)),
        None => capitalise(s),
    }
}

/// "a.m." or "D.C.": a single letter between dots.
fn ends_in_abbreviation(line: &str) -> bool {
    let c: Vec<char> = line.chars().rev().take(3).collect();
    matches!(c[..], ['.', l, '.'] if l.is_alphabetic())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One line every 3 s; "" makes a 10 s pause and a stanza break.
    fn song(text: &str) -> Vec<Line> {
        let (mut t, mut gap, mut out) = (0, false, Vec::new());
        for l in text.trim().lines().map(str::trim) {
            if l.is_empty() {
                t += 10_000;
                gap = true;
                continue;
            }
            out.push(Line {
                start_ms: t,
                end_ms: t + 3_000,
                text: l.into(),
                new_stanza: gap,
            });
            t += 3_000;
            gap = false;
        }
        out
    }

    fn headers(text: &str) -> Vec<String> {
        text.lines()
            .filter(|l| l.starts_with('['))
            .map(str::to_string)
            .collect()
    }

    const V1: &str = "Morning light on the kitchen floor\nCoffee cold by the open door\nLetters piled where you used to stand\nKeys still warm in the palm of my hand\n";
    const V2: &str = "Seven streets and a broken sign\nEvery window looks like mine\nRadio playing a distant tune\nPaper lanterns below the moon\n";
    const V3: &str = "Maybe the river will know my name\nMaybe the winter will do the same\nAnd if the harbour is empty and grey\nI will be singing it anyway\n";
    const CH: &str = "Carry me over the water tonight\nCarry me under the silver light\nNobody else is going to hear\n";
    /// The same chorus, heard and cut a little differently.
    const CH_B: &str = "Carry me over the water\nTonight carry me under a silver light\nNobody else is gonna hear\n";

    #[test]
    fn finds_the_parts_of_a_song() {
        let text = format!("Yeah yeah\n{CH}{V1}{CH_B}{V2}{CH}{CH_B}{V3}{CH}Goodnight now\n");
        let out = render(&song(&text), &SongInfo::default(), "en", false);
        assert_eq!(
            headers(&out),
            [
                "[Intro]",
                "[Chorus]",
                "[Verse 1]",
                "[Chorus]",
                "[Verse 2]",
                "[Chorus]",
                "[Bridge]",
                "[Chorus]",
                "[Outro]"
            ],
            "{out}"
        );
        // Typed out in full, and blank lines only between the parts.
        assert_eq!(out.matches("Nobody else").count(), 5);
        assert_eq!(out.matches("\n\n").count(), 8);
        assert!(!out.contains("\n\n\n") && out.contains("\n\n[Verse 1]\nMorning light"));
    }

    #[test]
    fn without_a_chorus_there_are_verses() {
        let out = render(
            &song(&format!("{V1}\n{V2}")),
            &SongInfo::default(),
            "en",
            false,
        );
        assert_eq!(headers(&out), ["[Verse 1]", "[Verse 2]"]);
        let out = render(&song(V1), &SongInfo::default(), "en", false);
        assert_eq!(headers(&out), ["[Verse]"]);
        // A pause doesn't make a two-line verse, but a person's break does.
        let short = format!("{V1}\nMaybe the river\nWill know my name\n");
        let out = render(&song(&short), &SongInfo::default(), "en", false);
        assert_eq!(headers(&out), ["[Verse]"]);
        let out = render(&song(&short), &SongInfo::default(), "en", true);
        assert_eq!(headers(&out), ["[Verse 1]", "[Verse 2]"]);
        // Repeating right away is not a chorus.
        let twice = "Maybe the river will know\nMaybe the winter will too\n";
        let out = render(
            &song(&format!("{twice}{twice}{V1}")),
            &SongInfo::default(),
            "en",
            false,
        );
        assert_eq!(headers(&out), ["[Verse]"]);
    }

    #[test]
    fn dutch_title_line() {
        let info = |title: &str, artist: &str| SongInfo {
            title: Some(title.into()),
            artist: Some(artist.into()),
        };
        let title = |t, a| dutch_title(&info(t, a)).unwrap();
        assert_eq!(title("Zeldzaam", "Frenna"), "[Songtekst van \"Zeldzaam\"]");
        assert_eq!(
            title("WEET NIET", "kruzer • Hiltje"),
            "[Songtekst van \"WEET NIET\" ft. Hiltje]"
        );
        assert_eq!(
            title("Venus (feat. Ronnie Flex & Snelle)", "Frenna feat. Snelle"),
            "[Songtekst van \"Venus\" ft. Ronnie Flex & Snelle]"
        );
        let lines = song("Ik weet niet wat je ziet in mij\nMaar het is nog niet voorbij");
        let i = info("Weg", "A");
        assert_eq!(guess_language(&lines), "nl");
        let mixed = song("I need a win\nI close my eyes and I see the stars\nDachten dat ik niet was\nToch ben ik nu hem");
        assert_eq!(guess_language(&mixed), "nl+en");
        assert_eq!(guess_language(&song(V1)), "en");
        for lang in ["nl", "nl+en", ""] {
            assert!(render(&lines, &i, lang, false)
                .starts_with("[Songtekst van \"Weg\"]\n\n[Verse]\nIk"));
        }
        assert!(render(&song(V1), &i, "", false).starts_with("[Verse]"));
        assert!(render(&lines, &i, "en+nl", false).starts_with("[Verse]"));
        assert_eq!(render(&[], &i, "en", false), "[Instrumental]\n");
    }

    #[test]
    fn lines_follow_the_rules() {
        let en = |s: &str| format_line(s, "en");
        assert_eq!(en("hold me close(yeah),"), "Hold me close (Yeah)");
        assert_eq!(en("(yeah) it’s “fine”."), "(Yeah) it's \"fine\"");
        assert_eq!(en("Turn it up!!!"), "Turn it up!");
        assert_eq!(
            en("I need 5 reasons & 2, maybe"),
            "I need five reasons and two, maybe"
        );
        assert_eq!(en("Meet me at 8 p.m."), "Meet me at 8 p.m.");
        assert_eq!(
            en("Two Jordan 4 boxes, 24/7, 100"),
            "Two Jordan 4 boxes, 24/7, 100"
        );
        assert_eq!(en("It costs $5 at 7:45"), "It costs $5 at 7:45");
        assert_eq!(en("Cuz imma stay, ok?"), "'Cause I'ma stay, okay?");
        assert_eq!(
            en("'cuz lil homie saw Lil Wayne"),
            "'cause lil' homie saw Lil Wayne"
        );
        assert_eq!(en("Wait 'til then"), "Wait 'til then");
        assert_eq!(en("Wait..."), "Wait...");
        let nl = |s: &str| format_line(s, "nl");
        assert_eq!(nl("'t is 5 voor 12,"), "'t is vijf voor 12");
        assert_eq!(nl("Til me op, om 3 uur"), "Til me op, om 3 uur");
        // Dutch songs are full of English.
        assert_eq!(nl("Oh whoa, I need a win."), "Oh woah, I need a win");
        // Mixed songs: only what is safe in both languages.
        assert_eq!(format_line("Imma til 5", "nl+en"), "I'ma til 5");
        assert_eq!(format_line("Doe het, aye", "nl+en"), "Doe het, ayy");
    }
}
