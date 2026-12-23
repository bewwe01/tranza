//! Write tidied lyrics as plain text or as a timed `.lrc` file.

use std::path::{Path, PathBuf};

use crate::cleanup::Line;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    Txt,
    Lrc,
    /// Laid out for pasting into Genius, see [`crate::genius`].
    Genius,
}

impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Format::Txt => "txt",
            Format::Lrc => "lrc",
            // Its own name: a plain .txt may sit next to it.
            Format::Genius => "genius.txt",
        }
    }
}

/// Optional song details written into the file header.
#[derive(Debug, Clone, Default)]
pub struct SongInfo {
    pub title: Option<String>,
    pub artist: Option<String>,
}

/// Plain lyrics, one line per sung phrase, blank lines between stanzas.
pub fn to_txt(lines: &[Line]) -> String {
    let mut out = String::new();
    for line in lines {
        if line.new_stanza && !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&line.text);
        out.push('\n');
    }
    out
}

/// Timed lyrics in the common `.lrc` format (`[mm:ss.xx] text`).
pub fn to_lrc(lines: &[Line], info: &SongInfo, language: &str) -> String {
    let mut out = String::new();
    if let Some(t) = &info.title {
        out.push_str(&format!("[ti:{}]\n", one_line(t)));
    }
    if let Some(a) = &info.artist {
        out.push_str(&format!("[ar:{}]\n", one_line(a)));
    }
    if !language.is_empty() {
        out.push_str(&format!("[la:{language}]\n"));
    }
    out.push_str("[re:Tranza]\n");
    for (i, line) in lines.iter().enumerate() {
        out.push_str(&format!("[{}]{}\n", lrc_time(line.start_ms), line.text));
        // An empty line where the singing stops for a while, so players
        // don't keep the last line lit through an instrumental.
        if let Some(next) = lines.get(i + 1) {
            if next.start_ms >= line.end_ms + LRC_GAP_MS && line.end_ms > line.start_ms {
                out.push_str(&format!("[{}]\n", lrc_time(line.end_ms)));
            }
        }
    }
    out
}

/// A pause this long between two lines gets an empty `.lrc` line.
const LRC_GAP_MS: u64 = 4_000;

/// Show every line `ms` earlier (some players and people like a lead-in).
pub fn shift_earlier(lines: &mut [Line], ms: u64) {
    for line in lines {
        line.start_ms = line.start_ms.saturating_sub(ms);
        line.end_ms = line.end_ms.saturating_sub(ms);
    }
}

pub fn render(lines: &[Line], format: Format, info: &SongInfo, language: &str) -> String {
    match format {
        Format::Txt => to_txt(lines),
        Format::Lrc => to_lrc(lines, info, language),
        Format::Genius => crate::genius::render(lines, info, language, false),
    }
}

fn lrc_time(ms: u64) -> String {
    let centis = ms / 10;
    format!(
        "{:02}:{:02}.{:02}",
        centis / 6000,
        (centis / 100) % 60,
        centis % 100
    )
}

fn one_line(s: &str) -> String {
    s.replace(['\n', '\r', ']'], " ")
}

/// Where to write the lyrics for `audio`: same file name, new extension,
/// either next to the audio or inside `out_dir`.
pub fn output_path(audio: &Path, out_dir: Option<&Path>, format: Format) -> PathBuf {
    let name = audio
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "lyrics".into());
    let dir = out_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| audio.parent().map(Path::to_path_buf).unwrap_or_default());
    dir.join(named(&name, format.extension()))
}

/// `stem.ext`. Unlike `Path::with_extension`, a dot in the name is kept:
/// "7. Song" becomes "7. Song.lrc", not "7.lrc".
pub fn named(stem: &std::ffi::OsStr, ext: &str) -> std::ffi::OsString {
    let mut name = stem.to_os_string();
    name.push(".");
    name.push(ext);
    name
}

/// A file name that is safe on Windows and Android, e.g. for `Artist - Title.txt`.
pub fn safe_file_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_end_matches('.').trim();
    let mut out: String = trimmed.chars().take(150).collect();
    if out.is_empty() {
        out = "lyrics".into();
    }
    // Reserved device names on Windows.
    const RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "LPT1", "LPT2", "LPT3",
    ];
    if RESERVED.contains(&out.to_ascii_uppercase().as_str()) {
        out.push('_');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(start: u64, text: &str, new_stanza: bool) -> Line {
        Line {
            start_ms: start,
            end_ms: start + 1000,
            text: text.into(),
            new_stanza,
        }
    }

    #[test]
    fn txt_has_stanza_breaks() {
        let lines = [
            line(0, "One", false),
            line(1000, "Two", false),
            line(9000, "Three", true),
        ];
        assert_eq!(to_txt(&lines), "One\nTwo\n\nThree\n");
    }

    #[test]
    fn lrc_timestamps() {
        let info = SongInfo {
            title: Some("Song".into()),
            artist: Some("Band".into()),
        };
        let lrc = to_lrc(&[line(83_450, "Hi", false)], &info, "nl");
        assert_eq!(
            lrc,
            "[ti:Song]\n[ar:Band]\n[la:nl]\n[re:Tranza]\n[01:23.45]Hi\n"
        );
    }

    #[test]
    fn output_paths() {
        assert_eq!(
            output_path(Path::new("/m/7. Violent Song.flac"), None, Format::Lrc),
            PathBuf::from("/m/7. Violent Song.lrc")
        );
        assert_eq!(
            output_path(Path::new("/m/a/song.flac"), None, Format::Txt),
            PathBuf::from("/m/a/song.txt")
        );
        assert_eq!(
            output_path(
                Path::new("/m/a/song.flac"),
                Some(Path::new("/o")),
                Format::Lrc
            ),
            PathBuf::from("/o/song.lrc")
        );
    }

    #[test]
    fn safe_names() {
        assert_eq!(
            safe_file_name("AC/DC - What? *Live*"),
            "AC_DC - What_ _Live_"
        );
        assert_eq!(safe_file_name("con"), "con_");
        assert_eq!(safe_file_name("..."), "lyrics");
    }
}
