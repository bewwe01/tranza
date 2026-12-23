//! Exact line timings for .lrc: CTC forced alignment with wav2vec2.
//!
//! Whisper knows *what* is sung but only roughly *when*. A wav2vec2 model
//! trained with CTC gives, every 20 ms, how likely each letter is; the most
//! likely path through those frames that spells out the known lyrics, in
//! order, says when every letter starts. That is precise to a frame or two.
//!
//! The lyrics are aligned in one pass, so a chorus that repeats lands on the
//! right repetition. Each line may only move a limited distance from where
//! Whisper (or the caller) put it: that keeps a misheard or invented line from
//! dragging the rest along.
//!
//! The model is the English wav2vec2-base; Dutch is aligned with it too.
//! Forced alignment only needs the letters' rough sounds. In the Dutch test
//! song the hook is one recording used twice, and most of its lines land within
//! two frames of the same spot both times.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::audio::WHISPER_SAMPLE_RATE;
use crate::onnx::cpu_session;

/// One output frame per 320 input samples (20 ms).
const HOP: usize = 320;
const FRAME_MS: u64 = 20;
const VOCAB: usize = 32;
const BLANK: u8 = 0;
const WORD_SEP: u8 = 4;
/// The model looks at this much audio at a time, plus context on both sides.
const CHUNK_SECONDS: usize = 20;
const CONTEXT_SECONDS: usize = 2;

/// Letter ids of wav2vec2-base-960h ("<pad>" is the CTC blank).
fn letter_id(c: char) -> Option<u8> {
    Some(match c {
        'E' => 5,
        'T' => 6,
        'A' => 7,
        'O' => 8,
        'N' => 9,
        'I' => 10,
        'H' => 11,
        'S' => 12,
        'R' => 13,
        'D' => 14,
        'L' => 15,
        'U' => 16,
        'M' => 17,
        'W' => 18,
        'C' => 19,
        'F' => 20,
        'G' => 21,
        'Y' => 22,
        'P' => 23,
        'B' => 24,
        'V' => 25,
        'K' => 26,
        '\'' => 27,
        'X' => 28,
        'J' => 29,
        'Q' => 30,
        'Z' => 31,
        _ => return None,
    })
}

/// The letters of a line as model ids, words separated by the word token.
/// Accents are dropped ("é" → "E"), anything else without a sound is skipped.
pub fn line_tokens(line: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for word in line.split_whitespace() {
        let ids: Vec<u8> = word
            .chars()
            .flat_map(fold_letter)
            .filter_map(letter_id)
            .collect();
        if !ids.is_empty() {
            out.extend(ids);
            out.push(WORD_SEP);
        }
    }
    out
}

/// Upper-case, without accents, typographic apostrophes as plain ones.
fn fold_letter(c: char) -> Vec<char> {
    let c = match c {
        '’' | '‘' | '`' | '´' => '\'',
        'à' | 'á' | 'â' | 'ä' | 'ã' | 'å' | 'À' | 'Á' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'A',
        'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' | 'е' | 'Е' => 'E',
        'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ò' | 'ó' | 'ô' | 'ö' | 'õ' | 'Ò' | 'Ó' | 'Ô' | 'Ö' | 'Õ' => 'O',
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ç' | 'Ç' => 'C',
        'ñ' | 'Ñ' => 'N',
        'ÿ' | 'ý' | 'Ý' => 'Y',
        'ß' => return vec!['S', 'S'],
        'æ' | 'Æ' => return vec!['A', 'E'],
        'œ' | 'Œ' => return vec!['O', 'E'],
        c => c,
    };
    c.to_uppercase().collect()
}

/// Per-frame letter log-probabilities for a whole song.
pub struct Emissions {
    frames: usize,
    /// `frames * VOCAB` log-probabilities.
    logp: Vec<f32>,
    /// Whether anything is audible in each frame.
    audible: Vec<bool>,
}

impl Emissions {
    pub fn frames(&self) -> usize {
        self.frames
    }

    fn at(&self, t: usize, id: u8) -> f32 {
        self.logp[t * VOCAB + id as usize]
    }
}

/// Runs on the CPU only: the model is small and 8-bit, which GPUs gain little
/// from, and a wrong time is worse than a slightly slower one.
pub struct Aligner {
    session: Mutex<Session>,
}

impl Aligner {
    pub fn load(model_path: &Path, threads: usize) -> Result<Self> {
        if !model_path.is_file() {
            bail!("lyrics alignment model not found: {}", model_path.display());
        }
        Ok(Aligner {
            session: Mutex::new(cpu_session(model_path, threads.max(1))?),
        })
    }

    /// Letter probabilities for 16 kHz mono audio (best: isolated vocals).
    pub fn emissions(
        &self,
        samples: &[f32],
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Emissions> {
        let rate = WHISPER_SAMPLE_RATE as usize;
        let chunk = CHUNK_SECONDS * rate;
        let context = CONTEXT_SECONDS * rate;
        let frames = samples.len() / HOP;
        let mut logp = Vec::with_capacity(frames * VOCAB);
        let mut start = 0;
        while start < samples.len() && logp.len() < frames * VOCAB {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let a = start.saturating_sub(context);
            let b = (start + chunk + context).min(samples.len());
            let input = normalised(&samples[a..b]);
            let out = run_session(&mut self.session.lock().unwrap(), &input)?;
            let have = out.len() / VOCAB;
            let f0 = ((start - a) / HOP).min(have);
            let want = ((start + chunk).min(samples.len()) - start) / HOP;
            let f1 = (f0 + want).min(have);
            for f in f0..f1 {
                log_softmax_into(&out[f * VOCAB..(f + 1) * VOCAB], &mut logp);
            }
            // A chunk can come back a frame short: pad with "blank" frames.
            for _ in f1..f0 + want {
                let mut blank = [-30.0f32; VOCAB];
                blank[BLANK as usize] = 0.0;
                logp.extend_from_slice(&blank);
            }
            start += chunk;
            progress((start.min(samples.len()) as f32) / samples.len() as f32);
        }
        logp.truncate(frames * VOCAB);
        Ok(Emissions {
            frames: logp.len() / VOCAB,
            audible: audible_frames(samples, logp.len() / VOCAB),
            logp,
        })
    }
}

fn run_session(session: &mut Session, input: &[f32]) -> Result<Vec<f32>> {
    let tensor = TensorRef::from_array_view(([1usize, input.len()], input))
        .map_err(|e| anyhow!("alignment input: {e}"))?;
    let outputs = session
        .run(ort::inputs![tensor])
        .map_err(|e| anyhow!("alignment: {e}"))?;
    let (_, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("alignment output: {e}"))?;
    Ok(data.to_vec())
}

/// Frames louder than silence, taken as 28 dB below the song's loud parts.
fn audible_frames(samples: &[f32], frames: usize) -> Vec<bool> {
    let power: Vec<f32> = samples
        .chunks_exact(HOP)
        .take(frames)
        .map(|c| c.iter().map(|v| v * v).sum::<f32>() / HOP as f32)
        .collect();
    let mut sorted = power.clone();
    sorted.sort_by(f32::total_cmp);
    let loud = sorted.get(sorted.len() * 9 / 10).copied().unwrap_or(0.0);
    let floor = loud * 10f32.powf(-2.8);
    let mut out: Vec<bool> = power.iter().map(|&p| p > floor).collect();
    out.resize(frames, false);
    out
}

/// Zero mean, unit variance: what the model was trained on.
fn normalised(x: &[f32]) -> Vec<f32> {
    let n = x.len().max(1) as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (var.sqrt() + 1e-7);
    x.iter()
        .map(|&v| ((v as f64 - mean) * scale) as f32)
        .collect()
}

fn log_softmax_into(logits: &[f32], out: &mut Vec<f32>) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    let log_sum = sum.ln() + max;
    out.extend(logits.iter().map(|&v| v - log_sum));
}

/// Where one line was found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub start_ms: u64,
    pub end_ms: u64,
    /// Mean log-probability of the line's letters where they were placed;
    /// very low means the text isn't really there.
    pub confidence: f32,
}

/// Align `lines` (in order) to the audio. `windows[i]` is the stretch (ms)
/// line `i` must be sung in, or `None` for anywhere between its neighbours.
/// Returns where each line starts and ends; `None` for lines without letters.
pub fn align_lines(
    em: &Emissions,
    lines: &[String],
    windows: &[Option<(u64, u64)>],
) -> Vec<Option<Placed>> {
    let placed = align_inner(em, lines, windows);
    if placed.iter().any(Option::is_some) || lines.is_empty() {
        return placed;
    }
    // The windows left no path (they contradict each other): align freely.
    align_inner(em, lines, &vec![None; lines.len()])
}

fn align_inner(
    em: &Emissions,
    lines: &[String],
    windows: &[Option<(u64, u64)>],
) -> Vec<Option<Placed>> {
    let t_len = em.frames;
    // Tokens of all lines with letters, and which line each belongs to.
    let mut tokens: Vec<u8> = Vec::new();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new(); // (line, first token, end token)
    for (i, line) in lines.iter().enumerate() {
        let toks = line_tokens(line);
        if toks.is_empty() {
            continue;
        }
        let first = tokens.len();
        tokens.extend(toks);
        spans.push((i, first, tokens.len()));
    }
    let mut out = vec![None; lines.len()];
    if spans.is_empty() || t_len == 0 {
        return out;
    }

    // Frame windows per aligned line, filled in and made monotonic.
    let last_frame = t_len - 1;
    let mut win: Vec<(usize, usize)> = spans
        .iter()
        .map(|&(i, _, _)| match windows.get(i).copied().flatten() {
            Some((a, b)) => (
                (a / FRAME_MS) as usize,
                ((b / FRAME_MS) as usize).min(last_frame),
            ),
            None => (0, last_frame),
        })
        .collect();
    for k in 1..win.len() {
        win[k].0 = win[k].0.max(win[k - 1].0);
    }
    for k in (0..win.len().saturating_sub(1)).rev() {
        win[k].1 = win[k].1.min(win[k + 1].1);
    }
    for w in &mut win {
        w.1 = w.1.max(w.0).min(last_frame);
    }

    // CTC states: blank, token 0, blank, token 1, ..., blank.
    let n_tok = tokens.len();
    let n_states = 2 * n_tok + 1;
    let label = |s: usize| if s % 2 == 0 { BLANK } else { tokens[s / 2] };
    // States usable at frame t: from the blank before the first line that may
    // still be sung, to the blank after the last line that may have started.
    let mut first_open = 0usize; // first line with win.1 >= t
    let mut last_started = 0usize; // number of lines with win.0 <= t
    let range_at = |first_open: usize, last_started: usize| -> (usize, usize) {
        let lo = if first_open < spans.len() {
            2 * spans[first_open].1
        } else {
            n_states - 1
        };
        let hi = if last_started == 0 {
            0
        } else {
            2 * spans[last_started - 1].2
        };
        (lo, hi.max(lo))
    };

    const NEG: f32 = -1e30;
    let mut dp = vec![NEG; n_states];
    let mut next = vec![NEG; n_states];
    // Back pointers (0 stay, 1 from s-1, 2 from s-2) for the usable range
    // only, two bits each: (lo, packed steps) per frame.
    let mut back: Vec<(usize, Vec<u8>)> = Vec::with_capacity(t_len);

    for t in 0..t_len {
        while first_open < spans.len() && win[first_open].1 < t {
            first_open += 1;
        }
        while last_started < spans.len() && win[last_started].0 <= t {
            last_started += 1;
        }
        let (lo, hi) = range_at(first_open, last_started);
        let mut steps = vec![0u8; (hi - lo) / 4 + 1];
        for v in next.iter_mut() {
            *v = NEG;
        }
        for s in lo..=hi {
            let e = em.at(t, label(s));
            if t == 0 {
                if s <= 1 {
                    next[s] = e;
                }
                continue;
            }
            let mut best = dp[s];
            let mut step = 0u8;
            if s >= 1 && dp[s - 1] > best {
                best = dp[s - 1];
                step = 1;
            }
            if s >= 2 && s % 2 == 1 && tokens[s / 2] != tokens[s / 2 - 1] && dp[s - 2] > best {
                best = dp[s - 2];
                step = 2;
            }
            if best > NEG / 2.0 {
                next[s] = best + e;
                let k = s - lo;
                steps[k / 4] |= step << ((k % 4) * 2);
            }
        }
        std::mem::swap(&mut dp, &mut next);
        back.push((lo, steps));
    }

    let end = n_states - 1;
    let mut s = if dp[end] >= dp[end - 1] { end } else { end - 1 };
    if dp[s] < NEG / 2.0 {
        return out;
    }
    // Walk back, noting the first and last frame of every token.
    let mut tok_first = vec![usize::MAX; n_tok];
    let mut tok_last = vec![0usize; n_tok];
    let mut tok_score = vec![0.0f32; n_tok];
    let mut tok_frames = vec![0u32; n_tok];
    for t in (0..t_len).rev() {
        if s % 2 == 1 {
            let j = s / 2;
            tok_first[j] = t;
            tok_last[j] = tok_last[j].max(t);
            tok_score[j] += em.at(t, tokens[j]);
            tok_frames[j] += 1;
        }
        let (lo, ref steps) = back[t];
        let k = s.wrapping_sub(lo);
        let step = if s >= lo && k / 4 < steps.len() {
            (steps[k / 4] >> ((k % 4) * 2)) & 3
        } else {
            0
        };
        s -= step as usize;
    }

    for &(i, first, end_tok) in &spans {
        let letters: Vec<usize> = (first..end_tok)
            .filter(|&j| tokens[j] != WORD_SEP)
            .collect();
        let (Some(&a), Some(&b)) = (letters.first(), letters.last()) else {
            continue;
        };
        if tok_first[a] == usize::MAX {
            continue;
        }
        let score: f32 = letters.iter().map(|&j| tok_score[j]).sum();
        let frames: u32 = letters.iter().map(|&j| tok_frames[j]).sum();
        out[i] = Some(Placed {
            start_ms: line_start(
                &tokens[first..end_tok],
                &tok_first[first..end_tok],
                &em.audible,
            ) as u64
                * FRAME_MS,
            end_ms: (tok_last[b] as u64 + 1) * FRAME_MS,
            confidence: score / frames.max(1) as f32,
        });
    }
    out
}

/// The frame a line starts at: its first letter, unless that letter was
/// picked up before the voice comes in. If there is silence between the start
/// and the next letter, the line starts where the last such silence ends.
fn line_start(tokens: &[u8], first: &[usize], audible: &[bool]) -> usize {
    let start = first[0];
    // The next letter of the same word; a one-letter word stays put.
    let next = match (tokens.get(1), first.get(1)) {
        (Some(&t), Some(&f)) if t != WORD_SEP && f != usize::MAX => f,
        _ => return start,
    };
    (start..next)
        .rev()
        .find(|&t| !audible.get(t).copied().unwrap_or(true))
        .map_or(start, |t| t + 1)
}

/// How far a transcribed line may move from where Whisper put it.
const EARLIER_MS: u64 = 3_000;
const LATER_MS: u64 = 8_000;
/// Below this mean letter log-probability a transcribed line is taken to be
/// not really there (misheard or invented) and keeps Whisper's time.
const MIN_CONFIDENCE: f32 = -6.0;

/// Give `lines` exact start (and end) times from the audio.
///
/// `guided`: the lines come from Whisper and their times are close; each
/// stays within a few seconds of it. Otherwise (known lyrics) the lines carry
/// no times and are placed anywhere, in order.
/// Returns how many lines were placed by the aligner.
pub fn retime(em: &Emissions, lines: &mut [crate::cleanup::Line], guided: bool) -> usize {
    if lines.is_empty() {
        return 0;
    }
    let texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
    let windows: Vec<Option<(u64, u64)>> = lines
        .iter()
        .map(|l| guided.then(|| (l.start_ms.saturating_sub(EARLIER_MS), l.start_ms + LATER_MS)))
        .collect();
    let placed = align_lines(em, &texts, &windows);
    let debug = std::env::var_os("TRANZA_DEBUG_ALIGN").is_some();
    let mut count = 0;
    let mut known: Vec<Option<(u64, u64)>> = vec![None; lines.len()];
    for (i, p) in placed.iter().enumerate() {
        if debug {
            match p {
                Some(p) => eprintln!(
                    "align {:7.2} -> {:7.2} conf {:6.2}  {}",
                    lines[i].start_ms as f64 / 1000.0,
                    p.start_ms as f64 / 1000.0,
                    p.confidence,
                    lines[i].text
                ),
                None => eprintln!(
                    "align {:7.2} -> none  {}",
                    lines[i].start_ms as f64 / 1000.0,
                    lines[i].text
                ),
            }
        }
        if let Some(p) = p {
            if !guided || p.confidence >= MIN_CONFIDENCE {
                known[i] = Some((p.start_ms, p.end_ms));
                count += 1;
            }
        }
    }
    let song_end = em.frames as u64 * FRAME_MS;
    for i in 0..lines.len() {
        if let Some((a, b)) = known[i] {
            lines[i].start_ms = a;
            lines[i].end_ms = b;
            continue;
        }
        // Not placed: between its placed neighbours, at its own time if that
        // fits (guided), else spread evenly.
        let prev = (0..i).rev().find_map(|k| known[k].map(|(_, b)| (k, b)));
        let next = (i + 1..lines.len()).find_map(|k| known[k].map(|(a, _)| (k, a)));
        let lo = prev.map(|p| p.1).unwrap_or(0);
        let hi = next.map(|n| n.1).unwrap_or(song_end).max(lo);
        if guided && (lo..=hi).contains(&lines[i].start_ms) {
            continue;
        }
        let from = prev.map(|p| p.0 as i64).unwrap_or(-1);
        let to = next.map(|n| n.0 as i64).unwrap_or(lines.len() as i64);
        let frac = (i as i64 - from) as f64 / (to - from) as f64;
        lines[i].start_ms = lo + ((hi - lo) as f64 * frac) as u64;
    }
    // In order, and each line ends where the next begins at the latest.
    for i in 1..lines.len() {
        if lines[i].start_ms < lines[i - 1].start_ms {
            lines[i].start_ms = lines[i - 1].start_ms;
        }
    }
    for i in 0..lines.len() {
        let next = lines.get(i + 1).map(|l| l.start_ms).unwrap_or(song_end);
        if lines[i].end_ms <= lines[i].start_ms || lines[i].end_ms > next {
            lines[i].end_ms = next.max(lines[i].start_ms);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Emissions that say `text` (one letter per `per` frames, blanks between
    /// words) starting at `at` frames, silence elsewhere.
    fn fake(total: usize, parts: &[(usize, &str)], per: usize) -> Emissions {
        let mut ids = vec![BLANK; total];
        for &(at, text) in parts {
            let mut t = at;
            for id in line_tokens(text) {
                if id == WORD_SEP {
                    t += per;
                    continue;
                }
                for k in 0..per {
                    ids[t + k] = id;
                }
                t += per;
                ids[t] = BLANK;
                t += 1;
            }
        }
        let mut logp = Vec::with_capacity(total * VOCAB);
        for id in ids {
            for v in 0..VOCAB as u8 {
                logp.push(if v == id { -0.01 } else { -8.0 });
            }
        }
        Emissions {
            frames: total,
            logp,
            audible: vec![true; total],
        }
    }

    #[test]
    fn tokens_fold_accents_and_skip_symbols() {
        assert_eq!(line_tokens("Ménage, ok!"), line_tokens("menage ok"));
        assert!(line_tokens("♪ ... ♪").is_empty());
    }

    #[test]
    fn finds_each_line_where_it_is_sung() {
        let em = fake(600, &[(50, "far from here"), (300, "go away")], 3);
        let lines = vec!["Far from here".to_string(), "Go away".to_string()];
        let placed = align_lines(&em, &lines, &[None, None]);
        assert_eq!(placed[0].unwrap().start_ms, 50 * FRAME_MS);
        assert_eq!(placed[1].unwrap().start_ms, 300 * FRAME_MS);
    }

    #[test]
    fn a_line_never_starts_in_silence() {
        let pull = line_tokens("Pull");
        let quiet = |from: usize, to: usize| -> Vec<bool> {
            (0..40).map(|t| !(from..to).contains(&t)).collect()
        };
        // First letter at frame 2, the voice comes in at 8 or 15.
        assert_eq!(line_start(&pull, &[2, 20, 23, 26, 29], &quiet(0, 8)), 8);
        assert_eq!(line_start(&pull, &[2, 20, 23, 26, 29], &quiet(5, 15)), 15);
        // No silence: the first letter counts, however long it is held.
        assert_eq!(line_start(&pull, &[2, 20, 23, 26, 29], &quiet(0, 0)), 2);
    }

    #[test]
    fn known_lyrics_get_times_in_order_and_unsung_lines_fit_between() {
        let em = fake(600, &[(50, "far from here"), (300, "go away")], 3);
        let mut lines = crate::lyrics::parse("Far from here\n♪\nGo away");
        assert_eq!(retime(&em, &mut lines, false), 2);
        assert_eq!((lines[0].start_ms, lines[2].start_ms), (1000, 6000));
        assert!(lines[0].end_ms <= lines[1].start_ms && lines[1].start_ms < 6000);
        assert!(lines[1].end_ms <= 6000);
    }

    #[test]
    fn a_repeated_line_lands_on_the_repetition_its_window_allows() {
        let em = fake(
            900,
            &[(50, "go away"), (400, "go away"), (700, "go away")],
            3,
        );
        let lines = vec!["Go away".to_string(); 2];
        // The second line is known to be near the third repetition.
        let windows = [Some((0, 6000)), Some((13000, 18000))];
        let placed = align_lines(&em, &lines, &windows);
        assert_eq!(placed[1].unwrap().start_ms, 700 * FRAME_MS);
    }
}
