//! whisper.cpp, tuned for sung lyrics.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};

use anyhow::{anyhow, bail, Result};
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperState,
};

use crate::audio::WHISPER_SAMPLE_RATE;
use crate::mixed::{self, Scored};
use crate::{Language, Segment, Transcript, Word};

/// Languages auto-detect prefers. Dutch singing is often mistaken for
/// Afrikaans or German, and English with an accent for many things, so a
/// language outside this list must win clearly before it is used.
pub const PREFERRED_LANGUAGES: &[&str] = &["en", "nl"];

/// The two passes of [`Language::Mixed`]; ties go to the first.
pub const MIXED_LANGUAGES: [&str; 2] = ["nl", "en"];

#[derive(Clone)]
pub struct Options {
    pub language: Language,
    /// CPU threads; 0 = all cores, capped at 8 (more rarely helps whisper.cpp).
    pub threads: usize,
    /// Beam search width. 5 is Whisper's reference setting; 1 = greedy (faster, for phones).
    pub beam_size: u32,
    /// Prime the decoder with "Song lyrics." in the right language. Off by
    /// default: on real songs it made Whisper echo the prompt back instead.
    pub lyrics_prompt: bool,
    /// Called with 0–100 while transcribing.
    pub progress: Option<Arc<dyn Fn(i32) + Send + Sync>>,
    /// Set to true from another thread to stop early.
    pub cancel: Arc<AtomicBool>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            language: Language::Auto,
            threads: 0,
            beam_size: 5,
            lyrics_prompt: false,
            progress: None,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Options {
    fn thread_count(&self) -> usize {
        if self.threads > 0 {
            return self.threads;
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
    }
}

/// A loaded model. Loading takes a moment, so keep one around for a batch.
pub struct Transcriber {
    ctx: WhisperContext,
}

impl Transcriber {
    pub fn load(model_path: &Path, use_gpu: bool) -> Result<Self> {
        static QUIET: Once = Once::new();
        QUIET.call_once(whisper_rs::install_logging_hooks);

        if !model_path.is_file() {
            bail!("model not found: {}", model_path.display());
        }
        let mut params = WhisperContextParameters::default();
        params.use_gpu = use_gpu;
        // Word timings: DTW over the model's alignment heads finds when each
        // token is sung, much closer than the segment timestamps. It needs the
        // model's head layout, so only for the standard models we can name.
        if let Some(preset) = dtw_preset(model_path) {
            params.dtw_parameters(DtwParameters {
                mode: DtwMode::ModelPreset {
                    model_preset: preset,
                },
                ..DtwParameters::default()
            });
        }
        let path = model_path
            .to_str()
            .ok_or_else(|| anyhow!("model path is not valid UTF-8"))?;
        let ctx = WhisperContext::new_with_params(path, params)
            .map_err(|e| anyhow!("cannot load model {}: {e}", model_path.display()))?;
        if !ctx.is_multilingual() {
            bail!(
                "{} is an English-only model; use a multilingual one for Dutch",
                model_path.display()
            );
        }
        Ok(Transcriber { ctx })
    }

    /// Transcribe 16 kHz mono samples.
    pub fn transcribe(&self, samples: &[f32], opts: &Options) -> Result<Transcript> {
        if samples.len() < WHISPER_SAMPLE_RATE as usize / 2 {
            bail!("audio is too short to transcribe");
        }
        let threads = opts.thread_count();
        let mut state = self
            .ctx
            .create_state()
            .map_err(|e| anyhow!("whisper state: {e}"))?;

        let language = match &opts.language {
            Language::Mixed => return self.transcribe_mixed(&mut state, samples, opts),
            Language::Auto => detect_language(&mut state, samples, threads)?,
            other => other.code().unwrap_or("en").to_string(),
        };
        if opts.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let scored = self.run_pass(&mut state, samples, &language, opts, (0, 100))?;
        if let Some(p) = &opts.progress {
            p(100);
        }
        Ok(Transcript {
            language,
            segments: scored.into_iter().map(|s| s.segment).collect(),
        })
    }

    /// Dutch and English passes, merged line by line (see [`crate::mixed`]).
    fn transcribe_mixed(
        &self,
        state: &mut WhisperState,
        samples: &[f32],
        opts: &Options,
    ) -> Result<Transcript> {
        let [first, second] = MIXED_LANGUAGES;
        let a = self.run_pass(state, samples, first, opts, (0, 50))?;
        let b = self.run_pass(state, samples, second, opts, (50, 100))?;
        let (segments, report) = mixed::merge(&mixed::drop_junk(a), &mixed::drop_junk(b));
        if std::env::var_os("TRANZA_DEBUG_MIXED").is_some() {
            eprintln!(
                "mixed: {} groups {first}, {} groups {second}",
                report.groups_a, report.groups_b
            );
            for line in &report.decisions {
                eprintln!("  {line}");
            }
        }
        let language = match (report.groups_a, report.groups_b) {
            (_, 0) => first.to_string(),
            (0, _) => second.to_string(),
            (x, y) if x >= y => format!("{first}+{second}"),
            _ => format!("{second}+{first}"),
        };
        if let Some(p) = &opts.progress {
            p(100);
        }
        Ok(Transcript { language, segments })
    }

    /// One whisper.cpp run in `language`. Progress is mapped into `range` (percent).
    fn run_pass(
        &self,
        state: &mut WhisperState,
        samples: &[f32],
        language: &str,
        opts: &Options,
        range: (i32, i32),
    ) -> Result<Vec<Scored>> {
        let strategy = if opts.beam_size > 1 {
            SamplingStrategy::BeamSearch {
                beam_size: opts.beam_size as i32,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 2 }
        };
        let mut params = FullParams::new(strategy);
        params.set_n_threads(opts.thread_count() as i32);
        params.set_language(Some(language));
        params.set_translate(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_special(false);
        params.set_print_timestamps(false);
        // Lyrics repeat; carrying text between windows makes Whisper loop.
        // `no_context` only clears what came before this call: from one
        // 30-second window to the next, text is still carried over unless
        // the context length is zero (which would drop the prompt too).
        params.set_no_context(true);
        if !opts.lyrics_prompt {
            params.set_n_max_text_ctx(0);
        }
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        // Per-token times: the fallback when DTW has none.
        params.set_token_timestamps(true);
        if opts.lyrics_prompt {
            params.set_initial_prompt(Language::lyrics_prompt(language));
        }

        // Not `set_abort_callback_safe`: in whisper-rs 0.16 it boxes the closure
        // as a trait object but calls it as the concrete type, so whisper.cpp
        // reads garbage and aborts the encoder (error -6). Pass the flag directly.
        // `opts.cancel` outlives `state.full`, so the pointer stays valid.
        unsafe {
            params.set_abort_callback(Some(abort_if_cancelled));
            params.set_abort_callback_user_data(Arc::as_ptr(&opts.cancel) as *mut std::ffi::c_void);
        }
        if let Some(progress) = opts.progress.clone() {
            let (lo, hi) = range;
            params.set_progress_callback_safe(move |p: i32| {
                progress(lo + p.clamp(0, 100) * (hi - lo) / 100)
            });
        }

        let result = state.full(params, samples);
        if opts.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        result.map_err(|e| anyhow!("transcription failed: {e}"))?;

        // Ids at or above end-of-text are special and timestamp tokens.
        let eot = self.ctx.token_eot();
        let mut out = Vec::new();
        for i in 0..state.full_n_segments() {
            let Some(seg) = state.get_segment(i) else {
                continue;
            };
            let text = seg
                .to_str_lossy()
                .map(|s| s.into_owned())
                .unwrap_or_default();
            let (mut logp_sum, mut tokens) = (0.0f32, 0u32);
            let mut words = WordBuilder::default();
            for t in 0..seg.n_tokens() {
                let Some(tok) = seg.get_token(t) else {
                    continue;
                };
                if tok.token_id() >= eot {
                    continue;
                }
                logp_sum += tok.token_probability().max(1e-6).ln();
                tokens += 1;
                let data = tok.token_data();
                let at = if data.t_dtw >= 0 && std::env::var_os("TRANZA_T0").is_none() {
                    data.t_dtw
                } else {
                    data.t0
                };
                words.push(tok.to_bytes().unwrap_or_default(), at, data.t1);
            }
            // whisper.cpp timestamps are in centiseconds.
            out.push(Scored {
                segment: Segment {
                    start_ms: seg.start_timestamp().max(0) as u64 * 10,
                    end_ms: seg.end_timestamp().max(0) as u64 * 10,
                    text,
                    words: words.finish(),
                },
                logp_sum,
                tokens,
            });
        }
        Ok(out)
    }
}

unsafe extern "C" fn abort_if_cancelled(user_data: *mut std::ffi::c_void) -> bool {
    // SAFETY: user_data is the `AtomicBool` inside `Options::cancel`, alive for the whole call.
    unsafe { (*(user_data as *const AtomicBool)).load(Ordering::Relaxed) }
}

/// Pick the language from the parts of the song most likely to hold vocals.
///
/// whisper.cpp's own auto-detect only listens to the first 30 seconds, which
/// in a song is often an instrumental intro. Instead, take the two loudest
/// 30-second windows (usually choruses), average their language scores, and
/// prefer English/Dutch unless another language clearly wins.
fn detect_language(state: &mut WhisperState, samples: &[f32], threads: usize) -> Result<String> {
    let window = 30 * WHISPER_SAMPLE_RATE as usize;
    let mut probs_sum: Vec<f32> = Vec::new();
    for start in loudest_windows(samples, window, 2) {
        let end = (start + window).min(samples.len());
        state
            .pcm_to_mel(&samples[start..end], threads)
            .map_err(|e| anyhow!("language detection: {e}"))?;
        let (_, probs) = state
            .lang_detect(0, threads)
            .map_err(|e| anyhow!("language detection: {e}"))?;
        if probs_sum.is_empty() {
            probs_sum = probs;
        } else {
            probs_sum.iter_mut().zip(probs).for_each(|(a, b)| *a += b);
        }
    }
    Ok(pick_language(&probs_sum, |id| {
        whisper_rs::get_lang_str(id).map(str::to_string)
    }))
}

/// Choose from summed language probabilities (indexed by Whisper language id).
fn pick_language(probs: &[f32], name: impl Fn(i32) -> Option<String>) -> String {
    let mut best_any: Option<(String, f32)> = None;
    let mut best_pref: Option<(String, f32)> = None;
    for (id, &p) in probs.iter().enumerate() {
        let Some(code) = name(id as i32) else {
            continue;
        };
        if best_any.as_ref().map_or(true, |(_, b)| p > *b) {
            best_any = Some((code.clone(), p));
        }
        if PREFERRED_LANGUAGES.contains(&code.as_str())
            && best_pref.as_ref().map_or(true, |(_, b)| p > *b)
        {
            best_pref = Some((code, p));
        }
    }
    match (best_any, best_pref) {
        (Some((any, pa)), Some((pref, pp))) => {
            if any != pref && pa > 2.0 * pp {
                any
            } else {
                pref
            }
        }
        (Some((any, _)), None) => any,
        _ => "en".to_string(),
    }
}

/// Start offsets of the `count` loudest non-overlapping windows, in time order.
fn loudest_windows(samples: &[f32], window: usize, count: usize) -> Vec<usize> {
    if samples.len() <= window {
        return vec![0];
    }
    let step = window / 2;
    let mut candidates: Vec<(usize, f32)> = (0..=samples.len() - window)
        .step_by(step)
        .map(|start| {
            let energy = samples[start..start + window]
                .iter()
                .map(|s| s * s)
                .sum::<f32>();
            (start, energy)
        })
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut chosen: Vec<usize> = Vec::new();
    for (start, _) in candidates {
        if chosen.iter().all(|&c| c.abs_diff(start) >= window) {
            chosen.push(start);
            if chosen.len() == count {
                break;
            }
        }
    }
    chosen.sort_unstable();
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(id: i32) -> Option<String> {
        ["en", "de", "nl", "af"]
            .get(id as usize)
            .map(|s| s.to_string())
    }

    #[test]
    fn prefers_dutch_over_close_afrikaans() {
        assert_eq!(pick_language(&[0.05, 0.1, 0.35, 0.5], names), "nl");
    }

    #[test]
    fn other_language_must_win_clearly() {
        assert_eq!(pick_language(&[0.05, 0.85, 0.1, 0.0], names), "de");
    }

    #[test]
    fn loud_windows_skip_quiet_intro() {
        let rate = WHISPER_SAMPLE_RATE as usize;
        let mut s = vec![0.01f32; 60 * rate];
        s.extend(vec![0.5f32; 30 * rate]);
        s.extend(vec![0.01f32; 30 * rate]);
        s.extend(vec![0.4f32; 30 * rate]);
        let w = loudest_windows(&s, 30 * rate, 2);
        assert_eq!(w, vec![60 * rate, 120 * rate]);
    }
}

/// Joins tokens into words: a token starting with a space starts a new word.
/// Bytes are collected first because one character can span two tokens.
#[derive(Default)]
struct WordBuilder {
    words: Vec<(Vec<u8>, i64, i64)>,
}

impl WordBuilder {
    /// `at` and `end` are whisper.cpp centiseconds.
    fn push(&mut self, bytes: &[u8], at: i64, end: i64) {
        let starts_word = bytes.first() == Some(&b' ') || self.words.is_empty();
        if starts_word {
            self.words.push((bytes.to_vec(), at, end));
        } else if let Some(last) = self.words.last_mut() {
            last.0.extend_from_slice(bytes);
            last.2 = last.2.max(end);
        }
    }

    fn finish(self) -> Vec<Word> {
        self.words
            .into_iter()
            .filter_map(|(bytes, at, end)| {
                let text = String::from_utf8_lossy(&bytes).trim().to_string();
                (!text.is_empty()).then(|| Word {
                    start_ms: at.max(0) as u64 * 10,
                    end_ms: end.max(at).max(0) as u64 * 10,
                    text,
                })
            })
            .collect()
    }
}

/// The alignment-head preset for a standard ggml model file, from its name.
fn dtw_preset(path: &Path) -> Option<DtwModelPreset> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let name = name.strip_prefix("ggml-")?;
    let preset = if name.starts_with("large-v3-turbo") {
        DtwModelPreset::LargeV3Turbo
    } else if name.starts_with("large-v3") {
        DtwModelPreset::LargeV3
    } else if name.starts_with("large-v2") {
        DtwModelPreset::LargeV2
    } else if name.starts_with("medium.en") {
        DtwModelPreset::MediumEn
    } else if name.starts_with("medium") {
        DtwModelPreset::Medium
    } else if name.starts_with("small.en") {
        DtwModelPreset::SmallEn
    } else if name.starts_with("small") {
        DtwModelPreset::Small
    } else if name.starts_with("base.en") {
        DtwModelPreset::BaseEn
    } else if name.starts_with("base") {
        DtwModelPreset::Base
    } else if name.starts_with("tiny.en") {
        DtwModelPreset::TinyEn
    } else if name.starts_with("tiny") {
        DtwModelPreset::Tiny
    } else {
        return None;
    };
    Some(preset)
}
