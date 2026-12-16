//! whisper.cpp, tuned for sung lyrics.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};

use anyhow::{anyhow, bail, Result};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

use crate::audio::WHISPER_SAMPLE_RATE;
use crate::{Language, Segment, Transcript};

/// Languages auto-detect prefers. Dutch singing is often mistaken for
/// Afrikaans or German, and English with an accent for many things, so a
/// language outside this list must win clearly before it is used.
pub const PREFERRED_LANGUAGES: &[&str] = &["en", "nl"];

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
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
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
        let path = model_path.to_str().ok_or_else(|| anyhow!("model path is not valid UTF-8"))?;
        let ctx = WhisperContext::new_with_params(path, params)
            .map_err(|e| anyhow!("cannot load model {}: {e}", model_path.display()))?;
        if !ctx.is_multilingual() {
            bail!("{} is an English-only model; use a multilingual one for Dutch", model_path.display());
        }
        Ok(Transcriber { ctx })
    }

    /// Transcribe 16 kHz mono samples.
    pub fn transcribe(&self, samples: &[f32], opts: &Options) -> Result<Transcript> {
        if samples.len() < WHISPER_SAMPLE_RATE as usize / 2 {
            bail!("audio is too short to transcribe");
        }
        let threads = opts.thread_count();
        let mut state = self.ctx.create_state().map_err(|e| anyhow!("whisper state: {e}"))?;

        let language = match opts.language.code() {
            Some(code) => code.to_string(),
            None => detect_language(&mut state, samples, threads)?,
        };
        if opts.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }

        let strategy = if opts.beam_size > 1 {
            SamplingStrategy::BeamSearch { beam_size: opts.beam_size as i32, patience: -1.0 }
        } else {
            SamplingStrategy::Greedy { best_of: 2 }
        };
        let mut params = FullParams::new(strategy);
        params.set_n_threads(threads as i32);
        params.set_language(Some(&language));
        params.set_translate(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_special(false);
        params.set_print_timestamps(false);
        // Lyrics repeat; carrying context between windows makes Whisper loop.
        params.set_no_context(true);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        if opts.lyrics_prompt {
            params.set_initial_prompt(Language::lyrics_prompt(&language));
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
            params.set_progress_callback_safe(move |p: i32| progress(p));
        }

        let result = state.full(params, samples);
        if opts.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        result.map_err(|e| anyhow!("transcription failed: {e}"))?;

        let mut segments = Vec::new();
        for i in 0..state.full_n_segments() {
            let Some(seg) = state.get_segment(i) else { continue };
            let text = seg.to_str_lossy().map(|s| s.into_owned()).unwrap_or_default();
            // whisper.cpp timestamps are in centiseconds.
            segments.push(Segment {
                start_ms: seg.start_timestamp().max(0) as u64 * 10,
                end_ms: seg.end_timestamp().max(0) as u64 * 10,
                text,
            });
        }
        if let Some(p) = &opts.progress {
            p(100);
        }
        Ok(Transcript { language, segments })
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
        state.pcm_to_mel(&samples[start..end], threads).map_err(|e| anyhow!("language detection: {e}"))?;
        let (_, probs) = state.lang_detect(0, threads).map_err(|e| anyhow!("language detection: {e}"))?;
        if probs_sum.is_empty() {
            probs_sum = probs;
        } else {
            probs_sum.iter_mut().zip(probs).for_each(|(a, b)| *a += b);
        }
    }
    Ok(pick_language(&probs_sum, |id| whisper_rs::get_lang_str(id).map(str::to_string)))
}

/// Choose from summed language probabilities (indexed by Whisper language id).
fn pick_language(probs: &[f32], name: impl Fn(i32) -> Option<String>) -> String {
    let mut best_any: Option<(String, f32)> = None;
    let mut best_pref: Option<(String, f32)> = None;
    for (id, &p) in probs.iter().enumerate() {
        let Some(code) = name(id as i32) else { continue };
        if best_any.as_ref().map_or(true, |(_, b)| p > *b) {
            best_any = Some((code.clone(), p));
        }
        if PREFERRED_LANGUAGES.contains(&code.as_str()) && best_pref.as_ref().map_or(true, |(_, b)| p > *b) {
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
            let energy = samples[start..start + window].iter().map(|s| s * s).sum::<f32>();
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
        ["en", "de", "nl", "af"].get(id as usize).map(|s| s.to_string())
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
