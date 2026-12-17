//! Vocal isolation with an MDX-Net model (UVR "Kim Vocal 2", ONNX).
//!
//! Whisper was trained on speech, so a loud beat under heavily processed
//! vocals makes it lose the voice or invent text. Removing the instruments
//! first fixed exactly that on the test songs: the large model went from
//! "The New York Times" ×4 to the full chorus on an English track, and
//! filled in the missing verses on a Dutch one.
//!
//! The model works on spectrograms: 44.1 kHz stereo is cut into overlapping
//! chunks, each turned into a 7680-point STFT (first 3072 bins, 256 frames),
//! passed through the network, and turned back into audio.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::audio::{self, Decoded};

/// The model's sample rate.
pub const SAMPLE_RATE: u32 = 44_100;

const N_FFT: usize = 7680;
const HOP: usize = 1024;
const DIM_F: usize = 3072;
const DIM_T: usize = 256;
const N_BINS: usize = N_FFT / 2 + 1;
/// Samples per model call.
const CHUNK: usize = HOP * (DIM_T - 1);
/// Each chunk overlaps its neighbours by this much on both sides; only the
/// middle part is kept, which hides edge artefacts.
const TRIM: usize = N_FFT / 2;
const GEN: usize = CHUNK - 2 * TRIM;

pub struct Separator {
    session: Mutex<Session>,
    tf: Transforms,
    model_path: PathBuf,
    threads: usize,
    on_gpu: AtomicBool,
}

/// The STFT/ISTFT pair the model expects, kept apart from the model so it can be tested alone.
struct Transforms {
    stft: Arc<dyn RealToComplex<f32>>,
    istft: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
}

impl Separator {
    /// Load the ONNX model. `threads` = 0 picks a sensible default. With
    /// `use_gpu`, run on the graphics card where this build can (DirectML on
    /// Windows) and fall back to the CPU when that fails.
    pub fn load(model_path: &Path, threads: usize, use_gpu: bool) -> Result<Self> {
        if !model_path.is_file() {
            bail!("vocal isolation model not found: {}", model_path.display());
        }
        let threads = if threads > 0 {
            threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
        };
        let gpu_session = if use_gpu {
            gpu_session(model_path, threads)
        } else {
            None
        };
        let on_gpu = gpu_session.is_some();
        let session = match gpu_session {
            Some(s) => s,
            None => cpu_session(model_path, threads)?,
        };
        Ok(Separator {
            session: Mutex::new(session),
            tf: Transforms::new(),
            model_path: model_path.to_path_buf(),
            threads,
            on_gpu: AtomicBool::new(on_gpu),
        })
    }

    /// Whether isolation currently runs on the GPU.
    pub fn uses_gpu(&self) -> bool {
        self.on_gpu.load(Ordering::Relaxed)
    }

    /// Run the model on one chunk. If the GPU fails, switch to the CPU for good
    /// and try again, so a driver problem costs speed, not the song.
    fn run_chunk(&self, input: &[f32]) -> Result<Vec<f32>> {
        let mut session = self.session.lock().unwrap();
        match run_session(&mut session, input) {
            Ok(out) => Ok(out),
            Err(e) if self.on_gpu.load(Ordering::Relaxed) => {
                eprintln!("vocal isolation: GPU failed ({e}), continuing on the CPU");
                *session = cpu_session(&self.model_path, self.threads)?;
                self.on_gpu.store(false, Ordering::Relaxed);
                run_session(&mut session, input)
            }
            Err(e) => Err(e),
        }
    }

    /// Isolate the vocals of a decoded song and return them as Whisper input
    /// (16 kHz mono). `progress` gets 0.0–1.0.
    pub fn vocals_for_whisper(
        &self,
        song: &Decoded,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Vec<f32>> {
        let (left, right) = song.stereo_at(SAMPLE_RATE)?;
        let (vl, vr) = self.vocals(&left, &right, cancel, progress)?;
        let mono: Vec<f32> = vl.iter().zip(&vr).map(|(a, b)| (a + b) * 0.5).collect();
        audio::resample(&mono, SAMPLE_RATE, audio::WHISPER_SAMPLE_RATE)
    }

    /// Separate vocals from 44.1 kHz stereo.
    pub fn vocals(
        &self,
        left: &[f32],
        right: &[f32],
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f32),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = left.len().min(right.len());
        if n == 0 {
            bail!("no audio to separate");
        }
        let pad = GEN - n % GEN;
        let padded = |x: &[f32]| {
            let mut v = vec![0.0f32; TRIM];
            v.extend_from_slice(&x[..n]);
            v.resize(TRIM + n + pad + TRIM, 0.0);
            v
        };
        let (pl, pr) = (padded(left), padded(right));

        let chunks = (n + pad) / GEN;
        let mut out_l = Vec::with_capacity(n + pad);
        let mut out_r = Vec::with_capacity(n + pad);
        let mut input = vec![0.0f32; 4 * DIM_F * DIM_T];

        for c in 0..chunks {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let start = c * GEN;
            self.tf
                .spectrum_into(&pl[start..start + CHUNK], &mut input[..2 * DIM_F * DIM_T]);
            self.tf
                .spectrum_into(&pr[start..start + CHUNK], &mut input[2 * DIM_F * DIM_T..]);

            let output = self.run_chunk(&input)?;

            let half = 2 * DIM_F * DIM_T;
            out_l.extend_from_slice(&self.tf.audio_from(&output[..half])[TRIM..CHUNK - TRIM]);
            out_r.extend_from_slice(&self.tf.audio_from(&output[half..])[TRIM..CHUNK - TRIM]);
            progress((c + 1) as f32 / chunks as f32);
        }
        out_l.truncate(n);
        out_r.truncate(n);
        Ok((out_l, out_r))
    }
}

fn run_session(session: &mut Session, input: &[f32]) -> Result<Vec<f32>> {
    let tensor = TensorRef::from_array_view(([1usize, 4, DIM_F, DIM_T], input))
        .map_err(|e| anyhow!("separation input: {e}"))?;
    let outputs = session
        .run(ort::inputs![tensor])
        .map_err(|e| anyhow!("separation: {e}"))?;
    let (_, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("separation output: {e}"))?;
    Ok(data.to_vec())
}

/// ONNX Runtime allows one environment per process, and it can't be rebuilt
/// once dropped, so keep it for good: the separator is reloaded when the GPU
/// or CPU settings change.
fn environment() -> Result<&'static Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("tranza")
        .build()
        .map_err(|e| anyhow!("ONNX Runtime: {e}"))?;
    Ok(ENV.get_or_init(|| env))
}

fn cpu_session(model_path: &Path, threads: usize) -> Result<Session> {
    Session::builder(environment()?)
        .and_then(|b| b.with_intra_threads(threads).map_err(Into::into))
        .and_then(|mut b| b.commit_from_file(model_path))
        .map_err(|e| anyhow!("cannot load {}: {e}", model_path.display()))
}

/// A DirectML session on the default GPU, or `None` when there is none.
#[cfg(windows)]
fn gpu_session(model_path: &Path, threads: usize) -> Option<Session> {
    use ort::ep::DirectML;
    // DirectML needs sequential execution without memory patterns.
    let env = environment().ok()?;
    let result = Session::builder(env)
        .and_then(|b| b.with_intra_threads(threads).map_err(Into::into))
        .and_then(|b| b.with_memory_pattern(false).map_err(Into::into))
        .and_then(|b| b.with_parallel_execution(false).map_err(Into::into))
        .and_then(|b| {
            b.with_execution_providers([DirectML::default().build().error_on_failure()])
                .map_err(Into::into)
        })
        .and_then(|mut b| b.commit_from_file(model_path));
    match result {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("vocal isolation: no GPU ({e}), using the CPU");
            None
        }
    }
}

#[cfg(not(windows))]
fn gpu_session(_model_path: &Path, _threads: usize) -> Option<Session> {
    None
}

impl Transforms {
    fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        Transforms {
            stft: planner.plan_fft_forward(N_FFT),
            istft: planner.plan_fft_inverse(N_FFT),
            // Periodic Hann window, as torch.hann_window uses.
            window: (0..N_FFT)
                .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
                .collect(),
        }
    }

    /// STFT of one channel (centred, reflect-padded) into the model's layout:
    /// `[real | imag]`, each `DIM_F × DIM_T`, frequency-major.
    fn spectrum_into(&self, x: &[f32], dst: &mut [f32]) {
        let pad = N_FFT / 2;
        let len = x.len();
        let sample = |i: isize| -> f32 {
            // Reflect padding without repeating the edge sample (torch "reflect").
            let j = if i < 0 {
                (-i) as usize
            } else if i as usize >= len {
                2 * (len - 1) - i as usize
            } else {
                i as usize
            };
            x[j]
        };
        let mut frame = vec![0.0f32; N_FFT];
        let mut spec = vec![Complex32::default(); N_BINS];
        let (re, im) = dst.split_at_mut(DIM_F * DIM_T);
        for t in 0..DIM_T {
            let offset = (t * HOP) as isize - pad as isize;
            for (k, f) in frame.iter_mut().enumerate() {
                *f = sample(offset + k as isize) * self.window[k];
            }
            self.stft
                .process(&mut frame, &mut spec)
                .expect("fft sizes are fixed");
            for f in 0..DIM_F {
                re[f * DIM_T + t] = spec[f].re;
                im[f * DIM_T + t] = spec[f].im;
            }
        }
    }

    /// Inverse of [`spectrum_into`]: overlap-add the frames back into `CHUNK` samples.
    fn audio_from(&self, src: &[f32]) -> Vec<f32> {
        let (re, im) = src.split_at(DIM_F * DIM_T);
        let total = N_FFT + HOP * (DIM_T - 1);
        let mut acc = vec![0.0f32; total];
        let mut norm = vec![0.0f32; total];
        let mut spec = vec![Complex32::default(); N_BINS];
        let mut frame = vec![0.0f32; N_FFT];
        for t in 0..DIM_T {
            for (f, s) in spec.iter_mut().enumerate() {
                *s = if f < DIM_F {
                    Complex32::new(re[f * DIM_T + t], im[f * DIM_T + t])
                } else {
                    Complex32::default()
                };
            }
            // A real signal's DC and Nyquist bins are real.
            spec[0].im = 0.0;
            spec[N_BINS - 1].im = 0.0;
            self.istft
                .process(&mut spec, &mut frame)
                .expect("fft sizes are fixed");
            let at = t * HOP;
            for k in 0..N_FFT {
                let w = self.window[k];
                acc[at + k] += frame[k] / N_FFT as f32 * w;
                norm[at + k] += w * w;
            }
        }
        let pad = N_FFT / 2;
        (pad..pad + CHUNK)
            .map(|i| {
                if norm[i] > 1e-8 {
                    acc[i] / norm[i]
                } else {
                    0.0
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The STFT -> ISTFT round trip must give the input back, otherwise the
    /// model's output would be distorted before Whisper hears it.
    #[test]
    fn stft_round_trip() {
        let tf = Transforms::new();
        let x: Vec<f32> = (0..CHUNK)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5 + ((i as f32) * 0.0021).cos() * 0.2)
            .collect();
        let mut spec = vec![0.0f32; 2 * DIM_F * DIM_T];
        tf.spectrum_into(&x, &mut spec);
        let y = tf.audio_from(&spec);
        // Bins above DIM_F (> ~17.6 kHz) are dropped by design; these tones are far below.
        let err = x[TRIM..CHUNK - TRIM]
            .iter()
            .zip(&y[TRIM..CHUNK - TRIM])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 1e-3, "max error {err}");
    }
}
