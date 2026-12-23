//! Tranza core: turn an audio file into song lyrics.
//!
//! Pipeline: [`audio::load`] (any common format → 16 kHz mono f32) →
//! [`transcribe::Transcriber`] (whisper.cpp) → [`cleanup::tidy`] (drop the
//! usual Whisper hallucinations, group lines into stanzas) → [`export`]
//! (`.txt` or `.lrc`).
//!
//! Everything here is platform-neutral: the CLI, the desktop app and the
//! Android app all call the same functions.

#[cfg(feature = "separation")]
pub mod align;
pub mod audio;
pub mod cleanup;
pub mod convert;
pub mod device;
pub mod export;
pub mod genius;
pub mod language;
pub mod lyrics;
pub mod mixed;
pub mod models;
#[cfg(feature = "separation")]
mod onnx;
#[cfg(feature = "separation")]
pub mod separate;
pub mod subsonic;
#[cfg(feature = "whisper")]
pub mod transcribe;

pub use language::Language;

/// One stretch of the transcript, with timings in milliseconds from the start.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    /// The segment's words with their own timings, when the model gave them.
    /// Lines that start inside a segment take their time from these.
    pub words: Vec<Word>,
}

/// One word and when it is sung.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Word {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

/// The result of transcribing one song.
#[derive(Debug, Clone, Default)]
pub struct Transcript {
    /// ISO 639-1 code Whisper transcribed in, e.g. `en` or `nl`.
    pub language: String,
    pub segments: Vec<Segment>,
}
