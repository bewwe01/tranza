//! Decode any common audio file to the 16 kHz mono `f32` samples Whisper expects.

use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use rubato::{FftFixedIn, Resampler};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CodecRegistry, DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::{MetadataOptions, StandardTagKey};
use symphonia::core::probe::Hint;

/// Whisper's input sample rate.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// File extensions the decoder handles (used by file pickers and batch scans).
pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "mp3", "flac", "wav", "wave", "ogg", "oga", "opus", "m4a", "mp4", "aac", "alac", "aif", "aiff",
    "caf", "mka", "mkv", "webm",
];

/// Symphonia's codecs plus libopus (Symphonia has no Opus decoder of its own).
fn codecs() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_all::<symphonia_adapter_libopus::OpusDecoder>();
        registry
    })
}

/// Decoded audio, ready for Whisper, plus whatever tags the file carried.
#[derive(Debug, Clone, Default)]
pub struct Audio {
    /// 16 kHz mono samples in -1.0..=1.0.
    pub samples: Vec<f32>,
    pub title: Option<String>,
    pub artist: Option<String>,
    /// Unsynced lyrics from the tags, if the file has them.
    pub lyrics: Option<String>,
}

impl Audio {
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / WHISPER_SAMPLE_RATE as f64
    }
}

/// A song as decoded: left and right channel at the file's own rate (mono
/// files have both equal). Kept for vocal isolation, which needs stereo.
#[derive(Debug, Clone, Default)]
pub struct Decoded {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub sample_rate: u32,
    pub title: Option<String>,
    pub artist: Option<String>,
    /// Unsynced lyrics from the tags, if the file has them.
    pub lyrics: Option<String>,
}

impl Decoded {
    /// 16 kHz mono for Whisper.
    pub fn whisper_samples(&self) -> Result<Vec<f32>> {
        let mono: Vec<f32> = self
            .left
            .iter()
            .zip(&self.right)
            .map(|(l, r)| (l + r) * 0.5)
            .collect();
        resample(&mono, self.sample_rate, WHISPER_SAMPLE_RATE)
    }

    /// Both channels at `rate`.
    pub fn stereo_at(&self, rate: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((
            resample(&self.left, self.sample_rate, rate)?,
            resample(&self.right, self.sample_rate, rate)?,
        ))
    }

    pub fn duration_secs(&self) -> f64 {
        self.left.len() as f64 / self.sample_rate.max(1) as f64
    }

    /// Whisper input plus tags.
    pub fn into_audio(self) -> Result<Audio> {
        Ok(Audio {
            samples: self.whisper_samples()?,
            title: self.title,
            artist: self.artist,
            lyrics: self.lyrics,
        })
    }
}

pub fn is_supported(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| SUPPORTED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Decode `path` and convert it to 16 kHz mono.
pub fn load(path: &Path) -> Result<Audio> {
    decode(path)?.into_audio()
}

/// The tags of a song, without decoding its audio.
#[derive(Debug, Clone, Default)]
pub struct Tags {
    pub title: Option<String>,
    pub artist: Option<String>,
    /// Unsynced lyrics, if the file has them.
    pub lyrics: Option<String>,
}

impl Tags {
    fn read(&mut self, rev: &symphonia::core::meta::MetadataRevision) {
        for tag in rev.tags() {
            match tag.std_key {
                Some(StandardTagKey::TrackTitle) if self.title.is_none() => {
                    self.title = tag_text(&tag.value)
                }
                Some(StandardTagKey::Artist) if self.artist.is_none() => {
                    self.artist = tag_text(&tag.value)
                }
                _ if self.lyrics.is_none() && is_lyrics_tag(tag) => {
                    self.lyrics = tag_text(&tag.value)
                }
                _ => {}
            }
        }
    }
}

fn probe(path: &Path) -> Result<(Box<dyn symphonia::core::formats::FormatReader>, Tags)> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| anyhow!("{}: not a supported audio file ({e})", path.display()))?;

    // Tags can live in the container header (probe metadata) or the stream itself.
    let mut tags = Tags::default();
    if let Some(meta) = probed.metadata.get() {
        if let Some(rev) = meta.current() {
            tags.read(rev);
        }
    }
    let mut format = probed.format;
    if let Some(rev) = format.metadata().current() {
        tags.read(rev);
    }
    Ok((format, tags))
}

/// Read only the tags of `path` (fast: no decoding).
pub fn read_tags(path: &Path) -> Result<Tags> {
    probe(path).map(|(_, tags)| tags)
}

/// Decode `path`, keeping two channels at the original sample rate.
pub fn decode(path: &Path) -> Result<Decoded> {
    let (mut format, tags) = probe(path)?;
    let Tags {
        title,
        artist,
        lyrics,
    } = tags;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow!("{}: no audio track", path.display()))?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| anyhow!("{}: unknown sample rate", path.display()))?;

    let mut decoder = codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| anyhow!("{}: codec not supported ({e})", path.display()))?;

    let mut left: Vec<f32> = Vec::new();
    let mut right: Vec<f32> = Vec::new();
    let mut buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(anyhow!("{}: read error: {e}", path.display())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            // A corrupt frame in the middle of a song should not lose the whole song.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow!("{}: decode error: {e}", path.display())),
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let sb = match &mut buf {
            Some(b) if b.capacity() >= decoded.capacity() * channels => b,
            _ => buf.insert(SampleBuffer::new(decoded.capacity() as u64, spec)),
        };
        sb.copy_interleaved_ref(decoded);
        // First two channels; a mono file feeds both.
        for frame in sb.samples().chunks_exact(channels) {
            left.push(frame[0]);
            right.push(frame[if channels > 1 { 1 } else { 0 }]);
        }
    }

    if left.is_empty() {
        bail!("{}: no audio decoded", path.display());
    }

    Ok(Decoded {
        left,
        right,
        sample_rate,
        title,
        artist,
        lyrics,
    })
}

/// Unsynced lyrics: the standard key, or the raw names writers use for it
/// (ID3 `USLT`, Vorbis `LYRICS`/`UNSYNCEDLYRICS`, MP4 `©lyr`).
fn is_lyrics_tag(tag: &symphonia::core::meta::Tag) -> bool {
    if tag.std_key == Some(StandardTagKey::Lyrics) {
        return true;
    }
    let key = tag.key.to_uppercase();
    key == "USLT"
        || key.starts_with("USLT:")
        || key == "LYRICS"
        || key.starts_with("LYRICS-")
        || key == "UNSYNCEDLYRICS"
        || key == "UNSYNCED LYRICS"
        || key.ends_with("©LYR")
}

/// Tag text without the NUL padding some writers (e.g. WAV INFO chunks) leave.
fn tag_text(value: &symphonia::core::meta::Value) -> Option<String> {
    let text = value.to_string();
    let text = text.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    (!text.is_empty()).then(|| text.to_string())
}

/// Resample mono audio from `from` Hz to `to` Hz.
pub fn resample(input: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    if from == to {
        return Ok(input.to_vec());
    }
    const CHUNK: usize = 4096;
    let mut resampler = FftFixedIn::<f32>::new(from as usize, to as usize, CHUNK, 2, 1)
        .map_err(|e| anyhow!("resampler: {e}"))?;
    let delay = resampler.output_delay();
    let expected = (input.len() as u64 * to as u64 / from as u64) as usize;
    let mut out = Vec::with_capacity(expected + delay + CHUNK);

    let mut pos = 0;
    while pos + CHUNK <= input.len() {
        let res = resampler
            .process(&[&input[pos..pos + CHUNK]], None)
            .map_err(|e| anyhow!("resampler: {e}"))?;
        out.extend_from_slice(&res[0]);
        pos += CHUNK;
    }
    // The tail, then flush the filter's delay line with silence.
    // (An empty tail, when the length is a multiple of CHUNK, is an error.)
    if pos < input.len() {
        let res = resampler
            .process_partial(Some(&[&input[pos..]]), None)
            .map_err(|e| anyhow!("resampler: {e}"))?;
        out.extend_from_slice(&res[0]);
    }
    while out.len() < expected + delay {
        let res = resampler
            .process_partial::<&[f32]>(None, None)
            .map_err(|e| anyhow!("resampler: {e}"))?;
        if res[0].is_empty() {
            break;
        }
        out.extend_from_slice(&res[0]);
    }

    let end = (delay + expected).min(out.len());
    Ok(out[delay.min(end)..end].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    #[test]
    fn resample_takes_whole_chunks() {
        let out = resample(&vec![0.1; 4096 * 3], 48_000, 16_000).unwrap();
        assert_eq!(out.len(), 4096);
    }

    #[test]
    fn resample_keeps_length_and_pitch() {
        let input = sine(440.0, 44_100, 2.0);
        let out = resample(&input, 44_100, 16_000).unwrap();
        assert_eq!(out.len(), 32_000);
        // Count zero crossings: a 440 Hz tone has ~880 per second.
        let crossings = out
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        assert!(
            (1700..=1820).contains(&crossings),
            "crossings = {crossings}"
        );
    }

    #[test]
    fn extension_filter() {
        assert!(is_supported(Path::new("a/B.FLAC")));
        assert!(is_supported(Path::new("song.ogg")));
        assert!(!is_supported(Path::new("cover.jpg")));
    }
}
