//! `cargo run --example vocals --features ort-dynamic -- song.flac out.wav`:
//! write the isolated vocals exactly as Whisper gets them (16 kHz mono WAV).
//! Handy for timing experiments: isolate once, transcribe many times.
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicBool;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        anyhow::bail!("usage: vocals <song> <out.wav>");
    };
    let model = tranza_core::models::default_dir().join(tranza_core::models::VOCALS.file);
    let sep = tranza_core::separate::Separator::load(&model, 0, true)?;
    let song = tranza_core::audio::decode(Path::new(input))?;
    let samples = sep.vocals_for_whisper(&song, &AtomicBool::new(false), &mut |_| {})?;

    let data: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect();
    let mut f = std::fs::File::create(output)?;
    let rate = tranza_core::audio::WHISPER_SAMPLE_RATE;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data.len() as u32).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&rate.to_le_bytes())?;
    f.write_all(&(rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&(data.len() as u32).to_le_bytes())?;
    f.write_all(&data)?;
    println!(
        "{output}: {:.1} s of vocals",
        samples.len() as f64 / rate as f64
    );
    Ok(())
}
