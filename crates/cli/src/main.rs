//! `tranza`: transcribe song lyrics from audio files.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use indicatif::{ProgressBar, ProgressStyle};
use tranza_core::device::CpuUsage;
use tranza_core::export::{self, Format, SongInfo};
use tranza_core::transcribe::{Options, Transcriber};
use tranza_core::{audio, cleanup, models, Language};

#[derive(Parser)]
#[command(
    name = "tranza",
    version,
    about = "Transcribe song lyrics from audio files (English, Dutch and more)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Transcribe one or more audio files (or folders) to lyrics.
    Transcribe(TranscribeArgs),
    /// List or download Whisper models.
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },
}

#[derive(Subcommand)]
enum ModelAction {
    /// Show the available models and which are installed.
    List,
    /// Download a model (e.g. `small` or `large-v3-turbo`).
    Download { id: String },
}

#[derive(Clone, Copy, ValueEnum)]
enum OutFormat {
    Txt,
    Lrc,
    Both,
}

#[derive(clap::Args)]
struct TranscribeArgs {
    /// Audio files or folders (folders are searched recursively).
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Model id from `tranza models list`, or a path to a ggml .bin file.
    #[arg(short, long, default_value = models::DEFAULT_DESKTOP)]
    model: String,
    /// auto, en, nl, mixed (Dutch + English in one song), or any Whisper language code.
    #[arg(short, long, default_value = "auto")]
    language: Language,
    #[arg(short, long, value_enum, default_value = "txt")]
    format: OutFormat,
    /// Write output here instead of next to each audio file.
    #[arg(short, long)]
    out_dir: Option<PathBuf>,
    /// Overwrite existing lyric files.
    #[arg(long)]
    overwrite: bool,
    /// How much of the CPU to use: full, balanced (half) or light (a quarter).
    /// Lower is slower but keeps the PC quieter.
    #[arg(long, default_value = "full")]
    cpu: CpuUsage,
    /// Exact number of CPU threads (overrides --cpu).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Beam width; 1 is faster, 5 is more accurate.
    #[arg(long, default_value_t = 5)]
    beam: u32,
    /// Don't use the graphics card, even in a GPU build.
    #[arg(long)]
    no_gpu: bool,
    /// Skip vocal isolation (faster, less accurate on busy mixes).
    #[arg(long)]
    no_isolate: bool,
    /// Prime Whisper with a short "song lyrics" prompt (experimental).
    #[arg(long)]
    prompt: bool,
    /// Print the lyrics to the terminal too.
    #[arg(long)]
    print: bool,
}

fn threads_text(n: usize) -> String {
    format!("{n} thread{}", if n == 1 { "" } else { "s" })
}

impl TranscribeArgs {
    fn thread_count(&self) -> usize {
        self.threads
            .filter(|&t| t > 0)
            .unwrap_or_else(|| self.cpu.threads())
    }
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Models {
            action: ModelAction::List,
        } => list_models(),
        Command::Models {
            action: ModelAction::Download { id },
        } => {
            let model = models::find(&id)
                .with_context(|| format!("unknown model '{id}'; see `tranza models list`"))?;
            download(model).map(|_| ())
        }
        Command::Transcribe(args) => transcribe(args),
    }
}

fn list_models() -> Result<()> {
    let dir = models::default_dir();
    println!("Models folder: {}\n", dir.display());
    for m in models::MODELS {
        let mark = if m.is_installed(&dir) {
            "installed"
        } else {
            ""
        };
        println!(
            "  {:<18} {:>5} MB  {:<10} {}",
            m.id, m.size_mb, mark, m.description
        );
    }
    Ok(())
}

fn download(model: &models::ModelInfo) -> Result<PathBuf> {
    let dir = models::default_dir();
    if model.is_installed(&dir) {
        return Ok(model.path_in(&dir));
    }
    eprintln!(
        "Downloading {} (~{} MB) to {}",
        model.file,
        model.size_mb,
        dir.display()
    );
    let bar = ProgressBar::new(0).with_style(
        ProgressStyle::with_template("{bar:40} {bytes}/{total_bytes} {bytes_per_sec} eta {eta}")
            .unwrap(),
    );
    let cancel = AtomicBool::new(false);
    let path = models::download(model, &dir, &cancel, &mut |done, total| {
        if let Some(t) = total {
            bar.set_length(t);
        }
        bar.set_position(done);
    })?;
    bar.finish_and_clear();
    Ok(path)
}

fn resolve_model(spec: &str) -> Result<PathBuf> {
    let as_path = Path::new(spec);
    if as_path.is_file() {
        return Ok(as_path.to_path_buf());
    }
    let model = models::find(spec)
        .with_context(|| format!("unknown model '{spec}'; see `tranza models list`"))?;
    download(model)
}

fn collect_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_dir() {
            walk(input, &mut files)?;
        } else if input.is_file() {
            files.push(input.clone());
        } else {
            bail!("not found: {}", input.display());
        }
    }
    Ok(files)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            walk(&path, out)?;
        } else if audio::is_supported(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn transcribe(args: TranscribeArgs) -> Result<()> {
    let files = collect_inputs(&args.inputs)?;
    if files.is_empty() {
        bail!("no audio files found");
    }
    let formats: &[Format] = match args.format {
        OutFormat::Txt => &[Format::Txt],
        OutFormat::Lrc => &[Format::Lrc],
        OutFormat::Both => &[Format::Txt, Format::Lrc],
    };
    if let Some(dir) = &args.out_dir {
        std::fs::create_dir_all(dir)?;
    }

    let model_path = resolve_model(&args.model)?;
    let separator = load_separator(&args)?;
    eprintln!("Loading model {}", model_path.display());
    let use_gpu = !args.no_gpu;
    match tranza_core::device::gpu_name().filter(|_| use_gpu) {
        Some(gpu) => eprintln!("Whisper runs on the GPU: {gpu}"),
        None if use_gpu && tranza_core::device::GPU_BUILD => {
            eprintln!(
                "No usable GPU found; Whisper runs on the CPU ({})",
                threads_text(args.thread_count())
            )
        }
        None => eprintln!(
            "Whisper runs on the CPU ({})",
            threads_text(args.thread_count())
        ),
    }
    let transcriber = Transcriber::load(&model_path, use_gpu)?;

    let mut failures = 0;
    for (i, file) in files.iter().enumerate() {
        let prefix = format!(
            "[{}/{}] {}",
            i + 1,
            files.len(),
            file.file_name().unwrap_or_default().to_string_lossy()
        );
        let targets: Vec<(Format, PathBuf)> = formats
            .iter()
            .map(|&f| (f, export::output_path(file, args.out_dir.as_deref(), f)))
            .collect();
        if !args.overwrite && targets.iter().all(|(_, p)| p.exists()) {
            eprintln!("{prefix}: already done, skipping (use --overwrite)");
            continue;
        }
        if let Err(e) = transcribe_one(
            &transcriber,
            separator.as_ref(),
            file,
            &targets,
            &args,
            &prefix,
        ) {
            eprintln!("{prefix}: {e:#}");
            failures += 1;
        }
    }
    if failures > 0 {
        bail!("{failures} of {} files failed", files.len());
    }
    Ok(())
}

#[cfg(feature = "separation")]
type Separator = tranza_core::separate::Separator;
/// Stand-in so the signatures stay the same in builds without vocal isolation.
#[cfg(not(feature = "separation"))]
enum Separator {}

#[cfg(feature = "separation")]
fn load_separator(args: &TranscribeArgs) -> Result<Option<Separator>> {
    if args.no_isolate {
        return Ok(None);
    }
    let path = download(&models::VOCALS)?;
    let sep = Separator::load(&path, args.thread_count(), !args.no_gpu)?;
    if sep.uses_gpu() {
        eprintln!("Vocal isolation runs on the GPU");
    }
    Ok(Some(sep))
}

#[cfg(not(feature = "separation"))]
fn load_separator(_: &TranscribeArgs) -> Result<Option<Separator>> {
    Ok(None)
}

/// Whisper input for one song: isolated vocals if a separator is loaded.
fn whisper_input(
    separator: Option<&Separator>,
    song: &audio::Decoded,
    prefix: &str,
) -> Result<Vec<f32>> {
    match separator {
        #[cfg(feature = "separation")]
        Some(sep) => {
            let bar = ProgressBar::new(100).with_style(
                ProgressStyle::with_template("{msg} isolating vocals {bar:30} {pos}%").unwrap(),
            );
            bar.set_message(prefix.to_string());
            let never = AtomicBool::new(false);
            let samples = sep
                .vocals_for_whisper(song, &never, &mut |p| bar.set_position((p * 100.0) as u64))?;
            bar.finish_and_clear();
            Ok(samples)
        }
        #[cfg(not(feature = "separation"))]
        Some(never) => match *never {},
        None => song.whisper_samples(),
    }
}

fn transcribe_one(
    transcriber: &Transcriber,
    separator: Option<&Separator>,
    file: &Path,
    targets: &[(Format, PathBuf)],
    args: &TranscribeArgs,
    prefix: &str,
) -> Result<()> {
    let started = Instant::now();
    let song = audio::decode(file)?;
    let samples = whisper_input(separator, &song, prefix)?;

    let bar = ProgressBar::new(100)
        .with_style(ProgressStyle::with_template("{msg} {bar:30} {pos}%").unwrap());
    bar.set_message(prefix.to_string());
    let progress_bar = bar.clone();
    let opts = Options {
        language: args.language.clone(),
        threads: args.thread_count(),
        beam_size: args.beam,
        lyrics_prompt: args.prompt,
        progress: Some(Arc::new(move |p| {
            progress_bar.set_position(p.clamp(0, 100) as u64)
        })),
        ..Options::default()
    };
    let transcript = transcriber.transcribe(&samples, &opts)?;
    bar.finish_and_clear();

    let lines = cleanup::tidy(&transcript);
    let info = SongInfo {
        title: song.title.clone(),
        artist: song.artist.clone(),
    };
    for (format, path) in targets {
        std::fs::write(
            path,
            export::render(&lines, *format, &info, &transcript.language),
        )
        .with_context(|| format!("cannot write {}", path.display()))?;
    }
    eprintln!(
        "{prefix}: {} lines, language {}, {:.0}s audio in {:.1}s → {}",
        lines.len(),
        transcript.language,
        song.duration_secs(),
        started.elapsed().as_secs_f64(),
        targets[0].1.display()
    );
    if lines.is_empty() {
        eprintln!("{prefix}: no vocals recognised (instrumental?)");
    }
    if args.print {
        println!("{}", export::to_txt(&lines));
    }
    Ok(())
}
