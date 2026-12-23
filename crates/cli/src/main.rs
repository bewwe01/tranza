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
    /// Make a timed .lrc from songs whose lyrics you already have: in the
    /// song's tags, in a .txt/.lrc next to it, or given with --lyrics.
    Sync(SyncArgs),
    /// Turn .lrc or .txt lyrics files (or folders of them) into texts for
    /// Genius, <song>.genius.txt.
    Convert(ConvertArgs),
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
    /// Also write <song>.genius.txt, laid out for pasting into Genius.
    #[arg(long)]
    genius: bool,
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
    /// Skip vocal isolation (faster, less accurate on busy mixes, and much
    /// less exact .lrc times).
    #[arg(long)]
    no_isolate: bool,
    /// For .lrc: keep Whisper's rough line times instead of timing each line
    /// exactly from the vocals.
    #[arg(long)]
    no_align: bool,
    /// Show .lrc lines this many milliseconds early.
    #[arg(long, default_value_t = 0, value_name = "MS")]
    lead: u64,
    /// Prime Whisper with a short "song lyrics" prompt (experimental).
    #[arg(long)]
    prompt: bool,
    /// Print the lyrics to the terminal too.
    #[arg(long)]
    print: bool,
}

#[derive(clap::Args)]
struct ConvertArgs {
    /// Lyrics files or folders (folders are searched recursively; a song with
    /// both an .lrc and a .txt uses the .lrc).
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Write the texts here instead of next to each file.
    #[arg(short, long)]
    out_dir: Option<PathBuf>,
    /// Overwrite existing .genius.txt files.
    #[arg(long)]
    overwrite: bool,
    /// Print the texts to the terminal too.
    #[arg(long)]
    print: bool,
}

#[derive(clap::Args)]
struct SyncArgs {
    /// Audio files or folders (folders are searched recursively).
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// The lyrics as a text or .lrc file (only with a single song).
    #[arg(long, value_name = "FILE")]
    lyrics: Option<PathBuf>,
    /// Also write <song>.genius.txt, laid out for pasting into Genius.
    #[arg(long)]
    genius: bool,
    /// Write the .lrc here instead of next to each audio file.
    #[arg(short, long)]
    out_dir: Option<PathBuf>,
    /// Overwrite existing .lrc files.
    #[arg(long)]
    overwrite: bool,
    /// How much of the CPU to use: full, balanced (half) or light (a quarter).
    #[arg(long, default_value = "full")]
    cpu: CpuUsage,
    /// Exact number of CPU threads (overrides --cpu).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Don't use the graphics card.
    #[arg(long)]
    no_gpu: bool,
    /// The files are vocals already: don't isolate them. On a full mix this
    /// makes the times much less exact.
    #[arg(long)]
    no_isolate: bool,
    /// Show lines this many milliseconds early.
    #[arg(long, default_value_t = 0, value_name = "MS")]
    lead: u64,
    /// Print the .lrc to the terminal too.
    #[arg(long)]
    print: bool,
}

impl SyncArgs {
    fn thread_count(&self) -> usize {
        self.threads
            .filter(|&t| t > 0)
            .unwrap_or_else(|| self.cpu.threads())
    }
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
        Command::Sync(args) => sync(args),
        Command::Convert(args) => convert(args),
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

fn collect_inputs(inputs: &[PathBuf], wanted: fn(&Path) -> bool) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_dir() {
            walk(input, &mut files, wanted)?;
        } else if input.is_file() {
            files.push(input.clone());
        } else {
            bail!("not found: {}", input.display());
        }
    }
    Ok(files)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>, wanted: fn(&Path) -> bool) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            walk(&path, out, wanted)?;
        } else if wanted(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn transcribe(args: TranscribeArgs) -> Result<()> {
    let files = collect_inputs(&args.inputs, audio::is_supported)?;
    if files.is_empty() {
        bail!("no audio files found");
    }
    let mut formats = match args.format {
        OutFormat::Txt => vec![Format::Txt],
        OutFormat::Lrc => vec![Format::Lrc],
        OutFormat::Both => vec![Format::Txt, Format::Lrc],
    };
    if args.genius {
        formats.push(Format::Genius);
    }
    if let Some(dir) = &args.out_dir {
        std::fs::create_dir_all(dir)?;
    }

    let model_path = resolve_model(&args.model)?;
    let separator = load_separator(args.no_isolate, args.thread_count(), !args.no_gpu)?;
    let aligner = if formats.contains(&Format::Lrc) && !args.no_align {
        load_aligner(args.thread_count())?
    } else {
        None
    };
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
            aligner.as_ref(),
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
fn load_separator(no_isolate: bool, threads: usize, use_gpu: bool) -> Result<Option<Separator>> {
    if no_isolate {
        return Ok(None);
    }
    let path = download(&models::VOCALS)?;
    let sep = Separator::load(&path, threads, use_gpu)?;
    if sep.uses_gpu() {
        eprintln!("Vocal isolation runs on the GPU");
    }
    Ok(Some(sep))
}

#[cfg(not(feature = "separation"))]
fn load_separator(_: bool, _: usize, _: bool) -> Result<Option<Separator>> {
    Ok(None)
}

#[cfg(feature = "separation")]
type Aligner = tranza_core::align::Aligner;
#[cfg(not(feature = "separation"))]
enum Aligner {}

#[cfg(feature = "separation")]
fn load_aligner(threads: usize) -> Result<Option<Aligner>> {
    let path = download(&models::ALIGN)?;
    Ok(Some(Aligner::load(&path, threads)?))
}

#[cfg(not(feature = "separation"))]
fn load_aligner(_: usize) -> Result<Option<Aligner>> {
    Ok(None)
}

/// Exact line times from the vocals. `guided`: the lines' times are Whisper's
/// and close; otherwise they are known lyrics without times.
fn time_lines(
    aligner: &Aligner,
    samples: &[f32],
    lines: &mut [cleanup::Line],
    guided: bool,
    prefix: &str,
) -> Result<usize> {
    #[cfg(feature = "separation")]
    {
        let bar = ProgressBar::new(100).with_style(
            ProgressStyle::with_template("{msg} timing lines {bar:30} {pos}%").unwrap(),
        );
        bar.set_message(prefix.to_string());
        let never = AtomicBool::new(false);
        let em = aligner.emissions(samples, &never, &mut |p| {
            bar.set_position((p * 100.0) as u64)
        })?;
        bar.finish_and_clear();
        Ok(tranza_core::align::retime(&em, lines, guided))
    }
    #[cfg(not(feature = "separation"))]
    {
        let _ = (samples, lines, guided, prefix);
        match *aligner {}
    }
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

#[allow(clippy::too_many_arguments)]
fn transcribe_one(
    transcriber: &Transcriber,
    separator: Option<&Separator>,
    aligner: Option<&Aligner>,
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
    if let Some(dir) = std::env::var_os("TRANZA_DUMP_WORDS") {
        dump_words(Path::new(&dir), file, &transcript)?;
    }

    let lines = cleanup::tidy(&transcript);
    let mut timed = lines.clone();
    if let Some(aligner) = aligner {
        time_lines(aligner, &samples, &mut timed, true, prefix)?;
    }
    export::shift_earlier(&mut timed, args.lead);
    let info = SongInfo {
        title: song.title.clone(),
        artist: song.artist.clone(),
    };
    for (format, path) in targets {
        // Adding a format to a finished song must not undo edits to the others.
        if !args.overwrite && path.exists() {
            eprintln!("{prefix}: kept the existing {}", path.display());
            continue;
        }
        let lines = if *format == Format::Lrc {
            &timed
        } else {
            &lines
        };
        std::fs::write(
            path,
            export::render(lines, *format, &info, &transcript.language),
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

fn convert(args: ConvertArgs) -> Result<()> {
    use tranza_core::convert;
    let files = convert::one_per_song(collect_inputs(&args.inputs, convert::is_supported)?);
    if files.is_empty() {
        bail!("no .lrc or .txt files found");
    }
    if let Some(dir) = &args.out_dir {
        std::fs::create_dir_all(dir)?;
    }
    let mut failures = 0;
    for file in &files {
        let target = convert::output_path(file, args.out_dir.as_deref());
        if !args.overwrite && target.exists() {
            eprintln!("{} exists, skipping (use --overwrite)", target.display());
            continue;
        }
        let result = convert::file_to_genius(file).and_then(|text| {
            std::fs::write(&target, &text)
                .with_context(|| format!("cannot write {}", target.display()))?;
            Ok(text)
        });
        match result {
            Ok(text) => {
                eprintln!("{} → {}", file.display(), target.display());
                if args.print {
                    println!("{text}");
                }
            }
            Err(e) => {
                eprintln!("{}: {e:#}", file.display());
                failures += 1;
            }
        }
    }
    if failures > 0 {
        bail!("{failures} of {} files failed", files.len());
    }
    Ok(())
}

fn sync(args: SyncArgs) -> Result<()> {
    let files = collect_inputs(&args.inputs, audio::is_supported)?;
    if files.is_empty() {
        bail!("no audio files found");
    }
    let given = match &args.lyrics {
        Some(_) if files.len() > 1 => bail!("--lyrics works with one song at a time"),
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("cannot read {}", path.display()))?;
            let lines = tranza_core::lyrics::parse(&text);
            if lines.is_empty() {
                bail!("{} has no lyric lines", path.display());
            }
            Some(lines)
        }
        None => None,
    };
    if let Some(dir) = &args.out_dir {
        std::fs::create_dir_all(dir)?;
    }
    let use_gpu = !args.no_gpu;
    let separator = load_separator(args.no_isolate, args.thread_count(), use_gpu)?;
    let Some(aligner) = load_aligner(args.thread_count())? else {
        bail!("this build has no lyrics timing (built without ONNX Runtime)");
    };

    let mut failures = 0;
    for (i, file) in files.iter().enumerate() {
        let prefix = format!(
            "[{}/{}] {}",
            i + 1,
            files.len(),
            file.file_name().unwrap_or_default().to_string_lossy()
        );
        let target = export::output_path(file, args.out_dir.as_deref(), Format::Lrc);
        let genius = args
            .genius
            .then(|| export::output_path(file, args.out_dir.as_deref(), Format::Genius));
        if !args.overwrite && target.exists() && genius.as_ref().is_none_or(|g| g.exists()) {
            eprintln!(
                "{prefix}: {} exists, skipping (use --overwrite)",
                target.display()
            );
            continue;
        }
        let result = (|| -> Result<()> {
            let started = Instant::now();
            let song = audio::decode(file)?;
            let (mut lines, source) = match &given {
                Some(lines) => (
                    lines.clone(),
                    args.lyrics.clone().unwrap().display().to_string(),
                ),
                None => {
                    let (lines, source) = tranza_core::lyrics::find(
                        file,
                        song.lyrics.as_deref(),
                        args.out_dir.as_deref(),
                    )
                    .context("no lyrics found: not in the tags, and no .txt or .lrc with the same name (use --lyrics, or transcribe instead)")?;
                    (lines, source.describe())
                }
            };
            let samples = whisper_input(separator.as_ref(), &song, &prefix)?;
            let placed = time_lines(&aligner, &samples, &mut lines, false, &prefix)?;
            export::shift_earlier(&mut lines, args.lead);
            let info = SongInfo {
                title: song.title.clone(),
                artist: song.artist.clone(),
            };
            let lrc = export::to_lrc(&lines, &info, "");
            let mut outputs = vec![(&target, lrc.clone())];
            if let Some(path) = &genius {
                outputs.push((path, tranza_core::genius::render(&lines, &info, "", true)));
            }
            for (path, text) in outputs {
                if !args.overwrite && path.exists() {
                    eprintln!("{prefix}: kept the existing {}", path.display());
                    continue;
                }
                std::fs::write(path, text)
                    .with_context(|| format!("cannot write {}", path.display()))?;
            }
            eprintln!(
                "{prefix}: {placed} of {} lines timed from {source}, {:.0}s audio in {:.1}s → {}",
                lines.len(),
                song.duration_secs(),
                started.elapsed().as_secs_f64(),
                target.display()
            );
            if args.print {
                println!("{lrc}");
            }
            Ok(())
        })();
        if let Err(e) = result {
            eprintln!("{prefix}: {e:#}");
            failures += 1;
        }
    }
    if failures > 0 {
        bail!("{failures} of {} files failed", files.len());
    }
    Ok(())
}

/// Debugging aid (TRANZA_DUMP_WORDS=dir): the raw segments and word timings
/// as `<song>.words.tsv`, one word per line: segment, start ms, end ms, text.
fn dump_words(dir: &Path, file: &Path, transcript: &tranza_core::Transcript) -> Result<()> {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (i, seg) in transcript.segments.iter().enumerate() {
        writeln!(
            out,
            "#{i}\t{}\t{}\t{}",
            seg.start_ms,
            seg.end_ms,
            seg.text.trim()
        )?;
        for w in &seg.words {
            writeln!(out, "{i}\t{}\t{}\t{}", w.start_ms, w.end_ms, w.text)?;
        }
    }
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join(format!("{stem}.words.tsv")), out)?;
    Ok(())
}
