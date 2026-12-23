//! Tranza app backend: the commands the UI calls, running the core pipeline
//! on a worker thread and reporting progress back as events.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, State};
use tranza_core::convert;
use tranza_core::device::{self, CpuUsage};
use tranza_core::export::{self, Format, SongInfo};
use tranza_core::subsonic::{self, Credentials, Server, Song};
use tranza_core::transcribe::{Options, Transcriber};
use tranza_core::{audio, cleanup, lyrics, models, Language};

// ---------------------------------------------------------------------------
// Settings

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub model: String,
    /// "auto", "en" or "nl".
    pub language: String,
    /// "txt", "lrc" or "both".
    pub format: String,
    /// Also save a text laid out for pasting into Genius.
    pub genius: bool,
    /// None: write lyrics next to each audio file.
    pub out_dir: Option<String>,
    pub overwrite: bool,
    /// Separate vocals from the music before transcribing.
    pub isolate: bool,
    /// Navidrome/Subsonic sign-in (salted token, never the password).
    pub server: Option<Credentials>,
    /// How many CPU cores to use.
    pub cpu: CpuUsage,
    /// Use the graphics card where this build can.
    pub gpu: bool,
    /// "transcribe" (lyrics from the audio), "sync" (time the user's own
    /// lyrics into an .lrc) or "convert" (lyrics files into Genius texts).
    pub mode: String,
    /// Show .lrc lines this many milliseconds early.
    pub lead_ms: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            model: if cfg!(mobile) {
                models::DEFAULT_MOBILE
            } else {
                models::DEFAULT_DESKTOP
            }
            .to_string(),
            language: "auto".into(),
            format: "txt".into(),
            genius: false,
            out_dir: None,
            overwrite: true,
            // Slow on phones without a fast NPU; the user can still turn it on.
            isolate: cfg!(feature = "separation") && !cfg!(mobile),
            server: None,
            cpu: CpuUsage::Full,
            gpu: true,
            mode: "transcribe".into(),
            lead_ms: 0,
        }
    }
}

impl Settings {
    fn syncing(&self) -> bool {
        self.mode == "sync"
    }

    fn formats(&self) -> Vec<Format> {
        let mut formats = match self.format.as_str() {
            _ if self.syncing() => vec![Format::Lrc],
            "lrc" => vec![Format::Lrc],
            "both" => vec![Format::Txt, Format::Lrc],
            _ => vec![Format::Txt],
        };
        if self.genius {
            formats.push(Format::Genius);
        }
        formats
    }
}

fn settings_path(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|d| d.join("settings.json"))
}

fn load_settings(app: &AppHandle) -> Settings {
    settings_path(app)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// State

struct Engine {
    model_path: PathBuf,
    gpu: bool,
    transcriber: Arc<Transcriber>,
}

#[cfg(feature = "separation")]
type Separator = tranza_core::separate::Separator;
#[cfg(feature = "separation")]
type Aligner = tranza_core::align::Aligner;

pub struct AppState {
    settings: Mutex<Settings>,
    engine: Mutex<Option<Engine>>,
    #[cfg(feature = "separation")]
    /// Keyed by (threads, gpu): both are fixed when the model loads.
    separator: Mutex<Option<((usize, bool), Arc<Separator>)>>,
    #[cfg(feature = "separation")]
    /// The lyrics timing model, keyed by its thread count.
    aligner: Mutex<Option<(usize, Arc<Aligner>)>>,
    cancel: Arc<AtomicBool>,
    busy: AtomicBool,
    models_dir: PathBuf,
}

fn models_dir(app: &AppHandle) -> PathBuf {
    if cfg!(mobile) {
        app.path()
            .app_data_dir()
            .map(|d| d.join("models"))
            .unwrap_or_else(|_| models::default_dir())
    } else {
        models::default_dir()
    }
}

// ---------------------------------------------------------------------------
// Payloads sent to the UI

#[derive(Serialize, Clone)]
struct ModelView {
    id: &'static str,
    size_mb: u32,
    description: &'static str,
    installed: bool,
}

#[derive(Serialize)]
struct Snapshot {
    settings: Settings,
    models: Vec<ModelView>,
    models_dir: String,
    busy: bool,
    extensions: &'static [&'static str],
    /// Whether this build includes vocal isolation.
    can_isolate: bool,
    /// Whether this build can time lyrics exactly (needs the same runtime).
    can_align: bool,
    /// Where lyrics of server songs go when no folder is chosen.
    server_out_dir: String,
    /// What can run on the graphics card in this build, and the card found.
    gpu: GpuInfo,
}

#[derive(Serialize, Clone)]
struct GpuInfo {
    /// Whisper can use a GPU (Vulkan build).
    whisper: bool,
    /// Vocal isolation can use a GPU (DirectML, Windows).
    isolation: bool,
    /// The card Whisper found, if any.
    name: Option<String>,
}

fn gpu_info() -> GpuInfo {
    // Looking for the card starts Vulkan, so do it once.
    static NAME: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    GpuInfo {
        whisper: device::GPU_BUILD,
        isolation: cfg!(all(windows, feature = "separation")),
        name: NAME.get_or_init(device::gpu_name).clone(),
    }
}

#[derive(Serialize, Clone, Default)]
struct JobEvent {
    index: usize,
    /// queued | loading | downloading | decoding | isolating | transcribing | timing | done | skipped | error | cancelled
    stage: &'static str,
    progress: i32,
    /// What the step is doing right now, e.g. "on the graphics card" or "12 of 31 MB".
    detail: Option<String>,
    /// Length of the song once it is decoded, for the overall time estimate.
    audio_seconds: Option<f64>,
    message: Option<String>,
    lyrics: Option<String>,
    /// The timed version, when an .lrc was made.
    lrc: Option<String>,
    /// The version laid out for Genius, when that was asked for.
    genius: Option<String>,
    language: Option<String>,
    outputs: Vec<String>,
    seconds: Option<f64>,
}

#[derive(Serialize, Clone)]
struct DownloadEvent {
    model: String,
    done: u64,
    total: Option<u64>,
}

// ---------------------------------------------------------------------------
// Commands

#[tauri::command]
fn get_state(state: State<AppState>) -> Snapshot {
    let settings = state.settings.lock().unwrap().clone();
    Snapshot {
        models: model_views(&state.models_dir),
        models_dir: state.models_dir.display().to_string(),
        busy: state.busy.load(Ordering::Relaxed),
        settings,
        extensions: audio::SUPPORTED_EXTENSIONS,
        can_isolate: cfg!(feature = "separation"),
        can_align: cfg!(feature = "separation"),
        server_out_dir: server_out_dir(None).display().to_string(),
        gpu: gpu_info(),
    }
}

fn model_views(dir: &Path) -> Vec<ModelView> {
    models::MODELS
        .iter()
        .map(|m| ModelView {
            id: m.id,
            size_mb: m.size_mb,
            description: m.description,
            installed: m.is_installed(dir),
        })
        .collect()
}

#[tauri::command]
fn save_settings(app: AppHandle, state: State<AppState>, settings: Settings) -> Result<(), String> {
    *state.settings.lock().unwrap() = settings.clone();
    if let Some(path) = settings_path(&app) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::write(&path, serde_json::to_string_pretty(&settings).unwrap())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Turn dropped or picked paths into a sorted list of audio files (folders are searched).
#[tauri::command]
fn expand_paths(paths: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for p in paths {
        collect(Path::new(&p), &mut out, 0, audio::is_supported);
    }
    out.into_iter().map(|p| p.display().to_string()).collect()
}

/// The same for the lyrics files of convert mode.
#[tauri::command]
fn expand_lyrics_paths(paths: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for p in paths {
        collect(Path::new(&p), &mut out, 0, convert::is_supported);
    }
    convert::one_per_song(out)
        .into_iter()
        .map(|p| p.display().to_string())
        .collect()
}

#[derive(Serialize)]
struct Converted {
    text: String,
    output: String,
}

/// Lay out one lyrics file for Genius and save it next to the file (or in the
/// chosen folder).
#[tauri::command]
async fn convert_lyrics(state: State<'_, AppState>, path: String) -> Result<Converted, String> {
    let out_dir = state
        .settings
        .lock()
        .unwrap()
        .out_dir
        .clone()
        .map(PathBuf::from);
    blocking(move || {
        let path = PathBuf::from(path);
        let text = convert::file_to_genius(&path)?;
        let output = convert::output_path(&path, out_dir.as_deref());
        if let Some(dir) = output.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&output, &text)
            .map_err(|e| anyhow::anyhow!("cannot write {}: {e}", output.display()))?;
        Ok(Converted {
            text,
            output: output.display().to_string(),
        })
    })
    .await
}

fn collect(path: &Path, out: &mut Vec<PathBuf>, depth: usize, wanted: fn(&Path) -> bool) {
    if path.is_dir() {
        if depth > 8 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(path) else {
            return;
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        entries.sort();
        for e in entries {
            collect(&e, out, depth + 1, wanted);
        }
    } else if wanted(path) && !out.iter().any(|p| p == path) {
        out.push(path.to_path_buf());
    }
}

/// Audio files passed on the command line ("Open with → Tranza", or dropped on the exe).
#[tauri::command]
fn initial_files() -> Vec<String> {
    expand_paths(
        std::env::args()
            .skip(1)
            .filter(|a| !a.starts_with('-'))
            .collect(),
    )
}

#[tauri::command]
fn cancel(state: State<AppState>) {
    state.cancel.store(true, Ordering::Relaxed);
}

#[tauri::command]
fn reveal(path: String) -> Result<(), String> {
    tauri_plugin_opener::reveal_item_in_dir(path).map_err(|e| e.to_string())
}

#[tauri::command]
async fn download_model(app: AppHandle, id: String) -> Result<(), String> {
    let state = app.state::<AppState>();
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("Busy with another job".into());
    }
    state.cancel.store(false, Ordering::Relaxed);
    let app2 = app.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let state = app2.state::<AppState>();
        ensure_model(&app2, &state, &id).map(|_| ())
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r.map_err(|e| format!("{e:#}")));
    state.busy.store(false, Ordering::SeqCst);
    result
}

/// One entry of the queue: a local file or a song on the server.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Item {
    File {
        path: String,
        /// Lyrics the user typed or pasted (sync mode).
        #[serde(default)]
        lyrics: Option<String>,
    },
    Server {
        song: Song,
        #[serde(default)]
        lyrics: Option<String>,
    },
}

impl Item {
    fn pasted_lyrics(&self) -> Option<&str> {
        match self {
            Item::File { lyrics, .. } | Item::Server { lyrics, .. } => {
                lyrics.as_deref().filter(|t| !t.trim().is_empty())
            }
        }
    }
}

#[derive(Serialize)]
struct FoundLyrics {
    text: String,
    /// Where they came from, in words.
    source: String,
}

/// Lyrics already there for a local song: in its tags or a .txt/.lrc next to
/// it (or in the chosen output folder). Shown so the user can check them.
#[tauri::command]
async fn find_lyrics(
    state: State<'_, AppState>,
    path: String,
) -> Result<Option<FoundLyrics>, String> {
    let out_dir = state
        .settings
        .lock()
        .unwrap()
        .out_dir
        .clone()
        .map(PathBuf::from);
    blocking(move || {
        let path = PathBuf::from(path);
        let tags = audio::read_tags(&path).unwrap_or_default();
        Ok(
            lyrics::find(&path, tags.lyrics.as_deref(), out_dir.as_deref()).map(
                |(lines, source)| FoundLyrics {
                    text: lyrics_text(&lines),
                    source: source.describe(),
                },
            ),
        )
    })
    .await
}

/// A lyrics file the user picked in the sync editor.
#[tauri::command]
fn read_lyrics_file(path: String) -> Result<String, String> {
    let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
    if meta.len() > 1_000_000 {
        return Err("That file is too large to be lyrics".into());
    }
    let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
    let text = convert::decode(&bytes);
    Ok(lyrics_text(&lyrics::parse(&text)))
}

/// Lines back to plain text, blank lines between stanzas.
fn lyrics_text(lines: &[cleanup::Line]) -> String {
    export::to_txt(lines)
}

/// Lyrics of server songs: the chosen folder, else Documents/Tranza Lyrics.
fn server_out_dir(chosen: Option<&Path>) -> PathBuf {
    if let Some(dir) = chosen {
        return dir.to_path_buf();
    }
    dirs::document_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Tranza Lyrics")
}

// --- Navidrome / Subsonic ---------------------------------------------------

#[derive(Serialize)]
struct ServerStatus {
    url: String,
    user: String,
    kind: Option<String>,
    version: Option<String>,
    /// See `Credentials::real_names`; `None` asks for a new sign-in.
    real_names: Option<bool>,
}

fn current_server(state: &AppState) -> Result<Server, String> {
    state
        .settings
        .lock()
        .unwrap()
        .server
        .clone()
        .map(Server::from_credentials)
        .ok_or_else(|| "Not signed in to a server".to_string())
}

/// Run blocking network work off the UI thread.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f)
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
fn server_status(state: State<AppState>) -> Option<ServerStatus> {
    let s = state.settings.lock().unwrap();
    s.server.as_ref().map(|c| ServerStatus {
        url: c.url.clone(),
        user: c.user.clone(),
        kind: None,
        version: None,
        real_names: c.real_names,
    })
}

#[tauri::command]
async fn server_connect(
    app: AppHandle,
    url: String,
    user: String,
    password: String,
) -> Result<ServerStatus, String> {
    let (server, info) = blocking(move || Server::connect(&url, &user, &password)).await?;
    let creds = server.credentials().clone();
    let state = app.state::<AppState>();
    let mut settings = state.settings.lock().unwrap().clone();
    settings.server = Some(creds.clone());
    save_settings(app.clone(), state.clone(), settings)?;
    Ok(ServerStatus {
        url: creds.url,
        user: creds.user,
        kind: Some(info.kind),
        version: info.version,
        real_names: creds.real_names,
    })
}

#[tauri::command]
fn server_disconnect(app: AppHandle, state: State<AppState>) -> Result<(), String> {
    let mut settings = state.settings.lock().unwrap().clone();
    settings.server = None;
    save_settings(app, state, settings)
}

#[tauri::command]
async fn server_artists(state: State<'_, AppState>) -> Result<Vec<subsonic::Artist>, String> {
    let server = current_server(&state)?;
    blocking(move || server.artists()).await
}

#[tauri::command]
async fn server_albums(
    state: State<'_, AppState>,
    artist: String,
) -> Result<Vec<subsonic::Album>, String> {
    let server = current_server(&state)?;
    blocking(move || server.artist_albums(&artist)).await
}

#[tauri::command]
async fn server_album_songs(
    state: State<'_, AppState>,
    album: String,
) -> Result<Vec<Song>, String> {
    let server = current_server(&state)?;
    blocking(move || server.album_songs(&album)).await
}

#[tauri::command]
async fn server_playlists(state: State<'_, AppState>) -> Result<Vec<subsonic::Playlist>, String> {
    let server = current_server(&state)?;
    blocking(move || server.playlists()).await
}

#[tauri::command]
async fn server_playlist_songs(
    state: State<'_, AppState>,
    playlist: String,
) -> Result<Vec<Song>, String> {
    let server = current_server(&state)?;
    blocking(move || server.playlist_songs(&playlist)).await
}

#[tauri::command]
async fn server_search(
    state: State<'_, AppState>,
    query: String,
) -> Result<subsonic::SearchResult, String> {
    let server = current_server(&state)?;
    blocking(move || server.search(&query)).await
}

/// Start transcribing `items`; progress arrives as `job` events, then `batch-done`.
#[tauri::command]
fn transcribe(app: AppHandle, state: State<AppState>, items: Vec<Item>) -> Result<(), String> {
    let files = items;
    if files.is_empty() {
        return Err("No files selected".into());
    }
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("Already transcribing".into());
    }
    state.cancel.store(false, Ordering::Relaxed);
    let settings = state.settings.lock().unwrap().clone();

    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        run_batch(&app, &state, &settings, &files);
        state.busy.store(false, Ordering::SeqCst);
        let _ = app.emit("batch-done", ());
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Work

fn ensure_model(app: &AppHandle, state: &AppState, id: &str) -> anyhow::Result<PathBuf> {
    let model = models::find(id).ok_or_else(|| anyhow::anyhow!("Unknown model '{id}'"))?;
    if model.is_installed(&state.models_dir) {
        return Ok(model.path_in(&state.models_dir));
    }
    let mut last_emit = Instant::now();
    let path = models::download(
        model,
        &state.models_dir,
        &state.cancel,
        &mut |done, total| {
            if last_emit.elapsed().as_millis() >= 150 || Some(done) == total {
                last_emit = Instant::now();
                let _ = app.emit(
                    "download",
                    DownloadEvent {
                        model: model.id.into(),
                        done,
                        total,
                    },
                );
            }
        },
    )?;
    let _ = app.emit("models-changed", model_views(&state.models_dir));
    Ok(path)
}

fn engine_for(
    app: &AppHandle,
    state: &AppState,
    settings: &Settings,
) -> anyhow::Result<Arc<Transcriber>> {
    let path = ensure_model(app, state, &settings.model)?;
    let gpu = settings.gpu && device::GPU_BUILD;
    let mut engine = state.engine.lock().unwrap();
    if let Some(e) = engine.as_ref() {
        if e.model_path == path && e.gpu == gpu {
            return Ok(e.transcriber.clone());
        }
    }
    // Free the old model before loading the next one; large ones are ~1 GB in memory.
    *engine = None;
    let transcriber = Arc::new(Transcriber::load(&path, gpu)?);
    *engine = Some(Engine {
        model_path: path,
        gpu,
        transcriber: transcriber.clone(),
    });
    Ok(transcriber)
}

#[cfg(feature = "separation")]
fn separator_for(
    app: &AppHandle,
    state: &AppState,
    settings: &Settings,
) -> anyhow::Result<Arc<Separator>> {
    let key = (settings.cpu.threads(), settings.gpu);
    let mut slot = state.separator.lock().unwrap();
    if let Some((k, sep)) = slot.as_ref() {
        if *k == key {
            return Ok(sep.clone());
        }
    }
    *slot = None;
    let path = ensure_model(app, state, models::VOCALS.id)?;
    let sep = Arc::new(Separator::load(&path, key.0, key.1)?);
    *slot = Some((key, sep.clone()));
    Ok(sep)
}

#[cfg(feature = "separation")]
fn aligner_for(
    app: &AppHandle,
    state: &AppState,
    settings: &Settings,
) -> anyhow::Result<Arc<Aligner>> {
    let key = settings.cpu.threads();
    let mut slot = state.aligner.lock().unwrap();
    if let Some((k, a)) = slot.as_ref() {
        if *k == key {
            return Ok(a.clone());
        }
    }
    *slot = None;
    let path = ensure_model(app, state, models::ALIGN.id)?;
    let aligner = Arc::new(Aligner::load(&path, key)?);
    *slot = Some((key, aligner.clone()));
    Ok(aligner)
}

/// Exact line times from the vocals ("timing" step). `guided`: the lines
/// are Whisper's, with rough times; otherwise known lyrics without times.
/// Returns how many lines the aligner placed; 0 in builds without it.
fn time_lines(
    app: &AppHandle,
    state: &AppState,
    settings: &Settings,
    samples: &[f32],
    lines: &mut [cleanup::Line],
    guided: bool,
    index: usize,
) -> anyhow::Result<usize> {
    #[cfg(feature = "separation")]
    {
        let aligner = aligner_for(app, state, settings)?;
        let detail = cpu_detail(settings);
        let mut last = -1;
        let em = aligner.emissions(samples, &state.cancel, &mut |p| {
            let pct = (p * 100.0) as i32;
            if pct != last {
                last = pct;
                let _ = app.emit(
                    "job",
                    JobEvent {
                        index,
                        stage: "timing",
                        progress: pct,
                        detail: Some(detail.clone()),
                        ..Default::default()
                    },
                );
            }
        })?;
        Ok(tranza_core::align::retime(&em, lines, guided))
    }
    #[cfg(not(feature = "separation"))]
    {
        let _ = (app, state, settings, samples, lines, guided, index);
        Ok(0)
    }
}

/// Whisper input for one song: isolated vocals when enabled, else the plain
/// mix. Making an .lrc always isolates: timing lines against the full mix is
/// far less exact.
fn whisper_input(
    app: &AppHandle,
    state: &AppState,
    settings: &Settings,
    song: &audio::Decoded,
    index: usize,
) -> anyhow::Result<Vec<f32>> {
    #[cfg(feature = "separation")]
    if settings.isolate || settings.formats().contains(&Format::Lrc) {
        let sep = separator_for(app, state, settings)?;
        let detail = if sep.uses_gpu() {
            "on the graphics card".to_string()
        } else {
            cpu_detail(settings)
        };
        let mut last = -1;
        return sep.vocals_for_whisper(song, &state.cancel, &mut |p| {
            let pct = (p * 100.0) as i32;
            if pct != last {
                last = pct;
                let _ = app.emit(
                    "job",
                    JobEvent {
                        index,
                        stage: "isolating",
                        progress: pct,
                        detail: Some(detail.clone()),
                        audio_seconds: Some(song.duration_secs()),
                        ..Default::default()
                    },
                );
            }
        });
    }
    let _ = (app, state, settings, index);
    song.whisper_samples()
}

fn cpu_detail(settings: &Settings) -> String {
    let n = settings.cpu.threads();
    format!("on {n} CPU core{}", if n == 1 { "" } else { "s" })
}

/// Where Whisper runs, for the progress line.
fn whisper_detail(settings: &Settings) -> String {
    match gpu_info()
        .name
        .filter(|_| settings.gpu && device::GPU_BUILD)
    {
        Some(name) => format!("on {name}"),
        None => cpu_detail(settings),
    }
}

fn megabytes(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e6)
}

fn run_batch(app: &AppHandle, state: &AppState, settings: &Settings, files: &[Item]) {
    let emit = |ev: JobEvent| {
        let _ = app.emit("job", ev);
    };
    let cancelled = || state.cancel.load(Ordering::Relaxed);

    let syncing = settings.syncing();
    if !syncing {
        emit(JobEvent {
            index: 0,
            stage: "loading",
            message: Some("Loading model…".into()),
            ..Default::default()
        });
    }
    let transcriber = match (!syncing)
        .then(|| engine_for(app, state, settings))
        .transpose()
    {
        Ok(t) => t,
        Err(e) => {
            let stage = if cancelled() { "cancelled" } else { "error" };
            for index in 0..files.len() {
                emit(JobEvent {
                    index,
                    stage,
                    message: Some(format!("{e:#}")),
                    ..Default::default()
                });
            }
            return;
        }
    };

    let language: Language = settings.language.parse().unwrap_or_default();
    let formats = settings.formats();
    let out_dir = settings.out_dir.as_ref().map(PathBuf::from);

    let download_dir = app
        .path()
        .app_cache_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("tranza"))
        .join("downloads");

    for (index, item) in files.iter().enumerate() {
        if cancelled() {
            emit(JobEvent {
                index,
                stage: "cancelled",
                ..Default::default()
            });
            continue;
        }
        let targets: Vec<(Format, PathBuf)> = match item {
            Item::File { path, .. } => formats
                .iter()
                .map(|&f| {
                    (
                        f,
                        export::output_path(Path::new(path), out_dir.as_deref(), f),
                    )
                })
                .collect(),
            Item::Server { song, .. } => {
                let dir = server_out_dir(out_dir.as_deref());
                formats
                    .iter()
                    .map(|&f| (f, song.lyrics_path(&dir, f.extension())))
                    .collect()
            }
        };
        if !settings.overwrite && targets.iter().all(|(_, p)| p.exists()) {
            let lyrics = std::fs::read_to_string(&targets[0].1).ok();
            let genius = targets
                .iter()
                .find(|(f, _)| *f == Format::Genius)
                .and_then(|(_, p)| std::fs::read_to_string(p).ok());
            emit(JobEvent {
                index,
                stage: "skipped",
                progress: 100,
                message: Some("Lyrics file already exists".into()),
                lyrics,
                genius,
                outputs: targets
                    .iter()
                    .map(|(_, p)| p.display().to_string())
                    .collect(),
                ..Default::default()
            });
            continue;
        }

        let started = Instant::now();
        // Server songs are downloaded to the cache and removed afterwards.
        let mut temp_file: Option<PathBuf> = None;
        let result = (|| -> anyhow::Result<JobEvent> {
            let (path, tags) = match item {
                Item::File { path, .. } => (PathBuf::from(path), None),
                Item::Server { song, .. } => {
                    let creds = settings
                        .server
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("Not signed in to a server"))?;
                    let server = Server::from_credentials(creds);
                    let mut last = -1;
                    let downloaded = server.download(
                        song,
                        &download_dir,
                        &state.cancel,
                        &mut |done, total| {
                            let pct = total.map(|t| (done * 100 / t.max(1)) as i32).unwrap_or(0);
                            // Without a size, report every ~half megabyte instead.
                            let tick = if total.is_some() {
                                pct
                            } else {
                                (done / 500_000) as i32
                            };
                            if tick != last {
                                last = tick;
                                let detail = match total {
                                    Some(t) => {
                                        format!("{} of {} MB", megabytes(done), megabytes(t))
                                    }
                                    None => format!("{} MB", megabytes(done)),
                                };
                                emit(JobEvent {
                                    index,
                                    stage: "downloading",
                                    progress: pct,
                                    detail: Some(detail),
                                    ..Default::default()
                                });
                            }
                        },
                    )?;
                    temp_file = Some(downloaded.clone());
                    let tags = SongInfo {
                        title: Some(song.title.clone()),
                        artist: Some(song.artist.clone()),
                    };
                    (downloaded, Some(tags))
                }
            };
            emit(JobEvent {
                index,
                stage: "decoding",
                ..Default::default()
            });
            let song = audio::decode(&path)?;
            let info = tags.unwrap_or(SongInfo {
                title: song.title.clone(),
                artist: song.artist.clone(),
            });
            let write = |out: &Path, text: &str| -> anyhow::Result<()> {
                if let Some(dir) = out.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(out, text)?;
                Ok(())
            };

            let Some(transcriber) = transcriber.as_ref() else {
                // Sync: the user's lyrics, timed from the vocals.
                let (mut lines, source) = match item.pasted_lyrics() {
                    Some(text) => (lyrics::parse(text), "pasted lyrics".to_string()),
                    None => {
                        let local = match item {
                            Item::File { path, .. } => Some(PathBuf::from(path)),
                            Item::Server { .. } => None,
                        };
                        let found = match &local {
                            Some(p) => lyrics::find(p, song.lyrics.as_deref(), out_dir.as_deref()),
                            None => song
                                .lyrics
                                .as_deref()
                                .map(lyrics::parse)
                                .filter(|l| !l.is_empty())
                                .map(|l| (l, lyrics::Source::Embedded)),
                        };
                        let (lines, source) = found.ok_or_else(|| {
                            anyhow::anyhow!(
                                "No lyrics found for this song: select it and paste them, or switch to Transcribe"
                            )
                        })?;
                        (lines, source.describe())
                    }
                };
                if lines.is_empty() {
                    anyhow::bail!("The lyrics are empty");
                }
                let samples = whisper_input(app, state, settings, &song, index)?;
                emit(JobEvent {
                    index,
                    stage: "timing",
                    audio_seconds: Some(song.duration_secs()),
                    ..Default::default()
                });
                let placed = time_lines(app, state, settings, &samples, &mut lines, false, index)?;
                export::shift_earlier(&mut lines, settings.lead_ms);
                let lrc = export::to_lrc(&lines, &info, "");
                let mut genius = None;
                for (format, out) in &targets {
                    if *format == Format::Genius {
                        let text = tranza_core::genius::render(&lines, &info, "", true);
                        write(out, &text)?;
                        genius = Some(text);
                    } else {
                        write(out, &lrc)?;
                    }
                }
                return Ok(JobEvent {
                    index,
                    stage: "done",
                    progress: 100,
                    lyrics: Some(export::to_txt(&lines)),
                    lrc: Some(lrc),
                    genius,
                    outputs: targets
                        .iter()
                        .map(|(_, p)| p.display().to_string())
                        .collect(),
                    message: Some(format!(
                        "{placed} of {} lines timed, from {source}",
                        lines.len()
                    )),
                    seconds: Some(started.elapsed().as_secs_f64()),
                    audio_seconds: Some(song.duration_secs()),
                    ..Default::default()
                });
            };

            let samples = whisper_input(app, state, settings, &song, index)?;
            let detail = whisper_detail(settings);
            emit(JobEvent {
                index,
                stage: "transcribing",
                detail: Some(detail.clone()),
                audio_seconds: Some(song.duration_secs()),
                ..Default::default()
            });
            let app2 = app.clone();
            let opts = Options {
                language: language.clone(),
                threads: settings.cpu.threads(),
                beam_size: if cfg!(mobile) { 1 } else { 5 },
                cancel: state.cancel.clone(),
                progress: Some(Arc::new(move |p| {
                    let _ = app2.emit(
                        "job",
                        JobEvent {
                            index,
                            stage: "transcribing",
                            progress: p,
                            detail: Some(detail.clone()),
                            ..Default::default()
                        },
                    );
                })),
                ..Options::default()
            };
            let transcript = transcriber.transcribe(&samples, &opts)?;
            let lines = cleanup::tidy(&transcript);
            let wants_lrc = targets.iter().any(|(f, _)| *f == Format::Lrc);
            let mut timed = lines.clone();
            if wants_lrc && !lines.is_empty() {
                emit(JobEvent {
                    index,
                    stage: "timing",
                    audio_seconds: Some(song.duration_secs()),
                    ..Default::default()
                });
                time_lines(app, state, settings, &samples, &mut timed, true, index)?;
            }
            export::shift_earlier(&mut timed, settings.lead_ms);
            let mut lrc = None;
            let mut genius = None;
            for (format, out) in &targets {
                let text = match format {
                    Format::Lrc => export::to_lrc(&timed, &info, &transcript.language),
                    Format::Txt | Format::Genius => {
                        export::render(&lines, *format, &info, &transcript.language)
                    }
                };
                write(out, &text)?;
                match format {
                    Format::Lrc => lrc = Some(text),
                    Format::Genius => genius = Some(text),
                    Format::Txt => {}
                }
            }
            Ok(JobEvent {
                index,
                stage: "done",
                progress: 100,
                lyrics: Some(export::to_txt(&lines)),
                lrc,
                genius,
                language: Some(transcript.language),
                outputs: targets
                    .iter()
                    .map(|(_, p)| p.display().to_string())
                    .collect(),
                message: lines.is_empty().then(|| "No vocals recognised".to_string()),
                seconds: Some(started.elapsed().as_secs_f64()),
                detail: None,
                audio_seconds: Some(song.duration_secs()),
            })
        })();

        if let Some(tmp) = temp_file {
            let _ = std::fs::remove_file(tmp);
        }
        match result {
            Ok(ev) => emit(ev),
            Err(_) if cancelled() => emit(JobEvent {
                index,
                stage: "cancelled",
                ..Default::default()
            }),
            Err(e) => emit(JobEvent {
                index,
                stage: "error",
                message: Some(format!("{e:#}")),
                ..Default::default()
            }),
        }
    }
}

// ---------------------------------------------------------------------------

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let handle = app.handle().clone();
            app.manage(AppState {
                settings: Mutex::new(load_settings(&handle)),
                engine: Mutex::new(None),
                #[cfg(feature = "separation")]
                separator: Mutex::new(None),
                #[cfg(feature = "separation")]
                aligner: Mutex::new(None),
                cancel: Arc::new(AtomicBool::new(false)),
                busy: AtomicBool::new(false),
                models_dir: models_dir(&handle),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_state,
            save_settings,
            expand_paths,
            expand_lyrics_paths,
            convert_lyrics,
            initial_files,
            cancel,
            server_status,
            server_connect,
            server_disconnect,
            server_artists,
            server_albums,
            server_album_songs,
            server_playlists,
            server_playlist_songs,
            server_search,
            reveal,
            download_model,
            find_lyrics,
            read_lyrics_file,
            transcribe
        ])
        .run(tauri::generate_context!())
        .expect("error while running Tranza");
}
