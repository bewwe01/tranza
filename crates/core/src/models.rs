//! Whisper model catalog, storage location and download.
//!
//! Models are not bundled: the exe and the APK stay small and the user picks
//! a size that suits the device. All entries are *multilingual* (English and
//! Dutch both work); the English-only `.en` variants are left out on purpose.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};

const WHISPER_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/";
const UVR_URL: &str =
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/";
// facebook/wav2vec2-base-960h (Apache-2.0), as int8 ONNX by Xenova.
const ALIGN_URL: &str = "https://huggingface.co/Xenova/wav2vec2-base-960h/resolve/main/onnx/";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    /// Short id used on the command line and in settings.
    pub id: &'static str,
    pub file: &'static str,
    /// The file's name on the server, when it differs from `file`.
    pub remote: &'static str,
    /// Folder URL the file is downloaded from.
    pub base_url: &'static str,
    /// Approximate download size in MB (shown before downloading).
    pub size_mb: u32,
    pub description: &'static str,
}

pub const MODELS: &[ModelInfo] = &[
    ModelInfo {
        id: "tiny",
        base_url: WHISPER_URL,
        file: "ggml-tiny-q5_1.bin",
        remote: "",
        size_mb: 32,
        description: "Fastest, rough. Only for testing.",
    },
    ModelInfo {
        id: "base",
        base_url: WHISPER_URL,
        file: "ggml-base-q5_1.bin",
        remote: "",
        size_mb: 60,
        description: "Fast, weak on Dutch singing.",
    },
    ModelInfo {
        id: "small",
        base_url: WHISPER_URL,
        file: "ggml-small-q5_1.bin",
        remote: "",
        size_mb: 190,
        description: "Good balance. Default on phones.",
    },
    ModelInfo {
        id: "medium",
        base_url: WHISPER_URL,
        file: "ggml-medium-q5_0.bin",
        remote: "",
        size_mb: 540,
        description: "Accurate, slow on phones.",
    },
    ModelInfo {
        id: "large-v3-turbo",
        base_url: WHISPER_URL,
        file: "ggml-large-v3-turbo-q5_0.bin",
        remote: "",
        size_mb: 575,
        description: "Best accuracy for its speed. Default on desktop.",
    },
    ModelInfo {
        id: "large-v3-turbo-q8",
        base_url: WHISPER_URL,
        file: "ggml-large-v3-turbo-q8_0.bin",
        remote: "",
        size_mb: 875,
        description: "Slightly more accurate, larger.",
    },
];

/// The vocal isolation model (UVR MDX-Net "Kim Vocal 2"), used before Whisper.
pub const VOCALS: ModelInfo = ModelInfo {
    id: "vocals",
    file: "Kim_Vocal_2.onnx",
    remote: "",
    base_url: UVR_URL,
    size_mb: 67,
    description: "Vocal isolation (MDX-Net Kim Vocal 2).",
};

/// The lyrics aligner (wav2vec2 CTC), which times each line to the
/// hundredth of a second for .lrc output.
pub const ALIGN: ModelInfo = ModelInfo {
    id: "align",
    file: "wav2vec2-base-960h-int8.onnx",
    remote: "model_quantized.onnx",
    base_url: ALIGN_URL,
    size_mb: 95,
    description: "Lyrics timing for .lrc (wav2vec2).",
};

/// Default model for desktops.
pub const DEFAULT_DESKTOP: &str = "large-v3-turbo";
/// Default model for phones.
pub const DEFAULT_MOBILE: &str = "small";

pub fn find(id: &str) -> Option<&'static ModelInfo> {
    MODELS
        .iter()
        .chain([&VOCALS, &ALIGN])
        .find(|m| m.id.eq_ignore_ascii_case(id) || m.file.eq_ignore_ascii_case(id))
}

impl ModelInfo {
    pub fn url(&self) -> String {
        let remote = if self.remote.is_empty() {
            self.file
        } else {
            self.remote
        };
        format!("{}{}", self.base_url, remote)
    }

    pub fn path_in(&self, dir: &Path) -> PathBuf {
        dir.join(self.file)
    }

    pub fn is_installed(&self, dir: &Path) -> bool {
        fs::metadata(self.path_in(dir))
            .map(|m| m.len() > 1_000_000)
            .unwrap_or(false)
    }
}

/// Where models live on this machine.
///
/// 1. `TRANZA_MODELS` if set.
/// 2. A `models` folder next to the executable, if it exists. This is the
///    *portable* mode: copy the exe and its `models` folder to a USB stick.
/// 3. The per-user data folder (`%LOCALAPPDATA%\Tranza\models` on Windows).
///
/// The Android app passes its own app-data path instead of calling this.
pub fn default_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TRANZA_MODELS") {
        return PathBuf::from(dir);
    }
    if let Some(portable) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|d| d.join("models")))
    {
        if portable.is_dir() {
            return portable;
        }
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Tranza")
        .join("models")
}

/// Download progress: bytes done and total (if the server said).
pub type ProgressFn<'a> = dyn FnMut(u64, Option<u64>) + 'a;

/// Download `model` into `dir`, unless it is already there. Returns its path.
///
/// Writes to `<file>.part` first and renames on success, so a cancelled or
/// broken download never leaves a half-file that looks installed.
pub fn download(
    model: &ModelInfo,
    dir: &Path,
    cancel: &AtomicBool,
    progress: &mut ProgressFn,
) -> Result<PathBuf> {
    let dest = model.path_in(dir);
    if model.is_installed(dir) {
        return Ok(dest);
    }
    fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let mut part = dest.clone().into_os_string();
    part.push(".part");
    let part = PathBuf::from(part);

    let mut response = http_agent()
        .get(&model.url())
        .call()
        .map_err(|e| anyhow!("downloading {}: {e}", model.file))?;
    let total = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());

    let mut reader = response.body_mut().with_config().limit(u64::MAX).reader();
    let mut file =
        File::create(&part).with_context(|| format!("cannot write {}", part.display()))?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(file);
            let _ = fs::remove_file(&part);
            bail!("download cancelled");
        }
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("downloading {}", model.file))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        progress(done, total);
    }
    file.sync_all()?;
    drop(file);

    if let Some(total) = total {
        if done != total {
            let _ = fs::remove_file(&part);
            bail!(
                "download of {} was cut off ({done} of {total} bytes)",
                model.file
            );
        }
    }
    fs::rename(&part, &dest)?;
    Ok(dest)
}

/// Shared HTTP client: rustls with the `ring` provider and Mozilla roots,
/// which works the same on Windows and Android. Honours HTTPS_PROXY.
// `ring` instead of aws-lc-rs: it needs no CMake/NASM, which keeps the Windows
// and Android NDK builds simple. Its only drawback (no post-quantum key
// exchange) doesn't matter for downloading models and music.
#[allow(deprecated)]
pub fn http_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let tls = ureq::tls::TlsConfig::builder()
            .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .build();
        ureq::Agent::config_builder()
            .tls_config(tls)
            .timeout_connect(Some(Duration::from_secs(20)))
            .user_agent(concat!("tranza/", env!("CARGO_PKG_VERSION")))
            .build()
            .into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_multilingual_and_defaults_exist() {
        assert!(MODELS.iter().all(|m| !m.file.contains(".en")));
        assert!(find(DEFAULT_DESKTOP).is_some());
        assert!(find(DEFAULT_MOBILE).is_some());
        assert_eq!(find("SMALL").unwrap().file, "ggml-small-q5_1.bin");
    }
}
