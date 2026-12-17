//! How much of the machine a transcription may use: CPU threads and the GPU.

use serde::{Deserialize, Serialize};

/// How many CPU cores to use. Fewer cores is slower but keeps the PC quiet
/// and usable. With a working GPU the CPU does little either way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CpuUsage {
    /// All cores (whisper.cpp gains little past 8 threads, so at most 8).
    #[default]
    Full,
    /// Half of that.
    Balanced,
    /// A quarter of that: quiet, but slow without a GPU.
    Light,
}

impl CpuUsage {
    /// Threads to use on this machine.
    pub fn threads(self) -> usize {
        self.threads_for(available_cores())
    }

    fn threads_for(self, cores: usize) -> usize {
        let full = cores.clamp(1, 8);
        match self {
            CpuUsage::Full => full,
            CpuUsage::Balanced => (full / 2).max(1),
            CpuUsage::Light => (full / 4).max(1),
        }
    }
}

impl std::str::FromStr for CpuUsage {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "full" | "max" => Ok(CpuUsage::Full),
            "balanced" | "half" => Ok(CpuUsage::Balanced),
            "light" | "quiet" | "low" => Ok(CpuUsage::Light),
            other => Err(format!(
                "unknown CPU usage '{other}' (full, balanced or light)"
            )),
        }
    }
}

fn available_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Whether this build can run Whisper on a GPU at all.
pub const GPU_BUILD: bool = cfg!(feature = "vulkan");

/// The graphics card Whisper would use, e.g. "NVIDIA GeForce RTX 3060".
/// `None` in a CPU-only build or when no usable GPU (Vulkan driver) is found.
pub fn gpu_name() -> Option<String> {
    #[cfg(feature = "vulkan")]
    {
        use std::ffi::CStr;
        use whisper_rs_sys as sys;
        // SAFETY: ggml's device registry is initialised on first use and lives
        // for the whole process; the returned strings are owned by it.
        unsafe {
            for i in 0..sys::ggml_backend_dev_count() {
                let dev = sys::ggml_backend_dev_get(i);
                if dev.is_null()
                    || sys::ggml_backend_dev_type(dev)
                        != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
                {
                    continue;
                }
                let desc = sys::ggml_backend_dev_description(dev);
                if !desc.is_null() {
                    return Some(CStr::from_ptr(desc).to_string_lossy().trim().to_string());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fewer_cores_never_reaches_zero() {
        assert_eq!(CpuUsage::Full.threads_for(16), 8);
        assert_eq!(CpuUsage::Balanced.threads_for(16), 4);
        assert_eq!(CpuUsage::Light.threads_for(16), 2);
        assert_eq!(CpuUsage::Full.threads_for(4), 4);
        assert_eq!(CpuUsage::Balanced.threads_for(4), 2);
        assert_eq!(CpuUsage::Light.threads_for(4), 1);
        assert_eq!(CpuUsage::Light.threads_for(1), 1);
    }

    #[test]
    fn parses_names() {
        assert_eq!("Quiet".parse::<CpuUsage>(), Ok(CpuUsage::Light));
        assert_eq!("balanced".parse::<CpuUsage>(), Ok(CpuUsage::Balanced));
        assert!("turbo".parse::<CpuUsage>().is_err());
    }
}
