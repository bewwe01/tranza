//! Shared ONNX Runtime setup for vocal isolation and lyrics alignment.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, Result};
use ort::environment::Environment;
use ort::session::Session;

/// ONNX Runtime allows one environment per process, and it can't be rebuilt
/// once dropped, so keep it for good: the separator is reloaded when the GPU
/// or CPU settings change.
pub(crate) fn environment() -> Result<&'static Environment> {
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

pub(crate) fn cpu_session(model_path: &Path, threads: usize) -> Result<Session> {
    Session::builder(environment()?)
        .and_then(|b| b.with_intra_threads(threads).map_err(Into::into))
        .and_then(|mut b| b.commit_from_file(model_path))
        .map_err(|e| anyhow!("cannot load {}: {e}", model_path.display()))
}

/// A DirectML session on the default GPU, or `None` when there is none.
#[cfg(windows)]
pub(crate) fn gpu_session(model_path: &Path, threads: usize) -> Option<Session> {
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
            eprintln!("no GPU ({e}), using the CPU");
            None
        }
    }
}

#[cfg(not(windows))]
pub(crate) fn gpu_session(_model_path: &Path, _threads: usize) -> Option<Session> {
    None
}
