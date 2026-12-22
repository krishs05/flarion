//! CPU backend selection.
//!
//! llama.cpp's CPU kernels are compiled for fixed instruction sets. A plain
//! build targets AVX2, which halves long-prompt speed on CPUs with AVX-512 or
//! AMX. The `cpu-dispatch` feature ships one module per level and loads the
//! best match; plain builds only point out what they are missing.

/// Load the CPU (and GPU) backend modules that sit next to the executable.
#[cfg(feature = "cpu-dispatch")]
pub(super) fn load_backends() -> Result<(), String> {
    use llama_cpp_2::llama_backend::{load_backends, load_backends_from_path};
    use llama_cpp_2::list_llama_ggml_backend_devices as devices;

    let exe = std::env::current_exe().map_err(|e| format!("cannot locate executable: {e}"))?;
    // Test binaries live one level below the modules, in `deps/`.
    for dir in exe.ancestors().skip(1).take(2) {
        load_backends_from_path(dir);
        if !devices().is_empty() {
            tracing::info!(dir = %dir.display(), "loaded CPU backend modules");
            return Ok(());
        }
    }
    load_backends();
    if devices().is_empty() {
        return Err(format!(
            "no ggml backend modules found next to {}; copy the libggml-* files from the build output there",
            exe.display()
        ));
    }
    Ok(())
}

#[cfg(not(feature = "cpu-dispatch"))]
pub(super) fn load_backends() -> Result<(), String> {
    let missing = missing_features();
    if !missing.is_empty() {
        tracing::warn!(
            unused = missing.join(", "),
            "this build does not use all instructions of this CPU; long prompts run slower than they could. Rebuild with `--features cpu-dispatch`"
        );
    }
    Ok(())
}

/// Instruction sets the CPU has and this build was not compiled for.
#[cfg(all(not(feature = "cpu-dispatch"), target_arch = "x86_64"))]
fn missing_features() -> Vec<&'static str> {
    let mut out = Vec::new();
    if std::is_x86_feature_detected!("avx512f") && !cfg!(target_feature = "avx512f") {
        out.push("AVX-512");
    }
    if std::is_x86_feature_detected!("avx512vnni") && !cfg!(target_feature = "avx512vnni") {
        out.push("AVX-512 VNNI");
    }
    out
}

#[cfg(all(not(feature = "cpu-dispatch"), not(target_arch = "x86_64")))]
fn missing_features() -> Vec<&'static str> {
    Vec::new()
}
