//! Packaging for the `cpu-dispatch` feature: puts the per-CPU backend modules
//! next to the executable and lets it find its shared libraries there.

use std::path::{Path, PathBuf};
use std::{env, fs};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_CPU_DISPATCH").is_none() {
        return;
    }

    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path"),
        Ok("windows") => {} // DLLs next to the executable are found by default.
        _ => println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN"),
    }

    let modules = PathBuf::from(
        env::var_os("DEP_LLAMA_BACKENDS_DIR").expect("llama-cpp-sys-2 exports its backends dir"),
    );
    // OUT_DIR is <target>/<profile>/build/<pkg>-<hash>/out, and since Rust 1.100
    // <target>/<profile>/build/<pkg>/<hash>/out.
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let bin_dir = out
        .ancestors()
        .find(|dir| dir.ends_with("build"))
        .and_then(Path::parent)
        .expect("OUT_DIR has a profile dir");
    copy_libraries(&modules, bin_dir);
    // The bindings place only `libllama.so -> libllama.so.0` here, without the
    // `.so.0` files the executable is linked against.
    // CMake installs to `lib64` on some distributions.
    let install_dir = modules.parent().expect("the backends dir has a parent");
    let mut found = false;
    for lib in ["lib", "lib64"].map(|d| install_dir.join(d)) {
        if lib.is_dir() {
            copy_libraries(&lib, bin_dir);
            found = true;
        }
    }
    assert!(found, "no lib or lib64 in {}", install_dir.display());
    warn_if_unpatched(&modules);
}

/// llama.cpp from before the AMX patch stays in the target directory, because
/// nothing tells cargo to build it again. Only a warning: outside this
/// repository cargo does not read `.cargo/config.toml`, and that has to build.
fn warn_if_unpatched(modules: &Path) {
    println!("cargo:rerun-if-env-changed=GGML_FLARION_PATCH");
    let target = |key| env::var(key).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "linux" || target("CARGO_CFG_TARGET_ARCH") != "x86_64" {
        return;
    }
    // The text in patches/llama.cpp/mmq.cpp, with its final NUL so that patch 1
    // is not found in patch 10. Outside the repository any number will do.
    let marker = match env::var("GGML_FLARION_PATCH") {
        Ok(number) => format!("flarion-amx-patch-{number}\0"),
        Err(_) => "flarion-amx-patch-".to_owned(),
    };
    let patched = fs::read(modules.join("libggml-cpu-sapphirerapids.so"))
        .is_ok_and(|module| module.windows(marker.len()).any(|w| w == marker.as_bytes()));
    if !patched {
        println!(
            "cargo:warning=AMX patch missing or outdated; run cargo clean -p llama-cpp-sys-2 \
             (add --release for release builds) and build again from the repository"
        );
    }
}

/// Copy modules and the libraries' run-time names (`libllama.so.0`).
fn copy_libraries(from: &Path, to: &Path) {
    for entry in fs::read_dir(from).expect("read library dir") {
        let src = entry.expect("read library entry").path();
        let name = src
            .file_name()
            .and_then(|n| n.to_str())
            .expect("library name is UTF-8");
        let is_link = src.is_symlink();
        let bare = name.ends_with(".so"); // link-time name, placed by the bindings
        let wanted = if is_link {
            !bare
        } else {
            name.contains("ggml-") && (bare || name.ends_with(".dll"))
        };
        if wanted {
            copy_if_changed(&src, &to.join(name));
        }
    }
}

fn copy_if_changed(src: &Path, dst: &Path) {
    let stamp = |p: &Path| fs::metadata(p).ok().map(|m| (m.len(), m.modified().ok()));
    if let (Some((a, at)), Some((b, bt))) = (stamp(src), stamp(dst))
        && a == b
        && bt >= at
    {
        return;
    }
    // Replace instead of overwriting: a running server may have it mapped.
    let _ = fs::remove_file(dst);
    fs::copy(src, dst).unwrap_or_else(|e| panic!("copy {} : {e}", src.display()));
}
