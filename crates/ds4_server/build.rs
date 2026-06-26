// build.rs — compile antirez's GLM-5.2 (glm52 branch) `ds4-server` into a static
// "reference engine" island, exposing his `main` as `ds4_antirez_server_main` so
// the fused `ds4-server` binary can run `--engine reference` in-process. macOS-only.
//
// Pinned upstream: antirez/ds4 glm52 @ bd89932 (has the GLM tokenizer + fused
// expert kernels our engine lacks). Located via DS4_GLM52_DIR, else ~/work/ds4-glm52-wt.
// If the sources aren't present the compile is skipped and the FFI falls back to a
// stub (see src/main.rs) — non-macOS / CI builds still work.
//
// Isolation: `ds4-server`'s own decode path never references the vendored antirez C
// (prefill_ffi is ds4-infer/tests only), so that lazy static lib isn't pulled here —
// only THIS island's antirez objects enter the binary. If a duplicate-symbol clash
// ever surfaces, localize this island's symbols (ld -r + -exported_symbols_list) to
// export only `ds4_antirez_server_main`.

use std::env;
use std::path::PathBuf;

/// Pinned antirez glm52 commit (informational; the FFI is audited against it).
#[allow(dead_code)]
const GLM52_COMMIT: &str = "bd89932";

/// Sources that make antirez's `ds4-server` (from his Makefile `ds4-server:` rule
/// + CORE_OBJS). `ds4_server.c` carries the `main` we rename.
const REF_SOURCES: &[&str] = &[
    "ds4_server.c",
    "ds4_help.c",
    "ds4_kvstore.c",
    "rax.c",
    "ds4.c",
    "ds4_distributed.c",
    "ds4_ssd.c",
    "ds4_metal.m",
];

/// Branch-specific EXTRA sources, compiled only when present. The laguna-s2.1 branch split
/// layer-placement / tensor-parallel / gpu-arg helpers into their own files (glm52 keeps that
/// logic inline in ds4.c). These must NOT gate the "sources found" check below — glm52 lacks
/// them yet is a complete reference build — so they live here, appended if the file exists.
const REF_SOURCES_OPTIONAL: &[&str] = &["ds4_layer_pack.c", "ds4_tp.c", "ds4_gpu_args.c"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(ds4_have_reference)");
    println!("cargo:rerun-if-env-changed=DS4_GLM52_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return; // reference engine is macOS/Metal only; FFI is a stub elsewhere.
    }

    // Embed an Info.plist (carrying CFBundleIdentifier) into the `ds4-server` binary so
    // the macOS App Sandbox can name the process container. Done FIRST — before the
    // reference-engine early-return below — so it always applies on macOS. See the fn.
    embed_info_plist();

    // Link the prebuilt static llama.cpp when the `llamacpp` feature is on (MAS build).
    // Done before the reference-engine early-return so it applies even when the glm52
    // sources are absent (the two islands are independent).
    if env::var("CARGO_FEATURE_LLAMACPP").is_ok() {
        link_llamacpp();
    }

    let dir = glm52_dir();
    let have_all = REF_SOURCES.iter().all(|f| dir.join(f).exists());
    if !have_all {
        println!(
            "cargo:warning=ds4_server: antirez glm52 sources not found at {} — \
             building WITHOUT the reference engine (--engine reference will error). \
             Set DS4_GLM52_DIR to the glm52 worktree ({GLM52_COMMIT}).",
            dir.display()
        );
        return;
    }

    let mut build = cc::Build::new();
    for f in REF_SOURCES {
        build.file(dir.join(f));
    }
    // Append branch-specific extras only when present (laguna-s2.1 has them; glm52 doesn't).
    for f in REF_SOURCES_OPTIONAL {
        let p = dir.join(f);
        if p.exists() {
            build.file(p);
        }
    }
    build
        .include(&dir)
        .flag("-fobjc-arc")
        // gnu11 (not c11): antirez's ds4_metal.m uses GNU extensions (e.g. `typeof` on the
        // laguna-s2.1 branch); gnu11 is a c11 superset, so the glm52 build is unaffected.
        .flag("-std=gnu11")
        .flag_if_supported("-ffast-math")
        // Rename antirez's server `main` so we can call it from Rust. Only
        // ds4_server.c defines `main`; harmless on the other objects.
        .define("main", "ds4_antirez_server_main")
        // linenoise is antirez's CLI dep — his server doesn't link it.
        .define("DS4_NO_LINENOISE", None)
        .opt_level(3)
        .warnings(false);
    build.compile("ds4_antirez_ref");

    println!("cargo:rustc-cfg=ds4_have_reference");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    for f in REF_SOURCES {
        println!("cargo:rerun-if-changed={}", dir.join(f).display());
    }
}

/// Link an `Info.plist` into the `ds4-server` binary's `__TEXT,__info_plist` section.
///
/// The macOS App Sandbox reads `CFBundleIdentifier` from this sealed section to name
/// the process's container. A sandboxed bare Mach-O without it traps in
/// `libsystem_secinit` (`_libsecinit_appsandbox`, `brk 1`) BEFORE `main()` — the exact
/// crash-loop the MAS SMAppService LaunchAgent hit ("Unable to get bundle identifier …
/// Info.plist … has no value for kCFBundleIdentifierKey"). See docs/HANDOFF_2026-07-21.md.
///
/// Scoped to the `ds4-server` BIN via `rustc-link-arg-bin`, so the lib and test targets
/// are unaffected. Harmless on the unsandboxed Developer-ID / CLI builds — the section
/// is simply ignored when no sandbox initializes.
fn embed_info_plist() {
    // Two-engine split: the laguna engine binary must embed a DISTINCT CFBundleIdentifier
    // (org.purs.Ds4LocalLLM.engine-laguna) so it can run as a SEPARATE sandboxed
    // SMAppService LaunchAgent from the default engine — the App Sandbox names the process
    // container from this section's CFBundleIdentifier, and the code-sign --identifier must
    // match it or secinit traps before main(). The MAS build overrides DS4_SERVER_INFO_PLIST
    // to point at ds4-server-laguna-Info.plist for that build.
    println!("cargo:rerun-if-env-changed=DS4_SERVER_INFO_PLIST");
    let plist = env::var("DS4_SERVER_INFO_PLIST")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("ds4-server-Info.plist")
        });
    println!("cargo:rerun-if-changed={}", plist.display());
    // clang splits the `-Wl,` value on commas and hands `-sectcreate __TEXT __info_plist
    // <file>` to ld64. (Cargo manifest paths contain no commas, so the split is safe.)
    println!(
        "cargo:rustc-link-arg-bin=ds4-server=-Wl,-sectcreate,__TEXT,__info_plist,{}",
        plist.display()
    );
}

/// Link the STATIC llama.cpp libraries into the `ds4-server` binary so `--engine llamacpp`
/// runs IN-PROCESS — no separate `llama-server` to spawn (the sandboxed MAS build cannot
/// reliably `posix_spawn` a bundled helper, and an in-process engine gets the LaunchAgent's
/// full GPU clock for free). Uses the artifacts from `build_llama_static.sh`
/// (`~/work/llama.cpp/build-static`, overridable via `LLAMA_STATIC_DIR`), which are built
/// with `BUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_METAL_EMBED_LIBRARY=ON` — one
/// self-contained set of `.a`s linking only system frameworks.
///
/// The ggml backends (Metal/CPU/BLAS) register themselves via C++ static initializers; a
/// normal static link DROPS those object files because nothing references their symbols, so
/// the Metal backend silently never registers. `-force_load` on each backend archive keeps
/// them. Scoped to the `ds4-server` bin so lib/test targets are unaffected.
fn link_llamacpp() {
    println!("cargo:rerun-if-env-changed=LLAMA_STATIC_DIR");
    let dir = env::var("LLAMA_STATIC_DIR").unwrap_or_else(|_| {
        let home = env::var("HOME").unwrap_or_else(|_| ".".into());
        format!("{home}/work/llama.cpp/build-static")
    });
    let d = PathBuf::from(&dir);
    let llama_a = d.join("src/libllama.a");
    if !llama_a.exists() {
        panic!(
            "ds4_server: feature `llamacpp` needs the static llama.cpp libs at {} — not found \
             (looked for {}). Build them: bash apps/Ds4LocalLLM/scripts/build_llama_static.sh, \
             or set LLAMA_STATIC_DIR.",
            d.display(),
            llama_a.display()
        );
    }

    // Compile the C ABI shim (llamacpp_shim.c) against the llama.cpp headers. The source
    // tree is the build dir's parent, unless LLAMA_SRC_DIR overrides (mirrors build_llama_static.sh).
    let src = env::var("LLAMA_SRC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            d.parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| d.clone())
        });
    let shim = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/llamacpp_shim.c");
    println!("cargo:rerun-if-changed={}", shim.display());
    cc::Build::new()
        .file(&shim)
        .include(src.join("include"))
        .include(src.join("ggml/include"))
        .flag_if_supported("-std=c11")
        .warnings(false)
        .compile("ds4_llamacpp_shim");

    // C++ speculative shim (llamacpp_spec.cpp) — drives the COMMON-layer
    // `common_speculative_*` draft-mtp API in-process. Needs the common headers
    // (common.h / sampling.h / speculative.h) and the C++ standard.
    let spec = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/llamacpp_spec.cpp");
    println!("cargo:rerun-if-changed={}", spec.display());
    cc::Build::new()
        .cpp(true)
        .file(&spec)
        .include(src.join("common"))
        .include(src.join("include"))
        .include(src.join("ggml/include"))
        .flag_if_supported("-std=c++17")
        .warnings(false)
        .compile("ds4_llamacpp_spec");

    for sub in [
        "src",
        "ggml/src",
        "ggml/src/ggml-metal",
        "ggml/src/ggml-blas",
        "common",
    ] {
        println!("cargo:rustc-link-search=native={}", d.join(sub).display());
    }
    // Relink when the prebuilt archives change (e.g. after rebuilding llama.cpp with the ds4
    // vectorized Q4_K kernel) — cargo does not otherwise track external .a inputs, so the bin
    // would keep the stale kernels.
    for a in [
        "src/libllama.a",
        "ggml/src/ggml-metal/libggml-metal.a",
        "ggml/src/libggml.a",
    ] {
        let p = d.join(a);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    // Backends whose static-initializer registration must survive dead-strip → force_load.
    for (sub, lib) in [
        ("ggml/src/ggml-metal", "libggml-metal.a"),
        ("ggml/src", "libggml-cpu.a"),
        ("ggml/src/ggml-blas", "libggml-blas.a"),
    ] {
        let p = d.join(sub).join(lib);
        if p.exists() {
            println!(
                "cargo:rustc-link-arg-bin=ds4-server=-Wl,-force_load,{}",
                p.display()
            );
        }
    }
    // Regular static libs (order: common → llama → ggml → ggml-base, high-level first).
    // The COMMON layer (draft-mtp speculative + sampling + tokenize helpers) sits above
    // llama; llama-common-base carries the pieces split out of llama-common.
    println!("cargo:rustc-link-lib=static=llama-common");
    println!("cargo:rustc-link-lib=static=llama-common-base");
    println!("cargo:rustc-link-lib=static=llama");
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-base");
    // C++ runtime + the frameworks ggml-metal / ggml-blas need.
    println!("cargo:rustc-link-lib=c++");
    for fw in [
        "Metal",
        "MetalKit",
        "Foundation",
        "Accelerate",
        "QuartzCore",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}

fn glm52_dir() -> PathBuf {
    if let Ok(p) = env::var("DS4_GLM52_DIR") {
        return PathBuf::from(p);
    }
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("work/ds4-glm52-wt")
}
