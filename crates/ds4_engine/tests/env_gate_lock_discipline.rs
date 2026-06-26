//! Regression guard for the `ENV_LOCK` reader race.
//!
//! Several hot functions in this crate consult a `DS4_*_FIDELITY` env gate on **every call**
//! (`silu`, `rms_norm`, `matvec_f32`, `softplus_sqrt`, …). `cargo test` runs tests on parallel
//! threads and `std::env::set_var` is process-global, so a test that flips one of those gates
//! changes what a *concurrently running* test observes — potentially between two calls inside
//! one test body.
//!
//! That was not theoretical. `forward::tests::matvec_f32_deterministic_under_parallel` asserts
//! three consecutive `matvec_f32` calls agree; a concurrent flip of `DS4_MATVEC_F32_FIDELITY`
//! swapped the reducer underneath it and the whole `--lib` suite failed **8 runs in 15**. The
//! crate already had an `ENV_LOCK`, but only the ~18 gate-*mutating* tests took it, while ~100
//! gate-*reading* tests took nothing — which is precisely the "a lock taken by only some
//! participants protects nothing" failure the lock's own doc comment warns about.
//!
//! A flaky test is not fixed by re-running it until it passes, and the fix is not self-policing:
//! nothing stops the next test that calls `silu` from omitting the guard. So this is a
//! **structural lint over the source text** — the cheap, deterministic form of the check. It
//! deliberately looks only at DIRECT calls to the directly-gated free functions; that is enough
//! to have caught the original defect, and it keeps the rule easy for a human to satisfy.
//!
//! If this test fails, do not delete the call — add the guard to the named test:
//! ```ignore
//! let _env = crate::ENV_LOCK.read().unwrap_or_else(|p| p.into_inner());   // reads a gate
//! let _env = crate::ENV_LOCK.write().unwrap_or_else(|p| p.into_inner());  // flips a gate
//! ```

/// Free functions in this crate that read a `DS4_*` env gate on every call, so their result is
/// not a pure function of their arguments while another thread can mutate the environment.
const GATED_FNS: &[&str] = &[
    "matvec_f32",
    "rms_norm",
    "silu",
    "softplus_sqrt",
    "flash_attn_decode",
    "hc_collapse_norm",
    "indexer_allowed_decode_one",
    "attn_output_proj",
    "shared_expert",
    "compressor_decode_one",
];

/// Modules that both define gate-reading code and contain tests exercising it.
const MODULES: &[&str] = &[
    "forward.rs",
    "moe.rs",
    "attn_dispatch.rs",
    "dispatch.rs",
    "decode_step.rs",
];

/// Extract `(name, body)` for every `#[test]` function in `src`, by brace matching.
fn test_fns(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    for (idx, _) in src.match_indices("#[test]") {
        // The `fn <name>` that this attribute introduces (skipping any further attributes).
        let Some(rel) = src[idx..].find("fn ") else {
            continue;
        };
        let fn_at = idx + rel + 3;
        let name: String = src[fn_at..]
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let Some(open_rel) = src[fn_at..].find('{') else {
            continue;
        };
        let open = fn_at + open_rel;
        let mut depth = 0usize;
        let mut end = open;
        for i in open..bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        out.push((name, src[open..end].to_string()));
    }
    out
}

/// Does `body` contain a direct call `name(`?
fn calls(body: &str, name: &str) -> bool {
    let pat = format!("{name}(");
    body.match_indices(&pat).any(|(i, _)| {
        // Reject suffix matches (`foo_rms_norm(`) and definitions (`fn rms_norm(`).
        let before = body[..i].chars().next_back();
        let is_boundary = before.is_none_or(|c| !c.is_alphanumeric() && c != '_');
        let is_defn = body[..i].trim_end().ends_with("fn");
        is_boundary && !is_defn
    })
}

#[test]
fn every_test_touching_an_env_gate_holds_env_lock() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut offenders: Vec<String> = Vec::new();
    let mut checked = 0usize;
    let mut guarded = 0usize;

    for module in MODULES {
        let path = dir.join(module);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));

        for (name, body) in test_fns(&src) {
            let hits: Vec<&str> = GATED_FNS
                .iter()
                .copied()
                .filter(|g| calls(&body, g))
                .collect();
            if hits.is_empty() {
                continue;
            }
            checked += 1;
            if body.contains("ENV_LOCK") {
                guarded += 1;
            } else {
                offenders.push(format!("  {module}::{name}  — calls {hits:?} unguarded"));
            }
        }
    }

    // Discrimination guard: if the scan silently matched nothing (a rename, a moved module, a
    // parser bug), a vacuous pass would hide exactly the regression this test exists to catch.
    assert!(
        checked >= 60,
        "lint scanned only {checked} gate-touching tests — expected >=60. \
         Did a module move, or did the source scan break? A vacuous pass is not a pass."
    );

    assert!(
        offenders.is_empty(),
        "{} of {checked} tests call env-gated code without holding crate::ENV_LOCK.\n\
         These race any test that flips a DS4_*_FIDELITY gate (see this file's module docs).\n\
         Add `let _env = crate::ENV_LOCK.read().unwrap_or_else(|p| p.into_inner());`:\n{}",
        offenders.len(),
        offenders.join("\n")
    );

    eprintln!("env-gate lock discipline: {guarded}/{checked} gate-touching tests guarded");
}
