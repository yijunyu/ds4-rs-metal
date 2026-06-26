//! One place to decide what a DS4_* boolean env flag MEANS.
//!
//! This repo's dominant convention is value-aware — `DS4_X=0` disables — and the docs,
//! scripts and comments are written in that dialect throughout (`DS4_CHAIN=0`,
//! `DS4_KABS_CACHE=0`, `DS4_MLA_LATENT=0`, …). But a minority of sites used the
//! presence-only idiom (`std::env::var("X").is_ok()`), which reads *backwards* to anyone
//! who has internalised the convention: `DS4_X=0` turns the thing ON.
//!
//! That is not hypothetical. `DS4_SSD_STREAM` was read presence-only at seven behavioural
//! sites across two crates, so `DS4_SSD_STREAM=0` — the obvious way to say "don't stream,
//! I have the RAM" — put the engine into SSD-streaming mode and collapsed decode to
//! SSD-bound (~0.02 tok/s instead of ~22). `gguf.rs` even printed "set DS4_SSD_STREAM=1 to
//! stream from SSD", advertising a value semantics the code did not honour. The same shape
//! was fixed once already on the Metal prefill flag (commit c40535166).
//!
//! Use [`flag_enabled`] for any flag whose name implies a boolean and whose value changes
//! BEHAVIOUR. Presence-only is legitimate in exactly one case: a flag that means "the
//! caller made an explicit choice, whatever the value" (see `ds4_app_ffi`'s
//! `pertoken_explicit`) — express that with `std::env::var_os(..).is_some()` and say so in
//! a comment, so the reader knows it is deliberate rather than the old bug.

/// Is a boolean env flag enabled?
///
/// - unset            → `default`
/// - `0` / `false` / `no` (any case, surrounding space ignored) → `false`
/// - set to empty (`env X= cmd`) → `true` (an explicit, if unusual, opt-in)
/// - anything else (`1`, `on`, `yes`, …) → `true`
pub fn flag_enabled(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Err(_) => default,
        Ok(v) => {
            let v = v.trim();
            if v.is_empty() {
                return true;
            }
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::flag_enabled;

    /// Serialize: env is process-global.
    fn with_var<T>(name: &str, val: Option<&str>, f: impl FnOnce() -> T) -> T {
        let prev = std::env::var(name).ok();
        match val {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
        let out = f();
        match prev {
            Some(p) => std::env::set_var(name, p),
            None => std::env::remove_var(name),
        }
        out
    }

    #[test]
    fn zero_disables_whatever_the_default() {
        let n = "DS4_TEST_FLAG_ZERO";
        with_var(n, Some("0"), || {
            assert!(
                !flag_enabled(n, true),
                "X=0 must disable even when default=true"
            );
            assert!(!flag_enabled(n, false));
        });
    }

    #[test]
    fn unset_takes_the_default() {
        let n = "DS4_TEST_FLAG_UNSET";
        with_var(n, None, || {
            assert!(flag_enabled(n, true));
            assert!(!flag_enabled(n, false));
        });
    }

    #[test]
    fn truthy_spellings_enable() {
        let n = "DS4_TEST_FLAG_TRUE";
        for v in ["1", "on", "yes", "true", " 1 ", ""] {
            with_var(n, Some(v), || {
                assert!(flag_enabled(n, false), "{v:?} should enable");
            });
        }
    }

    #[test]
    fn falsy_spellings_disable() {
        let n = "DS4_TEST_FLAG_FALSE";
        for v in ["0", "false", "FALSE", "no", " 0 "] {
            with_var(n, Some(v), || {
                assert!(!flag_enabled(n, true), "{v:?} should disable");
            });
        }
    }

    /// The bug this module exists to prevent: presence-only says `X=0` is ENABLED.
    #[test]
    fn presence_only_idiom_disagrees_at_zero() {
        let n = "DS4_TEST_FLAG_PRESENCE";
        with_var(n, Some("0"), || {
            assert!(std::env::var(n).is_ok(), "presence-only sees X=0 as set…");
            assert!(
                !flag_enabled(n, false),
                "…while the contract says it is OFF"
            );
        });
    }
}
