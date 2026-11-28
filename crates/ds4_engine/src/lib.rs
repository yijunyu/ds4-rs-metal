//! ds4_engine library surface.
//!
//! The crate is primarily a binary (`ds4-infer`). This `lib.rs` exposes the
//! decode-critical kernel registry to integration tests and external crates
//! (e.g. `codegen_tests` for the emit-vs-registry drift sentinel).
//!
//! The `#[path]` attribute reuses the same source file as the binary, so
//! there is one source of truth for `KERNELS` and the drift-sentinel tests.

#[path = "kernel_registry.rs"]
pub mod kernel_registry;

pub mod kvstore_format;

#[path = "forward.rs"]
pub mod forward;

#[path = "moe.rs"]
pub mod moe;

#[path = "dispatch.rs"]
pub mod dispatch;

#[path = "attn_dispatch.rs"]
pub mod attn_dispatch;

#[path = "layer_view.rs"]
pub mod layer_view;

#[path = "gguf.rs"]
pub mod gguf;

/// Value-aware DS4_* boolean flag parsing. `DS4_X=0` must DISABLE — see the module docs
/// for the presence-only bug this exists to prevent.
#[path = "env_flags.rs"]
pub mod env_flags;

#[path = "kv_cache.rs"]
pub mod kv_cache;

#[path = "decode_step.rs"]
pub mod decode_step;

#[path = "batched_branching.rs"]
pub mod batched_branching;

#[path = "prefill_ffi.rs"]
pub mod prefill_ffi;

#[path = "bench.rs"]
pub mod bench;

#[path = "tokenizer.rs"]
pub mod tokenizer;

#[path = "op_timer.rs"]
pub mod op_timer;

pub mod kernel_ir;

#[path = "mtp.rs"]
pub mod mtp;

/// GLM-5.2 (`glm_moe_dsa` / DeepSeek-V3.2) CPU reference forward — Phase 0
/// architecture port, validated against mlx-lm as the oracle. Additive and
/// gated behind `glm5_ref::ModelVariant::Glm5Dsa`; does not touch the
/// DS4-V4-Flash decode path.
#[path = "glm5_ref.rs"]
pub mod glm5_ref;

/// GLM-5.2 (`glm-dsa`) streaming weight source + forward — Phase 1b. Runs the
/// real ~226 GB unsloth GGUF (UD-IQ1_S, 6 shards) by mmap-streaming weights
/// from SSD and dequantizing on demand (only the top-k MoE experts per layer).
/// Same math as `glm5_ref` (cos=1.0 vs mlx-lm); gated behind GLM-5.2, does not
/// touch DS4-V4-Flash.
#[path = "glm5_stream.rs"]
pub mod glm5_stream;

/// DeepSeek-V4.1-Flash engram: the hash-addressed n-gram tables, their
/// on-disk layouts, and the row readers that serve them.
#[path = "engram.rs"]
pub mod engram;

#[path = "dspark.rs"]
pub mod dspark;

/// Qwen2 **dense** (`qwen2` GGUF architecture) config — the small, runs-anywhere
/// model family (e.g. `DeepSeek-R1-Distill-Qwen-1.5B`). Provides
/// `DefaultsQwen2::from_gguf`; the Metal forward lives in `ds4_metal::qwen_session`.
/// Additive; does not touch the DS4-V4-Flash or GLM decode paths.
#[path = "qwen2.rs"]
pub mod qwen2;

/// Serialises tests that mutate PROCESS-GLOBAL environment variables.
///
/// `std::env::set_var` is process-wide while `cargo test` runs tests on parallel threads, so a
/// test that sets `DS4_*_FIDELITY` changes what an unrelated test observes mid-run. That is not
/// theoretical: `forward::tests::silu_antirez_fidelity_gate_switches_implementation` failed
/// intermittently with a 1-ULP diff, because `attn_dispatch`'s gate test had set
/// `DS4_SILU_FIDELITY=1` while it was asserting the gate was OFF.
///
/// Every test that sets OR clears one of these gates must hold this lock for the whole span in
/// which it depends on the value — a lock taken by only some participants protects nothing.
/// `unwrap_or_else(|p| p.into_inner())` so one panicking test does not poison the rest.
///
/// **Readers count as participants.** The first version of this lock was a `Mutex` taken only by
/// the gate-flipping tests, which is the "protects nothing" failure it warns about: a mutator
/// held the lock while ~76 other tests called `silu`/`rms_norm`/`matvec_f32`/`softplus_sqrt`
/// — all of which read a `DS4_*_FIDELITY` gate on every call — with no lock at all. The gate
/// could therefore flip *between two calls inside one test*, which is how
/// `forward::tests::matvec_f32_deterministic_under_parallel` failed (it asserts three
/// consecutive `matvec_f32` calls agree; a concurrent flip of `DS4_MATVEC_F32_FIDELITY` swapped
/// the reducer underneath it, 8 runs in 15).
///
/// So this is an `RwLock`, not a `Mutex`:
/// - a test that **mutates** a gate takes [`RwLockWriteGuard`](std::sync::RwLock::write) —
///   exclusive, so no reader can observe a torn value;
/// - a test that merely **calls gated code** takes [`read`](std::sync::RwLock::read) — shared,
///   so the ~76 read-only tests still run concurrently with each other and the suite does not
///   serialise.
///
/// `std::sync::RwLock` is not reentrant: never take `read` in a test that already holds `write`.
#[cfg(test)]
pub(crate) static ENV_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());
