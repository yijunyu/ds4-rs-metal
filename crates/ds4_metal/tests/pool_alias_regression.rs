//! Regression gate for POOLED-BUFFER ALIASING in the chunk-prefill scratch pool.
//!
//! ── The bug this locks down (fixed in a0dede2c9) ────────────────────────────
//! `BatchScope::pooled_scratch_f32(key, n)` is a KEYED pool: two calls with the
//! SAME `(key, n)` return the SAME `metal::Buffer`. That is the whole point (it
//! bounds the per-cb transient footprint to O(1)), but it makes the key a
//! CORRECTNESS contract, not just a name: a key may only be reused by consumers
//! whose lifetimes DO NOT OVERLAP.
//!
//! `encode_mul_mm_id_qx_k` violated that. The MoE chain issues
//!     gate = mm_id(gate_w, x)   →   up = mm_id(up_w, x)   →   swiglu(gate, up)
//! and BOTH gate_out and up_out are live when the SwiGLU reads them — but both
//! GEMMs allocated their dst from the single key `"moe_mmid_dst"`. With the pool
//! on (`DS4_CHUNK_POOL_SCRATCH=1`, the chunk-prefill DEFAULT) the up GEMM
//! silently overwrote gate_out → `silu(garbage)·up` → routed MoE cos ~0.069 vs a
//! CPU reference (right magnitude, near-orthogonal). The fix rotates the key per
//! call (`moe_mmid_dst_a` / `_b`) so the two CONSECUTIVE live GEMM outputs land
//! in DISTINCT buffers; the 3rd call (down) reuses gate's buffer, which is dead
//! after the SwiGLU.
//!
//! ── Epistemic note (why these tests are shaped this way) ────────────────────
//! The alias was first MISDIAGNOSED (727ce1c49) as "the mm_id GEMM is wrong on
//! skewed/hash buckets" and worked around by routing hash layers through the slow
//! blit shim (−44% prefill). The gather was never broken. The lesson: the failure
//! was in the ALLOCATOR, not the kernel, and no test asserted the allocator's
//! contract. So these tests assert BUFFER IDENTITY directly (cheap, deterministic,
//! no numerics) rather than only checking downstream numbers — an identity assert
//! names the actual defect instead of leaving a cos value to be re-misattributed.
//!
//! ── Contents ───────────────────────────────────────────────────────────────
//!   1. pool contract tests           — same key aliases; distinct keys don't
//!   2. mm_id gate/up identity test   — THE a0dede2c9 regression (direct)
//!   3. pool-on == pool-off chain     — semantic backstop (the cos 0.069 signal)
//!   4. rotation-invariant spec       — executable spec of what the fix relies on
//!
//! Synthetic / no-model. Gated by `DS4_POOL_ALIAS_TEST=1` for the Metal tests
//! (they allocate ~9 MB of synthetic Q8_0 expert weights and need a live GPU);
//! the CPU-only spec test always runs. macOS-only.
//!
//! NOTE: `n_experts` is hard-asserted to 256 by `encode_mul_mm_id_map0_k`
//! ("DS4 hard-codes n_experts=256"), so these tests must use 256 and shrink
//! `d_embd`/`d_ffn` instead to stay cheap.

#![cfg(target_os = "macos")]

use ds4_metal::deferred::DeferredBuf;
use ds4_metal::MetalDispatcher;

/// `DS4_CHUNK_POOL_SCRATCH` is process-global but `CHUNK_SCRATCH_POOL` is
/// thread-local, so tests that toggle the flag must not run concurrently with
/// each other. cargo runs `#[test]`s on multiple threads by default.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn env_guard() -> std::sync::MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn restore(k: &str, v: Option<String>) {
    match v {
        Some(v) => std::env::set_var(k, v),
        None => std::env::remove_var(k),
    }
}

/// RAII set/restore for `DS4_CHUNK_POOL_SCRATCH` (+ the `DS4_CHUNK_HASH_GPU`
/// pairing, which only silences the standalone-pool warning). Restores BOTH so a
/// flag cannot leak into a later test in this binary.
struct PoolFlag {
    pool: Option<String>,
    hash: Option<String>,
}
impl PoolFlag {
    fn set(on: bool) -> Self {
        let f = PoolFlag {
            pool: std::env::var("DS4_CHUNK_POOL_SCRATCH").ok(),
            hash: std::env::var("DS4_CHUNK_HASH_GPU").ok(),
        };
        if on {
            std::env::set_var("DS4_CHUNK_POOL_SCRATCH", "1");
        } else {
            std::env::remove_var("DS4_CHUNK_POOL_SCRATCH");
        }
        // The prefill default pairs the two; setting it silences
        // `warn_pool_scratch_unstable`'s standalone-pool notice.
        std::env::set_var("DS4_CHUNK_HASH_GPU", "1");
        f
    }
}
impl Drop for PoolFlag {
    fn drop(&mut self) {
        restore("DS4_CHUNK_POOL_SCRATCH", self.pool.take());
        restore("DS4_CHUNK_HASH_GPU", self.hash.take());
    }
}

fn gated(what: &str) -> bool {
    if std::env::var("DS4_POOL_ALIAS_TEST").ok().as_deref() != Some("1") {
        eprintln!("DS4_POOL_ALIAS_TEST unset — skipping {what}. Set DS4_POOL_ALIAS_TEST=1 to run.");
        return false;
    }
    true
}

fn dispatcher() -> Option<MetalDispatcher> {
    match MetalDispatcher::new() {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("skip: MetalDispatcher::new failed: {e}");
            None
        }
    }
}

/// Identity of a `DeferredBuf`'s backing allocation. For StorageModeShared
/// buffers `contents()` is the CPU-mapped base address — two DISTINCT live
/// buffers cannot share one, so this is an exact aliasing oracle.
fn ident(b: &DeferredBuf) -> usize {
    b.buffer().contents() as usize
}

// ── dims ────────────────────────────────────────────────────────────────────
// n_experts is forced to 256 (map0 asserts it). d_embd/d_ffn are the smallest
// that satisfy: Q8_0 d_in % 32, mul_mm_id NR0=64 → d_out % 64.
const N_EXPERTS: usize = 256;
const D_EMBD: usize = 256;
const D_FFN: usize = 64;
const K_TOP: usize = 6;

/// Q8_0 rows: `d_out` rows of `d_in` quants (34 B / 32-elem block: f16 d + 32 i8).
/// `amp` bounds |q| so the synthetic chain stays FINITE (unbounded synthetic q8
/// overflows to ±inf at K≥4 and the NaN cascade would mask a real diff).
fn rand_q8(d_out: usize, d_in: usize, seed: u32, amp: i32) -> Vec<u8> {
    let nb = d_in / 32;
    let row_bytes = nb * 34;
    let mut v = vec![0u8; d_out * row_bytes];
    let mut rng = seed;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };
    for r in 0..d_out {
        for b in 0..nb {
            let off = r * row_bytes + b * 34;
            v[off] = 0x00; // f16 1.0 = 0x3C00 (LE)
            v[off + 1] = 0x3C;
            for i in 0..32 {
                let q = (next() % (2 * amp as u32 + 1)) as i32 - amp;
                v[off + 2 + i] = q as i8 as u8;
            }
        }
    }
    v
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

// ════════════════════════════════════════════════════════════════════════════
// 1. Pool contract — the trap, and the correct pattern.
// ════════════════════════════════════════════════════════════════════════════

/// The HAZARD, made explicit: same `(key, n)` ⇒ the SAME buffer. Any two
/// consumers that are live at once and share a key WILL corrupt each other.
/// This is not a bug — it is the pool's contract — but it is the contract the
/// mm_id gate/up chain violated, so it is asserted here as the premise every
/// other test in this file rests on.
#[test]
fn pooled_scratch_same_key_and_n_returns_the_same_buffer() {
    if !gated("pool same-key aliasing test") {
        return;
    }
    let _g = env_guard();
    let _f = PoolFlag::set(true);
    let Some(d) = dispatcher() else { return };
    let sc = d.batch_scope();

    let a = sc.pooled_scratch_f32("pool_alias_probe", 4096);
    let b = sc.pooled_scratch_f32("pool_alias_probe", 4096);
    assert_eq!(
        ident(&a),
        ident(&b),
        "pool contract broken: same (key, n) must return the SAME buffer — the \
         O(1)-footprint property depends on it"
    );
}

/// The CORRECT pattern, as used by `encode_glm_pair_swiglu_iq2_xxs`
/// (`glm_moe_dstg` / `glm_moe_dstu` / `glm_moe_mid`): three SIMULTANEOUSLY-LIVE
/// consumers ⇒ three DISTINCT keys ⇒ three distinct buffers, even at identical
/// `n`. This is exactly what `moe_mmid_dst` failed to do.
#[test]
fn pooled_scratch_distinct_keys_do_not_alias_at_equal_n() {
    if !gated("pool distinct-key test") {
        return;
    }
    let _g = env_guard();
    let _f = PoolFlag::set(true);
    let Some(d) = dispatcher() else { return };
    let sc = d.batch_scope();

    let n = 4096;
    let dstg = sc.pooled_scratch_f32("glm_moe_dstg", n);
    let dstu = sc.pooled_scratch_f32("glm_moe_dstu", n);
    let mid = sc.pooled_scratch_f32("glm_moe_mid", n);

    let (g, u, m) = (ident(&dstg), ident(&dstu), ident(&mid));
    assert_ne!(g, u, "glm_moe_dstg aliased glm_moe_dstu (both live)");
    assert_ne!(u, m, "glm_moe_dstu aliased glm_moe_mid (both live)");
    assert_ne!(g, m, "glm_moe_dstg aliased glm_moe_mid (both live)");
}

/// `n` participates in the key, so same key + different `n` are distinct
/// entries. (Relied on by the mm_id chain: `down`'s dst is `K*6*d_embd` while
/// gate/up are `K*6*d_ffn`, so down cannot alias them via size alone.)
#[test]
fn pooled_scratch_same_key_distinct_n_do_not_alias() {
    if !gated("pool key-includes-n test") {
        return;
    }
    let _g = env_guard();
    let _f = PoolFlag::set(true);
    let Some(d) = dispatcher() else { return };
    let sc = d.batch_scope();

    let a = sc.pooled_scratch_f32("pool_alias_probe_n", 4096);
    let b = sc.pooled_scratch_f32("pool_alias_probe_n", 8192);
    assert_ne!(
        ident(&a),
        ident(&b),
        "same key at different n must not alias"
    );
}

/// With the pool OFF every call is a fresh `alloc_f32` — so pool-off is the
/// alias-free reference the semantic backstop below A/Bs against.
#[test]
fn pooled_scratch_off_never_aliases() {
    if !gated("pool-off test") {
        return;
    }
    let _g = env_guard();
    let _f = PoolFlag::set(false);
    let Some(d) = dispatcher() else { return };
    let sc = d.batch_scope();

    let a = sc.pooled_scratch_f32("pool_alias_probe_off", 4096);
    let b = sc.pooled_scratch_f32("pool_alias_probe_off", 4096);
    assert_ne!(
        ident(&a),
        ident(&b),
        "DS4_CHUNK_POOL_SCRATCH off must fall back to fresh alloc_f32"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// 2. THE a0dede2c9 REGRESSION — gate/up dst must not alias.
// ════════════════════════════════════════════════════════════════════════════

/// Direct regression for the pool-alias bug: two CONSECUTIVE `mul_mm_id` GEMMs
/// with the same output shape (the MoE chain's gate then up) must land in
/// DISTINCT buffers when the pool is on, because the downstream SwiGLU reads
/// BOTH. Pre-a0dede2c9 both used the `"moe_mmid_dst"` key and this asserts.
///
/// This is the cheapest possible statement of the defect — no numerics, no
/// reference model, no cos threshold: just "the allocator handed one buffer to
/// two live consumers".
#[test]
fn mm_id_gate_and_up_dst_do_not_alias_with_pool_on() {
    if !gated("mm_id gate/up alias regression") {
        return;
    }
    let _g = env_guard();
    let _f = PoolFlag::set(true);
    let Some(d) = dispatcher() else { return };

    let k = 8usize;
    let w_gate = rand_q8(N_EXPERTS * D_FFN, D_EMBD, 0xA1A1, 2);
    let w_up = rand_q8(N_EXPERTS * D_FFN, D_EMBD, 0xB2B2, 2);
    let x: Vec<f32> = (0..k * D_EMBD)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.001)
        .collect();

    // Each token picks 6 distinct experts (balanced — the alias is routing-
    // independent, which is precisely what the "skewed buckets" misdiagnosis
    // missed).
    let sel: Vec<i32> = (0..k)
        .flat_map(|t| (0..K_TOP).map(move |s| ((t * K_TOP + s) % N_EXPERTS) as i32))
        .collect();

    let sc = d.batch_scope();
    let wg = sc.weight_q8_0_raw(&w_gate, N_EXPERTS * D_FFN * D_EMBD);
    let wu = sc.weight_q8_0_raw(&w_up, N_EXPERTS * D_FFN * D_EMBD);
    let x_db = sc.upload_f32(&x);
    let sel_db = sc.alloc_i32(k * K_TOP);
    unsafe {
        std::ptr::copy_nonoverlapping(
            sel.as_ptr(),
            sel_db.buffer().contents() as *mut i32,
            k * K_TOP,
        );
    }

    let (tpe, ids) = sc
        .encode_mul_mm_id_map0_k(&sel_db, N_EXPERTS, k)
        .expect("map0_k");

    let gate_out = sc
        .encode_mul_mm_id_q8_0_k(&wg, &x_db, &tpe, &ids, N_EXPERTS, D_EMBD, D_FFN, k, 1)
        .expect("gate mm_id");
    let up_out = sc
        .encode_mul_mm_id_q8_0_k(&wu, &x_db, &tpe, &ids, N_EXPERTS, D_EMBD, D_FFN, k, 1)
        .expect("up mm_id");

    assert_eq!(gate_out.len(), k * 6 * D_FFN, "gate_out shape");
    assert_eq!(up_out.len(), k * 6 * D_FFN, "up_out shape");
    assert_ne!(
        ident(&gate_out),
        ident(&up_out),
        "POOL-ALIAS REGRESSION (a0dede2c9): the gate and up mm_id GEMMs share one \
         pooled dst buffer. Both are live when the SwiGLU reads them, so up \
         overwrites gate → silu(garbage)·up → routed MoE ~cos 0.069. The dst pool \
         key must rotate per call (moe_mmid_dst_a / _b)."
    );
}

/// The rotation must survive the FULL chain shape (gate → up → down): `down` is
/// the 3rd call and deliberately re-uses gate's key, which is only sound because
/// gate is dead after the SwiGLU. Assert the live pair (gate, up) is distinct and
/// that down does not collide with the still-live `up`.
#[test]
fn mm_id_down_dst_does_not_alias_live_up() {
    if !gated("mm_id down/up alias test") {
        return;
    }
    let _g = env_guard();
    let _f = PoolFlag::set(true);
    let Some(d) = dispatcher() else { return };

    let k = 8usize;
    let w_gate = rand_q8(N_EXPERTS * D_FFN, D_EMBD, 0xA1A1, 2);
    let w_up = rand_q8(N_EXPERTS * D_FFN, D_EMBD, 0xB2B2, 2);
    let w_down = rand_q8(N_EXPERTS * D_EMBD, D_FFN, 0xC3C3, 2);
    let x: Vec<f32> = (0..k * D_EMBD)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.001)
        .collect();
    let sel: Vec<i32> = (0..k)
        .flat_map(|t| (0..K_TOP).map(move |s| ((t * K_TOP + s) % N_EXPERTS) as i32))
        .collect();

    let sc = d.batch_scope();
    let wg = sc.weight_q8_0_raw(&w_gate, N_EXPERTS * D_FFN * D_EMBD);
    let wu = sc.weight_q8_0_raw(&w_up, N_EXPERTS * D_FFN * D_EMBD);
    let wd = sc.weight_q8_0_raw(&w_down, N_EXPERTS * D_EMBD * D_FFN);
    let x_db = sc.upload_f32(&x);
    let sel_db = sc.alloc_i32(k * K_TOP);
    unsafe {
        std::ptr::copy_nonoverlapping(
            sel.as_ptr(),
            sel_db.buffer().contents() as *mut i32,
            k * K_TOP,
        );
    }
    let (tpe, ids) = sc
        .encode_mul_mm_id_map0_k(&sel_db, N_EXPERTS, k)
        .expect("map0_k");

    let gate_out = sc
        .encode_mul_mm_id_q8_0_k(&wg, &x_db, &tpe, &ids, N_EXPERTS, D_EMBD, D_FFN, k, 1)
        .expect("gate");
    let up_out = sc
        .encode_mul_mm_id_q8_0_k(&wu, &x_db, &tpe, &ids, N_EXPERTS, D_EMBD, D_FFN, k, 1)
        .expect("up");
    // `mid` stands in for the SwiGLU output (gate dies at that point). down reads
    // per-slot activations, so its x must be K*act_slots*d_in = K*6*d_ffn — NOT the
    // K*d_embd token activations gate/up consume (qx_k asserts this shape).
    let mid_stub: Vec<f32> = (0..k * 6 * D_FFN)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.001)
        .collect();
    let mid_db = sc.upload_f32(&mid_stub);
    let down_out = sc
        .encode_mul_mm_id_q8_0_k(&wd, &mid_db, &tpe, &ids, N_EXPERTS, D_FFN, D_EMBD, k, 6)
        .expect("down");

    assert_ne!(ident(&gate_out), ident(&up_out), "gate/up aliased");
    assert_ne!(
        ident(&up_out),
        ident(&down_out),
        "down's dst aliased the still-live up buffer"
    );
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Semantic backstop — pool-on must equal pool-off.
// ════════════════════════════════════════════════════════════════════════════

/// The pool changes WHICH buffer a stage writes, never the math — so the whole
/// K-batched MoE chain must be numerically identical with the pool on and off.
/// This is the exact A/B that originally localized the bug
/// (`DS4_CHUNK_POOL_SCRATCH=0` restored moe cos 1.0 from 0.069), kept as a
/// backstop for any FUTURE key collision anywhere in the chain — including keys
/// this file does not name.
#[test]
fn moe_chain_mm_q8_k_pool_on_matches_pool_off() {
    if !gated("MoE chain pool on/off equivalence") {
        return;
    }
    let _g = env_guard();
    let Some(d) = dispatcher() else { return };

    let k = 8usize;
    let w_gate = rand_q8(N_EXPERTS * D_FFN, D_EMBD, 0xA1A1, 2);
    let w_up = rand_q8(N_EXPERTS * D_FFN, D_EMBD, 0xB2B2, 2);
    let w_down = rand_q8(N_EXPERTS * D_EMBD, D_FFN, 0xC3C3, 2);
    let x: Vec<f32> = (0..k * D_EMBD)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.001)
        .collect();
    let sel: Vec<i32> = (0..k)
        .flat_map(|t| (0..K_TOP).map(move |s| ((t * K_TOP + s) % N_EXPERTS) as i32))
        .collect();
    let wt: Vec<f32> = (0..k * K_TOP)
        .map(|i| 0.1 + (i % 7) as f32 * 0.05)
        .collect();

    let run = |pool_on: bool| -> Vec<f32> {
        let _f = PoolFlag::set(pool_on);
        let sc = d.batch_scope();
        let wg = sc.weight_q8_0_raw(&w_gate, N_EXPERTS * D_FFN * D_EMBD);
        let wu = sc.weight_q8_0_raw(&w_up, N_EXPERTS * D_FFN * D_EMBD);
        let wd = sc.weight_q8_0_raw(&w_down, N_EXPERTS * D_EMBD * D_FFN);
        let x_db = sc.upload_f32(&x);
        let sel_db = sc.alloc_i32(k * K_TOP);
        unsafe {
            std::ptr::copy_nonoverlapping(
                sel.as_ptr(),
                sel_db.buffer().contents() as *mut i32,
                k * K_TOP,
            );
        }
        let wt_db = sc.upload_f32(&wt);
        let moe_k = sc
            .encode_moe_chain_mm_q8_k(
                &x_db, &sel_db, &wt_db, &wg, &wu, &wd, N_EXPERTS, D_EMBD, D_FFN, k,
            )
            .expect("encode_moe_chain_mm_q8_k");
        sc.flush_and_read(&moe_k)
    };

    // Pool OFF first: the alias-free reference.
    let off = run(false);
    let on = run(true);

    assert_eq!(off.len(), k * D_EMBD, "pool-off shape");
    assert_eq!(on.len(), k * D_EMBD, "pool-on shape");

    // Guard the ORACLE before trusting it: synthetic q8 that overflows to
    // inf/NaN would make any comparison meaningless (and could hide a real diff
    // behind NaN != NaN). If this fires, `amp`/x-scale need lowering — it is a
    // test-harness fault, not a product bug.
    let bad_off = off.iter().filter(|v| !v.is_finite()).count();
    let bad_on = on.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(
        (bad_off, bad_on),
        (0, 0),
        "synthetic chain produced non-finite values (off={bad_off} on={bad_on}) — \
         harness dims/amplitude are wrong, comparison is not meaningful"
    );

    let cos = cosine(&off, &on);
    let maxdiff = off
        .iter()
        .zip(&on)
        .fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
    eprintln!("[pool A/B] moe_chain_mm_q8_k: cos={cos:.6} maxabsdiff={maxdiff:.3e}");

    // The pool only re-targets buffers, so this should be BIT-identical; assert
    // cos with a tight bound (the bug drove it to ~0.069, so this is decisive
    // with enormous margin) and report maxdiff for drift triage.
    assert!(
        cos > 0.999_99,
        "POOL-ALIAS REGRESSION: MoE chain with DS4_CHUNK_POOL_SCRATCH=1 diverges \
         from the pool-off reference (cos={cos:.6}, maxabsdiff={maxdiff:.3e}). A \
         pooled key is being handed to two live consumers somewhere in the chain."
    );
}

// ════════════════════════════════════════════════════════════════════════════
// 4. Executable spec of the invariant the fix RELIES ON.
// ════════════════════════════════════════════════════════════════════════════

/// The a0dede2c9 fix is a free-running global toggle: every
/// `encode_mul_mm_id_qx_k` call flips `MMID_DST_ROT` and picks
/// `moe_mmid_dst_a` / `_b`. Its safety property is NOT "gate and up get
/// different keys" — it is the weaker, order-dependent:
///
///     any two CONSECUTIVE calls get different keys
///
/// which yields gate≠up only because gate and up happen to be adjacent calls.
/// This test mirrors the rotation (the real cell is a private `thread_local!`)
/// to pin that reasoning down as code, and — importantly — records the
/// FRAGILITY: a third mm_id call interleaved between gate and up silently
/// re-aliases them, with no assert anywhere to catch it.
///
/// CPU-only; always runs.
#[test]
fn mmid_dst_key_rotation_invariant_spec() {
    // Mirror of the rotation in `encode_mul_mm_id_qx_k`.
    struct Rot(usize);
    impl Rot {
        fn next(&mut self) -> &'static str {
            let p = self.0;
            self.0 ^= 1;
            if p == 0 {
                "moe_mmid_dst_a"
            } else {
                "moe_mmid_dst_b"
            }
        }
    }

    // (a) The property the fix actually provides: consecutive calls differ,
    //     from EITHER starting parity (the toggle is free-running across layers,
    //     so both phases occur in production).
    for start in [0usize, 1] {
        let mut r = Rot(start);
        let mut prev = r.next();
        for call in 1..8 {
            let cur = r.next();
            assert_ne!(
                prev, cur,
                "rotation broke consecutiveness at call {call} (start parity {start})"
            );
            prev = cur;
        }
    }

    // (b) The chain as it exists today: gate → up → down. gate/up are the live
    //     pair and MUST differ; down reuses gate's key, which is sound only
    //     because gate is dead after the SwiGLU (and in production down's `n`
    //     differs anyway: K*6*d_embd vs K*6*d_ffn).
    for start in [0usize, 1] {
        let mut r = Rot(start);
        let (gate, up, down) = (r.next(), r.next(), r.next());
        assert_ne!(gate, up, "gate/up aliased at start parity {start}");
        assert_eq!(down, gate, "down is expected to recycle gate's (dead) key");
    }

    // (c) THE FRAGILITY, asserted so it is impossible to claim it was unknown:
    //     the invariant is positional. Insert ONE extra mm_id call between gate
    //     and up — a plausible future refactor — and the original bug returns
    //     silently. Nothing in the code prevents this; the key is chosen by call
    //     ORDER, not by the consumer's identity.
    let mut r = Rot(0);
    let gate = r.next();
    let _interloper = r.next(); // e.g. a probe / a fused variant / a 3rd projection
    let up = r.next();
    assert_eq!(
        gate, up,
        "SPEC: with one interleaved mm_id call, gate and up collide again. This \
         documents why the rotation should become a CALLER-SUPPLIED key (or an \
         explicit live-set assert) rather than a positional global toggle."
    );
}
