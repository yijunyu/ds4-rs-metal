//! Buffer-capacity regression gates — the "sized for one case, reused by a path that
//! needs it bigger" CLASS.
//!
//! This class already produced one confirmed, expensive bug (fixed in ccbf7fe1d):
//! `kv_buffer_or_alloc` returned a cached buffer sized on FIRST use (199 rows) and a
//! later blit wrote 2999 rows into it. Nothing checked. The overrun did NOT crash
//! cleanly — it corrupted an unrelated command buffer, so the GPU fault was blamed on
//! an innocent victim (hence the follow-up attribution fixes 482defd0f / aac30c2df).
//! That misattribution is the whole reason this class deserves standing tests: the
//! symptom never points at the culprit.
//!
//! ── OPERATIONAL HAZARD — READ BEFORE UN-IGNORING ANYTHING ────────────────────────
//! A real out-of-bounds GPU write WEDGES the Metal GPU (recovery = reboot). So every
//! test here is built to prove a guard REJECTS a bad shape, never to let a bad shape
//! reach the GPU:
//!   * The pure-CPU tests touch no Metal object at all.
//!   * The Metal tests allocate buffers ONLY. They never build a `BatchScope`, never
//!     encode, and never commit a command buffer. (`BatchScope` has no `Drop` impl, so
//!     an un-committed scope can never submit — but these tests don't create one.)
//!   * Tests marked `#[ignore]` encode a NOT-YET-FIXED bug and are expected to FAIL
//!     today. Un-ignore each one only in the commit that lands its guard.
//! Do not "fix" a failing test here by growing the fixture buffer. The buffer being
//! too small IS the scenario under test.

// ── PURE-CPU: the absorb kernel's write-index contract ───────────────────────────
//
// `ds4_kernel_glm_absorb_q8_0` (glm5_metal.rs:1917) writes:
//
//     out[((hh * out_stride + out_base + t) * out_dim + o]
//
// over the dispatch domain gid < nh * n_kv * out_dim, i.e.
//     hh in [0, nh)   t in [0, count)   o in [0, out_dim)
//
// so the highest element it can touch is
//     ((nh-1) * out_stride + out_base + count - 1) * out_dim + (out_dim - 1)
// and the capacity the destination MUST have (in f32 elements) is that plus one.
//
// `encode_glm_absorb_q8_0_into` (deferred.rs:4020) does NOT check this against
// `out_ring`. Its two siblings — `encode_glm_rms_norm_into` (deferred.rs:3834) and
// `encode_glm_rope_into` (deferred.rs:3871) — BOTH bound their destination. The absorb
// is the odd one out, and it is the only one of the three that writes a strided,
// multi-head span.

/// Element capacity `encode_glm_absorb_q8_0_into` requires of its `out_ring`.
/// Mirrors the kernel's index arithmetic exactly; keep in sync with
/// `glm5_metal.rs:1917`. This is the expression the missing `ensure!` must use.
fn absorb_required_out_elems(
    nh: usize,
    out_stride: usize,
    out_base: usize,
    count: usize,
    out_dim: usize,
) -> usize {
    ((nh - 1) * out_stride + out_base + count) * out_dim
}

#[test]
fn absorb_required_capacity_matches_kernel_max_index() {
    // Brute-force the kernel's index expression over a small domain and confirm the
    // closed form is exactly max_index + 1 — so a guard built on it cannot be off by
    // one in either direction (too tight => spurious rejections; too loose => the OOB
    // this whole file exists to prevent).
    for &nh in &[1usize, 2, 5] {
        for &out_stride in &[1usize, 4, 7] {
            for &out_base in &[0usize, 3] {
                for &count in &[1usize, 4] {
                    for &out_dim in &[1usize, 6] {
                        if count > out_stride {
                            continue; // not a shape the ring layout ever produces
                        }
                        let mut max_idx = 0usize;
                        for hh in 0..nh {
                            for t in 0..count {
                                for o in 0..out_dim {
                                    let idx = (hh * out_stride + out_base + t) * out_dim + o;
                                    max_idx = max_idx.max(idx);
                                }
                            }
                        }
                        let required =
                            absorb_required_out_elems(nh, out_stride, out_base, count, out_dim);
                        assert_eq!(
                            required,
                            max_idx + 1,
                            "closed form disagrees with kernel indices at \
                             nh={nh} out_stride={out_stride} out_base={out_base} \
                             count={count} out_dim={out_dim}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn absorb_prefill_under_mla_latent_overruns_the_placeholder_ring() {
    // THE LIVE INSTANCE (glm5_stream_metal.rs:2029/2032, `attention_prefill_batched`).
    //
    // `DS4_MLA_LATENT=1` shrinks the k_abs/v_abs rings to a 1-element placeholder
    // (glm5_stream_metal.rs:2689-2693) because "the latent path never references these
    // buffers". That is true of the two DECODE sites — both guard the absorb behind
    // `if latent_mode { .. } else { absorb_into(..) }` (2935 and 3014). The PREFILL
    // site has no such guard: it keys only off `use_cache = kb_tt == q8 && vb_tt == q8`
    // (2025) and calls the absorb unconditionally, writing a full nh*cap-strided span
    // into the 1-element ring.
    //
    // Representative GLM-5.2-ish shape; the conclusion is shape-independent (any
    // nh*cap*qk_nope >> 1).
    let (nh, cap, p, qk_nope) = (96usize, 4096usize, 3000usize, 128usize);
    let required =
        absorb_required_out_elems(nh, /*out_stride*/ cap, /*out_base*/ 0, p, qk_nope);
    let latent_placeholder_elems = 1usize;

    assert!(
        required > latent_placeholder_elems,
        "fixture no longer reproduces the scenario"
    );
    // Two orders of magnitude is an understatement: this is ~48 M f32 (~195 MB) written
    // into a 4-byte allocation, per layer, per prefill.
    assert!(
        required > 1_000_000,
        "required={required} elems — expected a massive overrun vs a 1-element ring"
    );

    // The guard that must exist in `encode_glm_absorb_q8_0_into`:
    assert!(
        required > latent_placeholder_elems,
        "encode_glm_absorb_q8_0_into must reject out_ring.n_elements={latent_placeholder_elems} \
         when the kernel will write {required} elements"
    );
}

#[test]
fn absorb_non_latent_prefill_shape_fits_its_ring() {
    // The counter-case: with the rings at their real size the same call is in-bounds,
    // so a capacity `ensure!` cannot regress the normal path. This is what stops the
    // fix from being written too tight.
    let (nh, cap, qk_nope, vhd) = (96usize, 4096usize, 128usize, 128usize);
    for p in [1usize, 199, 2999, cap] {
        let k_required = absorb_required_out_elems(nh, cap, 0, p, qk_nope);
        let k_ring = nh * cap * qk_nope;
        assert!(
            k_required <= k_ring,
            "k_abs: p={p} requires {k_required} > ring {k_ring}"
        );
        let v_required = absorb_required_out_elems(nh, cap, 0, p, vhd);
        let v_ring = nh * cap * vhd;
        assert!(
            v_required <= v_ring,
            "v_abs: p={p} requires {v_required} > ring {v_ring}"
        );
    }
}

#[test]
fn absorb_decode_append_shape_fits_its_ring() {
    // Decode appends `count` rows at `out_base = filled0` (glm5_stream_metal.rs:2949,
    // 3035). The tail row (filled0 + count == cap) is the tight case.
    let (nh, cap, qk_nope) = (96usize, 4096usize, 128usize);
    let ring = nh * cap * qk_nope;
    for (filled0, count) in [(0usize, 1usize), (199, 1), (cap - 1, 1), (0, cap)] {
        let required = absorb_required_out_elems(nh, cap, filled0, count, qk_nope);
        assert!(
            required <= ring,
            "decode append filled0={filled0} count={count} requires {required} > ring {ring}"
        );
    }
}

// ── PURE-CPU: comp-ring sizing agreement ─────────────────────────────────────────
//
// `comp_ring_rows` is `pub(crate)`, so it is mirrored here. Keep in sync with
// single_buffer_encoder.rs:742-747.
const DS4_MAX_CTX_ROWS: usize = 32768;
const DS4_MIN_COMPRESS_RATIO: usize = 4;

fn comp_ring_rows(raw_cap: u32) -> usize {
    (raw_cap as usize).max(DS4_MAX_CTX_ROWS / DS4_MIN_COMPRESS_RATIO + 8)
}

#[test]
fn comp_ring_rows_is_not_raw_cap() {
    // deferred.rs:7887 sizes the comp ring `raw_cap * head_dim * 4`, while every other
    // caller of the same pool+key uses `comp_ring_rows(raw_cap) * head_dim * 4`. The
    // comp ring holds COMPRESSED rows (one per `ratio` positions, up to
    // DS4_MAX_CTX_ROWS/ratio), which is a different quantity from the RAW KV ring size
    // `raw_cap` — conflating them is the sizing bug.
    //
    // This is currently MASKED by allocation order (prefill allocates the larger size
    // first and the pool hands the existing, larger buffer back), not by design. This
    // test pins the fact that the two expressions genuinely differ, so the mismatch
    // cannot be dismissed as a rename.
    let raw_cap = 128u32; // the bounded event-pipeline default
    assert_eq!(comp_ring_rows(raw_cap), 8200);
    assert!(
        comp_ring_rows(raw_cap) > raw_cap as usize,
        "comp_ring_rows({raw_cap}) must exceed raw_cap — otherwise deferred.rs:7887's \
         `raw_cap * head_dim` sizing would be harmless"
    );
    // 64x undersize at the documented default.
    assert_eq!(comp_ring_rows(raw_cap) / raw_cap as usize, 64);
}

// ── METAL (buffer allocation only — no encode, no commit) ────────────────────────

#[cfg(target_os = "macos")]
mod external_buffer {
    use ds4_metal::deferred::DeferredBuf;

    /// Allocate a real (tiny) Metal buffer. Buffer creation performs no GPU work and
    /// submits no command buffer, so this cannot wedge the GPU.
    fn tiny_buffer(bytes: u64) -> Option<metal::Buffer> {
        let device = metal::Device::system_default()?;
        Some(device.new_buffer(bytes, metal::MTLResourceOptions::StorageModeShared))
    }

    #[test]
    fn from_external_buffer_preserves_a_truthful_declaration() {
        // Baseline: the honest case must keep working. 64 bytes == 16 f32.
        let Some(buf) = tiny_buffer(64) else {
            eprintln!("no Metal device — skipping");
            return;
        };
        let db = DeferredBuf::from_external_buffer(buf, 16);
        assert_eq!(db.len(), 16);
        assert_eq!(db.buffer().length(), 64);
    }

    /// THE CRITICAL ENABLER (deferred.rs:576) — NOT YET FIXED, so this test FAILS today.
    ///
    /// `from_external_buffer` stores a CALLER-DECLARED `n_elements` and never validates
    /// it against the real `buffer().length()`. A 4-byte buffer can therefore masquerade
    /// as a multi-gigabyte view, and every downstream `ensure!(x.n_elements == ..)`
    /// passes — e.g. `encode_glm_mla_attn`'s `ensure!(k_abs.n_elements == nh*k_stride*
    /// qk_nope)` (deferred.rs:4088) is satisfied by the very re-declaration at
    /// glm5_stream_metal.rs:2035 that launders the 1-element DS4_MLA_LATENT placeholder
    /// back into an `nh*cap*qk_nope` view.
    ///
    /// NOTE FOR THE FIX: `n_elements` is overloaded across callers and there is NO single
    /// valid invariant for the existing constructor —
    ///   * f32 rings          -> bytes == 4 * n_elements
    ///   * q8_0 expert weights-> ~1.06 bytes/elem  (n_elements is a LOGICAL weight count)
    ///   * iq2_xxs experts    -> ~0.25 bytes/elem  (so even `n <= len` false-rejects)
    ///   * raw byte views     -> n_elements == bytes (deferred.rs:14307, `gate.len()`)
    /// So the fix is a NEW CHECKED f32 constructor (asserting `n * 4 <= buf.length()`)
    /// used by the f32-ring call sites — not a blanket check on this one. Retarget this
    /// test at that constructor when it lands. `deferred.rs:3602` is the model to copy:
    /// it derives `n` from `buf.length() / 4` and so cannot lie.
    #[test]
    #[ignore = "F2 not yet fixed: from_external_buffer accepts an over-declared n_elements; \
                un-ignore in the commit that adds the checked f32 constructor"]
    fn from_external_buffer_rejects_over_declared_f32_view() {
        // 4 bytes == exactly 1 f32 — the DS4_MLA_LATENT placeholder ring.
        let Some(buf) = tiny_buffer(4) else {
            eprintln!("no Metal device — skipping");
            return;
        };
        let real_bytes = buf.length();
        assert_eq!(real_bytes, 4);

        // Declare it as an nh*cap*qk_nope f32 view — the glm5_stream_metal.rs:2035 shape.
        let over_declared = 96usize * 4096 * 128; // ~48 M f32 == ~195 MB
        let db = DeferredBuf::from_external_buffer(buf, over_declared);

        // The invariant a checked f32 view must uphold. Today this ASSERTION FAILS,
        // which is the bug: a 4-byte allocation is presenting itself as a 195 MB view.
        assert!(
            (db.len() * std::mem::size_of::<f32>()) as u64 <= db.buffer().length(),
            "over-declared f32 view accepted: n_elements={} implies {} bytes but the \
             real buffer is only {} bytes — every downstream `ensure!(n_elements == ..)` \
             will now pass on a buffer that cannot hold the data",
            db.len(),
            db.len() * std::mem::size_of::<f32>(),
            db.buffer().length(),
        );
    }

    /// Under-declaring is legitimate and must stay legal: several call sites take a
    /// deliberate PREFIX view of a larger buffer (e.g. glm5_stream_metal.rs:1797 wraps a
    /// `kv_lora + qk_rope` projection as a `kv_lora` view; single_buffer_encoder.rs:2113
    /// declares 1 element of a full ring). A capacity fix that rejects these would break
    /// working code.
    #[test]
    fn from_external_buffer_allows_under_declared_prefix_view() {
        let Some(buf) = tiny_buffer(4096) else {
            eprintln!("no Metal device — skipping");
            return;
        };
        let db = DeferredBuf::from_external_buffer(buf, 1);
        assert!((db.len() * std::mem::size_of::<f32>()) as u64 <= db.buffer().length());
    }
}
