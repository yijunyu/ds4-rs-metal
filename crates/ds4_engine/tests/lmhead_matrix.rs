//! The lm_head (flag × model-quant) selection matrix: ALLOCATOR vs CONSUMER.
//!
//! SHAPE (the bug class this file exists to catch): **the code that decides which
//! lm_head tensor to KEEP and the code that decides which one to READ are in
//! different crates and derive their decision from the same env vars
//! independently.** When their predicates drift apart by even one conjunct, the
//! result is a wasted ~2 GB, a silently-wrong greedy token, or a panic.
//!
//! Precedent (all three already happened):
//!   * 0eccd8b37 — the allocator dropped the f32 lm_head whenever q4 was active,
//!     but a q4-on-disk model has no q8 tail, so the consumer
//!     (`tail_lm_head_batched`) had NEITHER f32 nor q8 → server panic.
//!   * 3f2215d11 — the follow-up "keep the f32" arm routed through
//!     `dequant_f32_simple`, which BAILS on Q4_0 → error at load instead.
//!   * (found 2026-07-14) `tail_lm_head_argmax` takes `want_q80` and ignores it,
//!     and never gates on `DS4_Q4_LMHEAD_FULL` → that escape hatch is inert.
//!
//! ── Why a reference model ──────────────────────────────────────────────────
//! The shipping ALLOCATOR is inlined in `ComposedModelWeights::from_views_impl`
//! (decode_step.rs ~455-556), which begins with `GgufFile::open(&manifest.path)`
//! — it cannot run without an ~86 GB model on disk. The shipping CONSUMERS are
//! inlined in `SingleBufferEncoder::tail_lm_head_{batched,argmax}`
//! (single_buffer_encoder.rs ~7438-7546), which need a live Metal dispatcher.
//! So neither side is directly callable here.
//!
//! `Alloc::resolve` / `Consumer::pick` below are pure restatements of those two
//! predicates, annotated with the file:line they mirror. The `src_*` tests then
//! assert the shipping source still contains each conjunct, so the model cannot
//! silently drift from the engine. THE MISSING SEAM (fix sketch): hoist both
//! predicates into one pure `ds4_engine::lmhead::plan(LmHeadFacts) -> LmHeadPlan`
//! that both sides call — then delete this model and import the real thing, and
//! every cell below becomes a direct unit test.
//!
//! These tests are CPU-ONLY: no Metal, no GPU, no model, no command buffer.
//! Nothing here may start a GPU context — a second Metal context can wedge the
//! GPU (recovery = reboot).
//!
//! Run:  cargo test -p ds4_engine --test lmhead_matrix
//!       cargo test -p ds4_engine --test lmhead_matrix -- --ignored   # unfixed
//!
//! Tests encoding a NOT-YET-FIXED cell are `#[ignore]`d and named `hazard_*`.
//! They are executable specifications of the intended fix: when the fix lands,
//! drop the `#[ignore]` and they become permanent regression guards.

use std::path::PathBuf;

// ───────────────────────── source access (no GPU, no model) ─────────────────────────

fn src(crate_dir: &str, file: &str) -> String {
    // CARGO_MANIFEST_DIR = crates/ds4_engine
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .join(crate_dir)
        .join("src")
        .join(file);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// The lm_head selection region of `from_views_impl`, cut at the next item so a
/// scan cannot bleed into unrelated code and pass spuriously.
fn alloc_region() -> String {
    let s = src("ds4_engine", "decode_step.rs");
    let start = s
        .find("let lm_head_is_q8 = ")
        .expect("lm_head selection region not found in decode_step.rs — renamed? update this test");
    let end = s[start..]
        .find("// Output-side HC fold weights")
        .expect("end of the lm_head selection region not found");
    s[start..start + end].to_string()
}

/// The body of `pub fn <name>` in single_buffer_encoder.rs, cut at the start of
/// the next item.
fn consumer_body(name: &str) -> String {
    let s = src("ds4_metal", "single_buffer_encoder.rs");
    let sig = format!("pub fn {name}");
    let at = s.find(&sig).unwrap_or_else(|| {
        panic!("`{sig}` not found in single_buffer_encoder.rs — renamed? update this test")
    });
    let rest = &s[at + sig.len()..];
    let end = ["\n    pub fn ", "\n    fn ", "\n    /// "]
        .iter()
        .filter_map(|m| rest.find(m))
        .min()
        .unwrap_or(rest.len());
    rest[..end].to_string()
}

// ───────────────────────── the matrix axes ─────────────────────────

/// The on-disk type of `output.weight`. Q8_0 is the stock DS4-V4-Flash head;
/// Q4_0 is what the offline re-quant tool (`requant_gguf_q8_0_to_q4_0`) emits
/// and what the memory-constrained Macs actually load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Disk {
    Q8,
    Q4,
}

/// Every env var that reaches an lm_head decision, plus the `lean` build switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Flags {
    /// `DS4_Q4_LMHEAD=1` — re-quantize a Q8_0 head to Q4_0 at load.
    q4_lmhead: bool,
    /// `DS4_Q4_LMHEAD_FULL=0` — escape hatch: force the f32 full-logits tail.
    q4_lmhead_full_off: bool,
    /// `DS4_Q8_LMHEAD=0` — revert the q8 tail to f32.
    q8_lmhead_off: bool,
    /// `DS4_Q8_0_ACT=1` — round-trip the activation through q8_0 before the matvec.
    q8_0_act: bool,
    /// `DS4_LOW_RAM=1`.
    low_ram: bool,
    /// `from_views_lean` (server/encoder path). `DS4_LEAN_WEIGHTS!=0`, default ON
    /// (ds4_server/src/lib.rs:145).
    lean: bool,
}

impl Flags {
    /// The server's shipping default: lean build, no overrides.
    fn server_default() -> Self {
        Self {
            lean: true,
            ..Default::default()
        }
    }
}

/// Which lm_head tensors the allocator LEAVES RESIDENT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Alloc {
    /// `ComposedModelWeights::lm_head` (~2.1 GB).
    f32_kept: bool,
    /// `ComposedModelWeights::lm_head_q8` (~562 MB, borrowed from the mmap).
    q8_kept: bool,
    /// `ComposedModelWeights::lm_head_q4` (~281 MB).
    q4_kept: bool,
}

/// Which tensor a consumer READS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pick {
    Q4,
    Q8,
    F32,
    /// The consumer's `assert!(!model.lm_head.is_empty(), ..)` fires.
    Panic,
}

impl Alloc {
    /// Mirrors `ComposedModelWeights::from_views_impl`, decode_step.rs ~455-556,
    /// followed by `DecodeRunner::free_dead_f32_weights`, decode_runner.rs ~289-297
    /// (which only runs on the encoder/session path, i.e. `lean`).
    fn resolve(disk: Disk, f: Flags) -> Self {
        let is_q8 = disk == Disk::Q8;
        let is_q4 = disk == Disk::Q4;

        // decode_step.rs:476 — the re-quant only applies to a Q8_0 source.
        let want_q4_requant = f.q4_lmhead && is_q8;
        // decode_step.rs:478-492
        let q4_kept = is_q4 || want_q4_requant;
        let q4_active = q4_kept;
        // decode_step.rs:495 — the q8 bytes are dropped when we re-quantized them.
        let q8_kept = is_q8 && !want_q4_requant;

        // decode_step.rs:502
        let low_ram = f.low_ram;
        // decode_step.rs:506-509
        let lean_lmhead = f.lean && is_q8 && !want_q4_requant && !f.q8_lmhead_off && !f.q8_0_act;
        // decode_step.rs:520-521.
        // NOTE the asymmetry this file exists to pin: `lean_lmhead` carries
        // `&& !q8_0_act`, `q4_full_tail` does NOT.
        let q4_full_tail = q4_active && !f.q4_lmhead_full_off;

        // decode_step.rs:522 — the drop condition.
        let mut f32_kept = !(q4_full_tail || (low_ram && is_q8) || lean_lmhead);

        // decode_runner.rs:291-297 — the encoder path frees the f32 afterwards.
        let lmhead_q8_active = q8_kept && !f.q8_lmhead_off && !f.q8_0_act;
        if f.lean && lmhead_q8_active {
            f32_kept = false;
        }

        Alloc {
            f32_kept,
            q8_kept,
            q4_kept,
        }
    }
}

/// Mirrors `SingleBufferEncoder::tail_lm_head_batched`,
/// single_buffer_encoder.rs:7438-7497 (the server's FULL-LOGITS / sampling tail).
fn pick_batched(a: Alloc, f: Flags) -> Pick {
    let want_q80 = f.q8_0_act; // single_buffer_encoder.rs:957
                               // :7451-7453
    if a.q4_kept && !want_q80 && !f.q4_lmhead_full_off {
        return Pick::Q4;
    }
    // :7471-7473
    if a.q8_kept && !want_q80 && !f.q8_lmhead_off {
        return Pick::Q8;
    }
    // :7485-7490
    if !a.f32_kept {
        return Pick::Panic;
    }
    Pick::F32
}

/// Mirrors `SingleBufferEncoder::tail_lm_head_argmax`,
/// single_buffer_encoder.rs:7502-7546 (the GREEDY tail).
fn pick_argmax(a: Alloc, f: Flags) -> Pick {
    // :7510 — NOTE: no `want_q80`, no `DS4_Q4_LMHEAD_FULL`. Bug found 2026-07-14.
    if a.q4_kept {
        return Pick::Q4;
    }
    // :7522-7523 — NOTE: no `want_q80` either (the batched sibling has it).
    if a.q8_kept && !f.q8_lmhead_off {
        return Pick::Q8;
    }
    // :7532-7537
    if !a.f32_kept {
        return Pick::Panic;
    }
    Pick::F32
}

/// The invariant both consumers must satisfy: whatever the consumer picks must
/// still be resident, and nothing resident should be dead weight.
fn tensor_present(a: Alloc, p: Pick) -> bool {
    match p {
        Pick::Q4 => a.q4_kept,
        Pick::Q8 => a.q8_kept,
        Pick::F32 => a.f32_kept,
        Pick::Panic => false,
    }
}

// ───────────────────────── cells that are CORRECT (lock them) ─────────────────────────

/// Q8-on-disk, server defaults: lean drops the f32, both tails read q8.
#[test]
fn cell_q8_disk_server_default_is_coherent() {
    let f = Flags::server_default();
    let a = Alloc::resolve(Disk::Q8, f);
    assert_eq!(
        a,
        Alloc {
            f32_kept: false,
            q8_kept: true,
            q4_kept: false
        }
    );
    assert_eq!(pick_batched(a, f), Pick::Q8);
    assert_eq!(pick_argmax(a, f), Pick::Q8);
}

/// Q4-on-disk, server defaults: the q4 full-logits tail serves both, ~281 MB.
/// This is the whole point of the q4-on-disk path and it works.
#[test]
fn cell_q4_disk_server_default_is_coherent() {
    let f = Flags::server_default();
    let a = Alloc::resolve(Disk::Q4, f);
    assert_eq!(
        a,
        Alloc {
            f32_kept: false,
            q8_kept: false,
            q4_kept: true
        }
    );
    assert_eq!(pick_batched(a, f), Pick::Q4);
    assert_eq!(pick_argmax(a, f), Pick::Q4);
}

/// `DS4_Q8_LMHEAD=0` on a q8 model: the allocator must KEEP the f32 because both
/// tails will ask for it. This is the pair 0eccd8b37 got right.
#[test]
fn cell_q8_disk_q8_lmhead_off_keeps_f32_for_both_tails() {
    let f = Flags {
        q8_lmhead_off: true,
        ..Flags::server_default()
    };
    let a = Alloc::resolve(Disk::Q8, f);
    assert!(
        a.f32_kept,
        "DS4_Q8_LMHEAD=0 selects the f32 tail — the f32 must survive"
    );
    assert_eq!(pick_batched(a, f), Pick::F32);
    assert_eq!(pick_argmax(a, f), Pick::F32);
}

/// `DS4_Q4_LMHEAD=1` on a q8 model (load-time re-quant): q8 is dropped, q4 serves.
#[test]
fn cell_q8_disk_q4_requant_is_coherent() {
    let f = Flags {
        q4_lmhead: true,
        ..Flags::server_default()
    };
    let a = Alloc::resolve(Disk::Q8, f);
    assert_eq!(
        a,
        Alloc {
            f32_kept: false,
            q8_kept: false,
            q4_kept: true
        }
    );
    assert_eq!(pick_batched(a, f), Pick::Q4);
    assert_eq!(pick_argmax(a, f), Pick::Q4);
}

/// Every consumer's pick must be resident, for every cell in the matrix that we
/// have NOT explicitly recorded as broken. The `KNOWN_BROKEN` list is the point:
/// it makes the bug set an asserted fact, so this test fails the moment someone
/// FIXES a cell (drop it from the list) or ADDS one (a new disagreement appears).
#[test]
fn matrix_only_the_known_cells_disagree() {
    // Cells where a consumer reads a tensor the allocator did not keep. Each is
    // a PANIC (the consumer's `assert!` fires). They collapse to three roots:
    const KNOWN_BROKEN: &[&str] = &[
        // ── R1 (12 cells, FINDING 1) — `q4_full_tail` (decode_step.rs:520) lacks
        // the `&& DS4_Q8_0_ACT != "1"` conjunct its sibling `lean_lmhead` (:506)
        // carries, so the allocator drops the f32 for a q4 tail that
        // `tail_lm_head_batched`'s `use_q4` (:7451, `&& !want_q80`) then refuses.
        // A q4 model has no q8 tail → nothing left to serve full logits.
        "Q4/q4_lmhead+q8_0_act+low_ram:batched",
        "Q4/q4_lmhead+q8_0_act:batched",
        "Q4/q4_lmhead+q8_lmhead_off+q8_0_act+low_ram:batched",
        "Q4/q4_lmhead+q8_lmhead_off+q8_0_act:batched",
        "Q4/q8_0_act+low_ram:batched",
        "Q4/q8_0_act:batched",
        "Q4/q8_lmhead_off+q8_0_act+low_ram:batched",
        "Q4/q8_lmhead_off+q8_0_act:batched",
        "Q8/q4_lmhead+q8_0_act+low_ram:batched",
        "Q8/q4_lmhead+q8_0_act:batched",
        "Q8/q4_lmhead+q8_lmhead_off+q8_0_act+low_ram:batched",
        "Q8/q4_lmhead+q8_lmhead_off+q8_0_act:batched",
        // ── R2 (4 cells, FINDING 2) — the `low_ram && lm_head_is_q8` term
        // (decode_step.rs:522) does not know the q8 was ALREADY re-quantized away
        // by `want_q4_requant` (:495 empties `lm_head_q8`). `lean_lmhead` guards
        // itself with `&& !want_q4_requant`; this term does not. So the
        // documented low-RAM combo (DS4_LOW_RAM=1 + DS4_Q4_LMHEAD=1, see the
        // `lm_head_q4` doc comment at :372) PLUS the DS4_Q4_LMHEAD_FULL=0 escape
        // hatch drops the f32 AND the q8 AND declines the q4 → nothing left.
        "Q8/q4_lmhead+q4_lmhead_full_off+low_ram:batched",
        "Q8/q4_lmhead+q4_lmhead_full_off+q8_0_act+low_ram:batched",
        "Q8/q4_lmhead+q4_lmhead_full_off+q8_lmhead_off+low_ram:batched",
        "Q8/q4_lmhead+q4_lmhead_full_off+q8_lmhead_off+q8_0_act+low_ram:batched",
        // ── R3 (10 cells) — DS4_LOW_RAM=1 on a q8 model drops the f32 while the
        // other flag the operator set (DS4_Q8_LMHEAD=0 / DS4_Q8_0_ACT=1) selects
        // the f32 tail. The assert message NAMES this remedy ("unset one of
        // them"), so these are loud config traps rather than silent bugs — but
        // they are still allocator/consumer disagreements and belong in the map.
        "Q8/q4_lmhead_full_off+q8_0_act+low_ram:batched",
        "Q8/q4_lmhead_full_off+q8_lmhead_off+low_ram:argmax",
        "Q8/q4_lmhead_full_off+q8_lmhead_off+low_ram:batched",
        "Q8/q4_lmhead_full_off+q8_lmhead_off+q8_0_act+low_ram:argmax",
        "Q8/q4_lmhead_full_off+q8_lmhead_off+q8_0_act+low_ram:batched",
        "Q8/q8_0_act+low_ram:batched",
        "Q8/q8_lmhead_off+low_ram:argmax",
        "Q8/q8_lmhead_off+low_ram:batched",
        "Q8/q8_lmhead_off+q8_0_act+low_ram:argmax",
        "Q8/q8_lmhead_off+q8_0_act+low_ram:batched",
    ];

    let mut broken: Vec<String> = Vec::new();
    for &disk in &[Disk::Q8, Disk::Q4] {
        for bits in 0u8..32 {
            let f = Flags {
                q4_lmhead: bits & 1 != 0,
                q4_lmhead_full_off: bits & 2 != 0,
                q8_lmhead_off: bits & 4 != 0,
                q8_0_act: bits & 8 != 0,
                low_ram: bits & 16 != 0,
                lean: true, // the server path; the only one that ships
            };
            let a = Alloc::resolve(disk, f);
            let mut name = String::new();
            for (on, s) in [
                (f.q4_lmhead, "q4_lmhead"),
                (f.q4_lmhead_full_off, "q4_lmhead_full_off"),
                (f.q8_lmhead_off, "q8_lmhead_off"),
                (f.q8_0_act, "q8_0_act"),
                (f.low_ram, "low_ram"),
            ] {
                if on {
                    if !name.is_empty() {
                        name.push('+');
                    }
                    name.push_str(s);
                }
            }
            if name.is_empty() {
                name.push_str("default");
            }
            let disk_s = if disk == Disk::Q8 { "Q8" } else { "Q4" };
            for (tail, p) in [
                ("batched", pick_batched(a, f)),
                ("argmax", pick_argmax(a, f)),
            ] {
                if !tensor_present(a, p) {
                    broken.push(format!("{disk_s}/{name}:{tail}"));
                }
            }
        }
    }
    let mut expected: Vec<String> = KNOWN_BROKEN.iter().map(|s| s.to_string()).collect();
    expected.sort();
    broken.sort();
    assert_eq!(
        broken, expected,
        "the set of allocator/consumer disagreements changed.\n\
         If you FIXED a cell, drop it from KNOWN_BROKEN.\n\
         If a NEW cell appeared, you introduced a disagreement.\n\
         got={broken:#?}\nexpected={expected:#?}"
    );
}

// ───────────────────────── FINDING 1: q4 × DS4_Q8_0_ACT → panic ─────────────────────────

/// HAZARD (unfixed, TOP) — `q4_full_tail` (decode_step.rs:520) is
/// `q4_active && DS4_Q4_LMHEAD_FULL != "0"`. Its sibling `lean_lmhead` (:506)
/// additionally carries `&& DS4_Q8_0_ACT != "1"`. The consumer
/// `tail_lm_head_batched`'s `use_q4` (single_buffer_encoder.rs:7451) DOES carry
/// `&& !want_q80`. So on a q4-on-disk model with `DS4_Q8_0_ACT=1` the allocator
/// drops the f32 for a q4 tail the consumer then refuses to take, and there is
/// no q8 tail on a q4 model → the `assert!` at :7485 fires.
///
/// This is 0eccd8b37 REGRESSED through a different conjunct, and it ships:
/// `DS4_Q8_0_ACT=1` is an operator-selectable toggle in the Mac app's advisor
/// (apps/Ds4LocalLLM/vendor/gfc-core/src/examples.rs:324, `env("q8_on", ...)`),
/// and q4-on-disk is the memory-constrained production head.
#[test]
#[ignore = "unfixed: q4_full_tail lacks the `&& DS4_Q8_0_ACT != \"1\"` guard its \
            lean_lmhead sibling has — server full-logits path panics"]
fn hazard_q4_disk_plus_q8_0_act_must_not_drop_the_f32() {
    let f = Flags {
        q8_0_act: true,
        ..Flags::server_default()
    };
    let a = Alloc::resolve(Disk::Q4, f);
    assert_ne!(
        pick_batched(a, f),
        Pick::Panic,
        "q4-on-disk + DS4_Q8_0_ACT=1: allocator dropped the f32 (q4_full_tail ignored \
         DS4_Q8_0_ACT) but tail_lm_head_batched's use_q4 requires !want_q80, and a q4 \
         model has no q8 tail → assert fires. This is 0eccd8b37 all over again."
    );
}

/// Same cell reached from a Q8 model via the load-time re-quant flag.
#[test]
#[ignore = "unfixed: same root cause as hazard_q4_disk_plus_q8_0_act_must_not_drop_the_f32"]
fn hazard_q4_requant_plus_q8_0_act_must_not_drop_the_f32() {
    let f = Flags {
        q4_lmhead: true,
        q8_0_act: true,
        ..Flags::server_default()
    };
    let a = Alloc::resolve(Disk::Q8, f);
    assert_ne!(
        pick_batched(a, f),
        Pick::Panic,
        "DS4_Q4_LMHEAD=1 + DS4_Q8_0_ACT=1 panics"
    );
}

// ───────────────── FINDING 2: LOW_RAM defeats the DS4_Q4_LMHEAD_FULL=0 hatch ─────────────────

/// HAZARD (unfixed) — `lean_lmhead` (decode_step.rs:506) guards itself with
/// `&& !want_q4_requant`, because the re-quant path (:495) has ALREADY emptied
/// `lm_head_q8` and so there is no q8 tail to justify dropping the f32. The
/// `(low_ram && lm_head_is_q8)` term in the very next line (:522) has no such
/// guard — `lm_head_is_q8` describes the ON-DISK type, not whether the q8 bytes
/// still exist.
///
/// So `DS4_LOW_RAM=1 + DS4_Q4_LMHEAD=1` (the exact combo the `lm_head_q4` doc
/// comment at :372 advertises: "Re-quantized block_q4_0 bytes for the LM head
/// (DS4_LOW_RAM + DS4_Q4_LMHEAD)") together with the `DS4_Q4_LMHEAD_FULL=0`
/// escape hatch drops the f32 (via low_ram), has no q8 (re-quanted away), and
/// declines the q4 (hatch) → `tail_lm_head_batched` asserts.
///
/// i.e. the escape hatch for FINDING 1 is itself defeated on the low-RAM
/// configuration that needs it most.
#[test]
#[ignore = "unfixed: (low_ram && lm_head_is_q8) ignores want_q4_requant, so \
            DS4_LOW_RAM=1 + DS4_Q4_LMHEAD=1 + DS4_Q4_LMHEAD_FULL=0 panics"]
fn hazard_low_ram_plus_q4_requant_plus_full_off_must_not_drop_the_f32() {
    let f = Flags {
        q4_lmhead: true,
        q4_lmhead_full_off: true,
        low_ram: true,
        ..Flags::server_default()
    };
    let a = Alloc::resolve(Disk::Q8, f);
    assert!(
        !(a.q8_kept || a.q4_kept && !f.q4_lmhead_full_off),
        "precondition: this cell has no quantized tail available"
    );
    assert_ne!(
        pick_batched(a, f),
        Pick::Panic,
        "DS4_LOW_RAM=1 + DS4_Q4_LMHEAD=1 + DS4_Q4_LMHEAD_FULL=0: the f32 was dropped by the \
         `low_ram && lm_head_is_q8` term even though want_q4_requant had already emptied the \
         q8 — mirror lean_lmhead's `&& !want_q4_requant` guard onto it."
    );
}

/// The source statement of FINDING 2: the two adjacent drop-terms must agree
/// about `want_q4_requant`.
#[test]
#[ignore = "unfixed: the `low_ram && lm_head_is_q8` drop-term ignores want_q4_requant"]
fn hazard_src_low_ram_drop_term_considers_want_q4_requant() {
    let region = alloc_region();
    let at = region
        .find("let lm_head = if ")
        .expect("the lm_head drop condition is gone");
    let end = region[at..]
        .find('{')
        .expect("unterminated lm_head drop condition");
    let cond = &region[at..at + end];
    assert!(
        cond.contains("low_ram && lm_head_is_q8 && !want_q4_requant"),
        "the drop condition's low_ram term still keys off the ON-DISK type; `want_q4_requant` \
         empties lm_head_q8 (decode_step.rs:495), so `lm_head_is_q8` no longer implies a q8 \
         tail exists. condition was: {cond}"
    );
}

/// The sanctioned workaround for the cell above must keep working: with
/// `DS4_Q4_LMHEAD_FULL=0` the allocator keeps the f32 (dequant q4→f32) and the
/// batched tail takes it with want_q80 honoured. Locks the 3f2215d11 fix.
#[test]
fn cell_q4_disk_full_off_plus_q8_0_act_is_served_by_f32() {
    let f = Flags {
        q4_lmhead_full_off: true,
        q8_0_act: true,
        ..Flags::server_default()
    };
    let a = Alloc::resolve(Disk::Q4, f);
    assert!(
        a.f32_kept,
        "DS4_Q4_LMHEAD_FULL=0 must keep the f32 (3f2215d11)"
    );
    assert_eq!(pick_batched(a, f), Pick::F32);
}

/// The two sibling predicates must agree about `DS4_Q8_0_ACT`. This is the
/// source-level statement of FINDING 1 — it fails while the conjunct is missing.
#[test]
#[ignore = "unfixed: the DS4_Q8_0_ACT conjunct is missing from q4_full_tail"]
fn hazard_src_q4_full_tail_considers_q8_0_act() {
    let region = alloc_region();
    let at = region
        .find("let q4_full_tail = q4_active")
        .expect("q4_full_tail not found");
    // The predicate ends at the `;` that terminates the `let`.
    let end = region[at..]
        .find(';')
        .expect("unterminated q4_full_tail let");
    let pred = &region[at..at + end];
    assert!(
        pred.contains("DS4_Q8_0_ACT"),
        "q4_full_tail does not consider DS4_Q8_0_ACT, but tail_lm_head_batched's `use_q4` \
         requires !want_q80 — the allocator drops an f32 the consumer needs. \
         predicate was: {pred}"
    );
}

// ───────────────────────── source-scan: keep the model honest ─────────────────────────

/// The allocator's sibling predicate `lean_lmhead` DOES carry the DS4_Q8_0_ACT
/// conjunct. If this ever stops being true, FINDING 1 is no longer an asymmetry
/// (it becomes a symmetric hole) and the model above must be re-derived.
#[test]
fn src_lean_lmhead_considers_q8_0_act() {
    let region = alloc_region();
    let at = region
        .find("let lean_lmhead = lean")
        .expect("lean_lmhead not found");
    let end = region[at..]
        .find(';')
        .expect("unterminated lean_lmhead let");
    let pred = &region[at..at + end];
    assert!(
        pred.contains("DS4_Q8_0_ACT"),
        "lean_lmhead lost its DS4_Q8_0_ACT conjunct — the q8 lean path will now drop an f32 \
         that tail_lm_head_batched needs under want_q80. predicate was: {pred}"
    );
    assert!(
        pred.contains("DS4_Q8_LMHEAD"),
        "lean_lmhead lost its DS4_Q8_LMHEAD conjunct"
    );
}

/// Strip `//` line comments, so a source lint asserts about CODE and not about prose that
/// merely mentions the symbol it is banning.
fn code_only(s: &str) -> String {
    s.lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The q4-on-disk `else if q4_active` arm must dequant from the q4 BLOCKS, never
/// through `dequant_f32_simple` (which bails on Q4_0). Locks 3f2215d11.
///
/// This guard was itself broken and failed against correct source, which is worse than not
/// having it: a lint that can never pass cannot catch the regression it was written for.
/// Two bugs, both in the extraction rather than in decode_step.rs:
///   1. `region.find("} else if q4_active {")` matched the FIRST of two identical markers —
///      the eprintln branch inside the drop-f32 block — not the keep-f32 arm below it;
///   2. the ban on `dequant_f32_simple` then matched that symbol inside a COMMENT
///      ("dequant_f32_simple bails on Q4_0"), so it fired on source that never calls it.
/// Anchor on the LAST marker (the real arm) and compare against comment-stripped code.
#[test]
fn src_q4_f32_arm_dequants_from_q4_blocks() {
    let region = alloc_region();
    let at = region.rfind("} else if q4_active {").expect(
        "the q4 keep-f32 arm is gone from decode_step.rs — did DS4_Q4_LMHEAD_FULL=0 \
                 stop being an escape hatch?",
    );
    let arm = &region[at..];
    let end = arm.find("} else {").unwrap_or(arm.len());
    let arm = code_only(&arm[..end]);

    // Discrimination guard: if the anchor ever lands on the eprintln branch again, the arm
    // has no dequant at all and both assertions below would be meaningless.
    assert!(
        arm.contains("lm_head_q4") && arm.contains("extend_from_slice"),
        "extracted the wrong arm — this is the drop-f32/eprintln branch, not the keep-f32 \
         escape hatch. Arm was:\n{arm}"
    );
    assert!(
        arm.contains("dequant_q4_0_block"),
        "the q4 keep-f32 arm no longer dequants from q4 blocks (3f2215d11): \
         dequant_f32_simple BAILS on Q4_0, so this would error at load"
    );
    assert!(
        !arm.contains("dequant_f32_simple"),
        "the q4 keep-f32 arm routes through dequant_f32_simple again — it bails on Q4_0 \
         (the exact 3f2215d11 regression)"
    );
}

/// `tail_lm_head_batched`'s q4 and q8 branches must both stay gated on
/// `!want_q80` — that is what makes the allocator's missing conjunct a panic
/// rather than a silent numerics change. If a fix instead makes the CONSUMER
/// accept q4 under want_q80, this test should be updated deliberately (and the
/// numerics of skipping the activation round-trip argued), not by accident.
#[test]
fn src_batched_tail_gates_both_quant_paths_on_want_q80() {
    let body = consumer_body("tail_lm_head_batched");
    let q4_at = body.find("let use_q4 = ").expect("use_q4 not found");
    let q4_end = body[q4_at..].find(';').expect("unterminated use_q4");
    assert!(
        body[q4_at..q4_at + q4_end].contains("!want_q80"),
        "tail_lm_head_batched's use_q4 no longer checks want_q80 — re-derive lmhead_matrix"
    );
    let q8_at = body.find("let use_q8 = ").expect("use_q8 not found");
    let q8_end = body[q8_at..].find(';').expect("unterminated use_q8");
    assert!(
        body[q8_at..q8_at + q8_end].contains("!want_q80"),
        "tail_lm_head_batched's use_q8 no longer checks want_q80 — re-derive lmhead_matrix"
    );
}

/// HAZARD (unfixed, known — found 2026-07-14, recorded here so the matrix is
/// complete): `tail_lm_head_argmax` takes `want_q80` and never reads it, and its
/// q4 branch never consults `DS4_Q4_LMHEAD_FULL`. Consequences:
///   * `DS4_Q4_LMHEAD_FULL=0` keeps ~2 GB of f32 that greedy decode never reads;
///   * greedy decode returns the q4 argmax while the operator asked for the f32 tail;
///   * `DS4_Q8_0_ACT=1` is silently inert at the greedy lm_head on q8 models too,
///     while its batched sibling honours it — the two tails disagree numerically.
#[test]
#[ignore = "unfixed: tail_lm_head_argmax ignores its want_q80 arg and DS4_Q4_LMHEAD_FULL"]
fn hazard_argmax_tail_honours_want_q80_and_q4_full_flag() {
    let body = consumer_body("tail_lm_head_argmax");
    assert!(
        body.contains("DS4_Q4_LMHEAD_FULL"),
        "tail_lm_head_argmax's q4 branch does not consult DS4_Q4_LMHEAD_FULL, so the escape \
         hatch is inert on greedy decode (~2 GB f32 kept and never read)"
    );
    let q4_at = body
        .find("lm_head_q4.is_empty()")
        .expect("q4 branch not found");
    let head = &body[..q4_at];
    assert!(
        head.contains("want_q80") || body[q4_at..].contains("want_q80"),
        "tail_lm_head_argmax takes `want_q80` and never reads it — the q8_0 activation \
         round-trip is silently skipped on the greedy tail while tail_lm_head_batched \
         applies it"
    );
}

/// A dropped-f32 panic must name a remedy the operator can actually apply. On a
/// q4-on-disk model the batched tail's assert says "(DS4_Q8_LMHEAD=0 or
/// DS4_Q8_0_ACT=1) — unset one of them", but a q4 model has NO q8 tail: unsetting
/// DS4_Q8_LMHEAD changes nothing, and the real remedy (DS4_Q4_LMHEAD_FULL=0, or
/// unset DS4_Q8_0_ACT) is not mentioned.
#[test]
#[ignore = "unfixed: the batched tail's assert names a remedy that does not apply to q4 models"]
fn hazard_batched_tail_panic_names_the_q4_remedy() {
    let body = consumer_body("tail_lm_head_batched");
    let at = body
        .find("f32 lm_head was dropped")
        .expect("the batched tail assert is gone");
    // The message literal ends at the `);` that closes the assert!.
    let rest = &body[at..];
    let msg = &rest[..rest.find(");").unwrap_or(rest.len())];
    assert!(
        msg.contains("DS4_Q4_LMHEAD_FULL"),
        "the assert fires for q4-on-disk models too (see \
         hazard_q4_disk_plus_q8_0_act_must_not_drop_the_f32) but only names q8 flags: {msg}"
    );
}

// ───────────────────────── flag dialect ─────────────────────────

/// Every lm_head flag is read with a raw `== Some("1")` / `!= Some("0")` compare
/// rather than `ds4_engine::env_flags::flag_enabled`, which this repo landed as
/// the ONE place to decide what a DS4_* boolean means. Consequence:
/// `DS4_Q4_LMHEAD=true` is silently a no-op, and `DS4_Q8_LMHEAD=false` silently
/// leaves the q8 tail ON — both read backwards to the documented dialect.
/// (See tests/env_flag_semantics.rs in ds4_metal for the general lint.)
#[test]
#[ignore = "unfixed: lm_head flags bypass env_flags::flag_enabled"]
fn hazard_lmhead_flags_use_the_shared_flag_helper() {
    let region = alloc_region();
    assert!(
        !region.contains("ok().as_deref() == Some(\"1\")")
            && !region.contains("ok().as_deref() != Some(\"0\")"),
        "the lm_head selection region hand-rolls its boolean flag parsing; route it through \
         ds4_engine::env_flags::flag_enabled so DS4_Q4_LMHEAD=true / DS4_Q8_LMHEAD=false \
         mean what the docs say"
    );
}
