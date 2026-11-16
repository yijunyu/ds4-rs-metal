//! A whole token through `v41_step::decode_step`, on the exports that are here.
//!
//! `v41_forward` is the bit-exact gate, and it compares against a stage dump
//! recorded on one specific single-file export. That file is not on this
//! machine, so that gate SKIPS here — which means the extraction of the walk
//! out of that test needed a check that does not depend on it.
//!
//! This is that check, and it is deliberately about different things:
//!
//! * the walk completes all forty layers on a **split** export, which the old
//!   one could not read at all;
//! * the logits are finite, non-degenerate and plausibly scaled;
//! * the caches grow across positions, so the second token carried state;
//! * the two exports of the same model agree on the top token, which is a real
//!   cross-quantisation check rather than a self-comparison.
//!
//! What it is NOT is a parity claim. Only `v41_forward` can make one, and only
//! where its model is mounted.
#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::V41Bridge;
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use ds4_metal::v41_step::{self, V41State, N_LAYER};
use std::path::PathBuf;

/// How many positions to walk. Two by default, because the Q2-imatrix export
/// lives on a USB volume where a token costs ~450 s; `DS4_V41_POSITIONS` raises
/// it for the NVMe shard set, where a warm token is ~8 s.
fn positions_run() -> usize {
    std::env::var("DS4_V41_POSITIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(2)
}

/// The reference's own dump, for the export the fixtures were recorded on.
/// Column 2 is its argmax at that position.
const REF_POSITIONS: &str = include_str!("v41_ref/france_meander_positions.tsv");

/// What the reference predicted at this position, if the dump goes that far.
///
/// Not a parity target: it is a DIFFERENT export of the model, so disagreement
/// is expected and the rate is the signal. A run that matched nothing would say
/// the port is broken; one that matched most says it is tracking the model.
fn reference_argmax(pos: usize) -> Option<u32> {
    REF_POSITIONS.lines().nth(pos).and_then(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        f.get(2).and_then(|v| v.parse().ok())
    })
}

fn iq1s_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

fn q2_path() -> PathBuf {
    std::env::var("DS4_V41_GGUF").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(
            "/Volumes/Data/deepseek-v41-1017-experiment/\
             DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf",
        )
    })
}

/// One position of a within-process A/B: the clock, and the mechanism counters
/// that say whether the arm it was taken on actually differed.
struct AbRow {
    pos: u32,
    arm: &'static str,
    ms: f64,
    bytes_up: u64,
    out_recycled: u64,
    out_allocs: u64,
    expert_hits: u64,
    /// The dispatch total, which is the fourth observable. An arm that removes
    /// a kernel population -- `DS4_V41_BF16_SKIP` removes 793 of 3002 -- leaves
    /// bytes, recycles and expert hits all identical to the control, so without
    /// this the run reads as "the arms may never have differed".
    dispatches: u64,
    /// The budget, so an arm's effect can be attributed rather than only sized.
    out_alloc_ms: f64,
    upload_ms: f64,
    encode_ms: f64,
    gpu_ms: f64,
    drain_ms: f64,
}

struct Run {
    argmax: Vec<u32>,
    top: Vec<f32>,
    report: v41_step::StepReport,
    /// The last position's command-buffer attribution, which is the steady state.
    by_site: Vec<(&'static str, u64)>,
    by_site_ns: Vec<u64>,
    command_buffers: u64,
    /// Host-side charges, counted apart from command buffers since neither is the other.
    host_charges: u64,
    /// How many output allocations came from the recycling pool, and how many
    /// there were. A bit-identity gate on the pool has to assert the first, or
    /// it compares a pool that never ran.
    out_recycled: u64,
    out_allocs: u64,
    /// And what the pool was still holding at the last position, so a gate can
    /// assert that eviction ran rather than assume the cap bound.
    out_pool_keys: u64,
    out_pool_bytes: u64,
    /// The dispatch total at the last position, which is how an arm that is
    /// meant to ADD dispatches proves it did.
    dispatches: u64,
}

/// The pread counters for THIS export, not for the process.
///
/// `PREAD_TAKEN`/`PREAD_DECLINED` are process-global and cumulative, so a second export's
/// line read "1440 taken, 0 declined" while 720 of those were the previous export's. That
/// is how an armed-ness assertion came to pass in a run where every read of this export
/// came from another file's descriptors: the cumulative total cannot distinguish the two,
/// and the only field that could was the span count. A delta against a baseline taken
/// before the walk makes the numbers mean what they are read as.
fn pread_delta(bridge: &V41Bridge, base: (usize, u64, u64)) -> (usize, u64, u64) {
    let (spans, taken, declined) = bridge.pread_stats();
    (spans, taken - base.1, declined - base.2)
}

fn check_run(label: &str, out: &[f32], shape: &V41Shape, pos: u32) -> (u32, f32) {
    assert_eq!(out.len() as u32, shape.n_vocab, "{label}: wrong logit count");
    let finite = out.iter().filter(|v| v.is_finite()).count();
    assert_eq!(finite, out.len(), "{label} position {pos}: {} non-finite logits", out.len() - finite);
    let argmax = out
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap();
    let top = out[argmax as usize];
    let mean = out.iter().map(|v| *v as f64).sum::<f64>() / out.len() as f64;
    let spread = out.iter().fold(f32::MIN, |m, v| m.max(*v)) - out.iter().fold(f32::MAX, |m, v| m.min(*v));
    let against = match reference_argmax(pos as usize) {
        Some(r) if r == argmax => format!(", reference {r} MATCH"),
        Some(r) => format!(", reference {r}"),
        None => String::new(),
    };
    eprintln!(
        "{label} position {pos}: argmax {argmax}, top {top:.4}, mean {mean:.4}, \
         spread {spread:.4}{against}"
    );
    // A collapsed distribution is what a dead stage looks like: every logit the
    // same, or the top one indistinguishable from the mean.
    //
    // NOT bypassed for `DS4_V41_NO_WAIT=1`. Bypassing it was the first thing I
    // tried and it was backwards: this guard firing at position 0 is what makes
    // that flag a READBACK DETECTOR rather than a broken arm.
    assert!(spread > 1.0, "{label} position {pos}: the logits span only {spread}, which is degenerate");
    assert!(
        (top as f64 - mean) > 1.0,
        "{label} position {pos}: the top logit is not above the mean, so nothing was selected"
    );
    (argmax, top)
}

fn run_single(label: &str, path: &std::path::Path, tokens: &[i32]) -> Option<Run> {
    if !path.is_file() {
        eprintln!("SKIP {label}: no file at {}", path.display());
        return None;
    }
    let g = GgufFile::open(path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    // The mapping is declared BEFORE the bridge on purpose. `register_model`
    // stores a raw (pointer, length) and `weight_buffer` caches no-copy
    // `MTLBuffer` windows into it for the bridge's lifetime, so the bridge must
    // be destroyed while the mapping is still valid. Rust drops in reverse
    // declaration order, so this order -- and not the reverse, which is what
    // the first version of this did while claiming otherwise in its own SAFETY
    // note -- is what makes that true.
    let map = ds4_engine::layer_view::MmapSource::open(path).expect("mmap");
    let bytes = map.as_slice();
    let bridge = V41Bridge::open().ok()?;
    // SAFETY: `bridge` is declared after `map`, so it drops first and no cached
    // window outlives the mapping it points into.
    unsafe { bridge.register_model(bytes) };
    // Arm the pread fast path for this export too. A single-file export IS the whole
    // mapping, so `add_gguf_span`'s "the span's length must BE the file's length" check
    // passes here by construction -- and pairing the slice with its OWN path is the thing
    // that makes the read correct, which is not something the walk could take on trust:
    // before `register_model` learned to forget stale spans, this export's reads were
    // served from the previous one's file descriptors.
    let armed = unsafe { bridge.register_mapping_file(bytes, path) };
    assert!(armed, "{label}: the pread span did not arm for a single-file export");
    let pread_base = bridge.pread_stats();
    let source = V41Source::Single { g: &g, bytes };
    // Opened before the loop, read INSIDE it: the engram is 48 cold hashed
    // rows a token off an uncached descriptor, and prefetching them out here --
    // which is what this harness used to do -- took that cost out of the step
    // being timed below.
    let mut engram = ds4_engine::engram::EngramReader::open_single(&g, path)
        .expect("the engram reader over this export");
    let mut state = V41State::new(&shape);
    let mut pre = Vec::new();
    let mut r = Run {
        argmax: Vec::new(),
        top: Vec::new(),
        report: Default::default(),
        by_site: Vec::new(),
        by_site_ns: Vec::new(),
        command_buffers: 0,
        host_charges: 0,
        out_recycled: 0,
        out_allocs: 0,
        out_pool_keys: 0,
        out_pool_bytes: 0,
        dispatches: 0,
    };
    for pos in 0..tokens.len() as u32 {
        bridge.reset_cost();
        let started = std::time::Instant::now();
        let (out, report) = v41_step::decode_step(
            &bridge, &source, &shape, &mut state, 0, pos, tokens[pos as usize],
            &mut engram, &mut pre, &mut (), true,
        )
        .unwrap_or_else(|e| panic!("{label} position {pos}: {e}"));
        // Reported, never as a decode rate: every stage commits its own command
        // buffer and blocks, and on a cold mapping the time is dominated by page
        // faults from wherever the file lives. That is the interesting part --
        // the same walk over the same model takes very different times from a
        // USB volume and from internal NVMe.
        bridge.close_cost();
        let c = bridge.cost();
        eprintln!(
            "{label} position {pos}: {:.0} ms wall, {} command buffers (+{} host charges), {:.2} GiB uploaded, \
             GPU {:.0} / encode {:.0} / drain {:.0} / up {:.0} ({} bufs) / out-alloc {:.0} ({} bufs) \
             / engram {:.2} / rest {:.0} ms",
            started.elapsed().as_secs_f64() * 1e3,
            c.command_buffers,
            c.host_charges,
            c.bytes_up as f64 / (1024.0 * 1024.0 * 1024.0),
            c.gpu_ns as f64 / 1e6,
            c.encode_ns as f64 / 1e6,
            c.drain_ns as f64 / 1e6,
            c.upload_ns as f64 / 1e6,
            c.uploads,
            c.out_alloc_ns as f64 / 1e6,
            c.out_allocs,
            report.engram_ns as f64 / 1e6,
            (started.elapsed().as_secs_f64() * 1e3)
                - (c.gpu_ns + c.encode_ns + c.drain_ns + c.upload_ns + c.out_alloc_ns) as f64
                    / 1e6
        );
        // Kept, because this print is what caught a stale registry serving this
        // export's reads out of the PREVIOUS export's file descriptors. Span count
        // and declines together are the observable: the failure showed as five spans
        // this walk never registered, 1440 taken and 0 declined, and the fix shows as
        // the count dropping to this export's own span at the model swap. A silently
        // disarmed fast path and a silently wrong one look the same without it.
        {
            let (spans, taken, declined) = pread_delta(&bridge, pread_base);
            let (armed, failed) = bridge.nocache_stats();
            eprintln!(
                "{label} position {pos}:   pread {spans} spans, {taken} taken, \
                 {declined} declined (this export only), nocache {armed} armed / \
                 {failed} failed"
            );
        }
        let (a, t) = check_run(label, &out, &shape, pos);
        r.argmax.push(a);
        r.top.push(t);
        r.report = report;
        r.by_site = c.by_site.to_vec();
        r.by_site_ns = c.by_site_ns.to_vec();
        r.command_buffers = c.command_buffers;
        r.host_charges = c.host_charges;
        r.out_recycled = c.out_recycled;
        r.out_pool_keys = c.out_pool_keys;
        r.out_pool_bytes = c.out_pool_bytes;
        r.dispatches = c.by_site_dispatch.iter().sum();
        r.out_allocs = c.out_allocs;
    }
    assert_eq!(
        state.index_rows(3, shape.n_indexer_head_dim),
        tokens.len(),
        "{label}: owner 3's index cache did not grow once per position"
    );
    Some(r)
}

/// Every test in this file drives the engine through process-global `env`, so
/// they cannot run at the same time: one test's `DS4_V41_PHASE_*` or
/// `DS4_V41_OUT_POOL` would silently become another's configuration, and the
/// arm that reported would not be the arm that ran. The two tests here already
/// raced in principle before this lock existed.
static ENV_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn env_gate() -> std::sync::MutexGuard<'static, ()> {
    ENV_GATE.lock().unwrap_or_else(|p| p.into_inner())
}

fn run_sharded(label: &str, dir: &std::path::Path, tokens: &[i32]) -> Option<Run> {
    if !dir.is_dir() {
        eprintln!("SKIP {label}: no shard set at {}", dir.display());
        return None;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let source = V41Source::Sharded(&g);
    let bridge = V41Bridge::open().ok()?;
    // Register EVERY shard, or weights from the four the bridge does not know
    // about are allocated and copied on every call. With one slot that was
    // 6.34 GiB a token; `register_mapping` is per shard.
    //
    // SAFETY: `g` owns the mappings and is declared before `bridge`, so the
    // bridge drops first and no cached window outlives the memory it points at.
    let slices = g.shard_slices();
    // Register each shard WITH its file, which also arms the pread fast path for the
    // routed-expert slab. The pairing is the hazard -- a slice matched to another shard's
    // path would pread one file's offsets out of another's fd -- so `add_gguf_span`
    // declines unless the slice length IS that file's length. Here that is a strong
    // check rather than a weak one: these five shards are 5.8 MB / 49.1 / 48.9 / 24.4 /
    // 110.6 GB, all distinct, so a length match identifies the pairing uniquely.
    let mut armed = 0usize;
    for (sl, path) in slices.iter().zip(paths.iter()) {
        if unsafe { bridge.register_mapping_file(sl, path) } {
            armed += 1;
        }
    }
    let pread_base = bridge.pread_stats();
    let want_pread = std::env::var("DS4_V41_SLAB_PREAD").as_deref() != Ok("0");
    if want_pread {
        assert_eq!(
            armed,
            slices.len(),
            "only {armed} of {} shard spans armed for pread -- the recorded failure is \
             that this path stays off SILENTLY at ~3x slower, so a run that does not arm \
             must not be read as a pread measurement",
            slices.len()
        );
    }
    assert_eq!(
        bridge.registered_mappings(),
        slices.len(),
        "only {} of {} shard mappings registered",
        bridge.registered_mappings(),
        slices.len()
    );
    // The real engram rows, from the concatenated IQ4_NL table, read inside
    // the step rather than prefetched: 48 cold hashed rows a token off an
    // uncached descriptor is a cost of the token, and this harness used to take
    // it out here where the clock below could not see it.
    //
    // The layout comes from THIS export, not from a donor. It used to be
    // transplanted from the Q2-imatrix export, because UD-IQ1_S omits `primes`,
    // `multipliers` and `rows` under their native spellings -- but it carries
    // the same constants under the upstream `ple.*` names, and
    // `EngramLayout::from_gguf` has read those since `045187805`.
    // `v41_iq1s_engram_layout` now asserts the two layouts are EQUAL field for
    // field, so the donor is a cross-check rather than the addressing.
    //
    // Reading it from the file is not a tidy-up. The donor path's fallback was
    // an engram contributing NOTHING -- a different answer, not a smaller one --
    // and it was reached by a 341 GB file simply being absent. That cliff is
    // what a serving path must not have, so the fallback is gone: the layout is
    // either read or the walk fails and says which key is missing.
    let mut engram: Box<dyn ds4_engine::engram::EngramRows> = {
        let layout = ds4_engine::engram::EngramLayout::from_gguf(g.meta_gguf())
            .unwrap_or_else(|e| {
                panic!(
                    "{label}: this export does not describe its own engram ({e}). It used \
                     to be driven from the Q2-imatrix export's layout; if a file ever needs \
                     that again, transplant it explicitly rather than letting the engram \
                     contribute nothing."
                )
            });
        match ds4_engine::engram::EngramReader::open_sharded(&g, &paths, layout) {
            Ok(r) => Box::new(r),
            Err(e) => panic!(
                "{label}: the engram reader would not open ({e}). Previously this fell back \
                 to zero rows, which reports a token the model did not compute."
            ),
        }
    };
    let mut state = V41State::new(&shape);
    let mut pre = Vec::new();
    let mut r = Run {
        argmax: Vec::new(),
        top: Vec::new(),
        report: Default::default(),
        by_site: Vec::new(),
        by_site_ns: Vec::new(),
        command_buffers: 0,
        host_charges: 0,
        out_recycled: 0,
        out_allocs: 0,
        out_pool_keys: 0,
        out_pool_bytes: 0,
        dispatches: 0,
    };
    // DS4_V41_AUTOREGRESS=N runs N positions, continuing from the model's OWN argmax
    // once the fixture runs out. The routing locality this is for is a property of a
    // real token sequence, and the fixture is twelve tokens: cycling it would
    // manufacture reuse, and random ids would route on nothing the model would ever
    // see. Feeding the argmax back is the only extension that keeps the sequence
    // self-consistent; the engram reader resolves rows per token, so it follows.
    //
    // A degeneracy check rides along, because the obvious failure is the model falling
    // into a loop and inflating reuse: the distinct-token count is reported, and a
    // sequence that collapsed to a few tokens is not evidence about locality.
    let autoregress: usize = std::env::var("DS4_V41_AUTOREGRESS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut seq: Vec<i32> = tokens.to_vec();
    let total = if autoregress > seq.len() { autoregress } else { seq.len() };
    // WITHIN-PROCESS A/B. `DS4_V41_AB_FLAG=<var>` with `DS4_V41_AB_ON=<value>`
    // (and optionally `DS4_V41_AB_OFF=<value>`; unset by default) toggles that
    // one variable ABBA by position and prints the arm on every line.
    //
    // This exists because the between-process design cannot see the levers that
    // are left. Whole-process spread on ONE binary and ONE configuration was
    // 177-295 ms, while position-to-position spread inside a process is 5-7 ms,
    // and every remaining candidate is worth 5-15 ms. Arms in different
    // processes are arms separated by the biggest term in the measurement.
    //
    // ABBA rather than ABAB so neither arm always follows the other, and the
    // pattern gives each arm half the even and half the odd positions, which
    // matters because the compressor's publish half runs on odd positions only,
    // so the two parities have different baselines.
    //
    // What this design does NOT give: a steady state for anything that
    // accumulates across positions. A cache under test is warmed only by its
    // OWN arm's positions, so a hit-rate lever measures LOW here -- a floor on
    // its value rather than its value.
    //
    // The flag is a COMMA-SEPARATED LIST, because two levers that both remove
    // host-side bytes may overlap, and the only way to know what they are worth
    // together is to toggle them together as one arm. `DS4_V41_AB_ON` and
    // `DS4_V41_AB_OFF` take either one value for every flag or one per flag; an
    // empty off value unsets that flag.
    let ab_flags: Vec<String> = std::env::var("DS4_V41_AB_FLAG")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    let spread = |v: Option<String>, n: usize| -> Option<Vec<String>> {
        let v = v?;
        let parts: Vec<String> = v.split(',').map(|s| s.trim().to_string()).collect();
        Some(if parts.len() == 1 { vec![parts[0].clone(); n] } else { parts })
    };
    // MORE THAN TWO ARMS. `DS4_V41_AB_ARMS="<spec>;<spec>;..."` gives one spec per
    // arm, each a comma-separated `VAR=VALUE` list, and an empty spec is the
    // control with every variable unset. It overrides the single-flag form.
    //
    // This exists because two levers measured in two PROCESSES cannot be added.
    // Their controls came out at 205.3, 227.7 and 226.3 ms -- a 22 ms spread
    // between arms that were meant to be the same thing -- so "pool -15.1 plus
    // cache -11.2 should be -26.3" compares three numbers against three
    // different baselines, which is the between-process error the within-process
    // design was built to escape, one level up. Four arms in one process is the
    // only way to ask whether the two levers compose.
    let arm_specs: Vec<Vec<(String, String)>> = std::env::var("DS4_V41_AB_ARMS")
        .ok()
        .map(|v| {
            v.split(';')
                .map(|spec| {
                    spec.split(',')
                        .map(str::trim)
                        .filter(|kv| !kv.is_empty())
                        .map(|kv| {
                            let (k, val) = kv
                                .split_once('=')
                                .unwrap_or_else(|| panic!("DS4_V41_AB_ARMS: {kv} is not VAR=VALUE"));
                            (k.trim().to_string(), val.trim().to_string())
                        })
                        .collect()
                })
                .collect()
        })
        .unwrap_or_default();
    // Every variable any arm names, cleared before each position so an arm that
    // omits one is genuinely without it rather than inheriting the last arm's.
    let arm_vars: Vec<String> = {
        let mut v: Vec<String> = arm_specs
            .iter()
            .flat_map(|s| s.iter().map(|(k, _)| k.clone()))
            .collect();
        v.sort();
        v.dedup();
        v
    };
    const ARM_NAMES: [&str; 8] = ["A", "B", "C", "D", "E", "F", "G", "H"];
    assert!(
        arm_specs.len() <= ARM_NAMES.len(),
        "DS4_V41_AB_ARMS: at most {} arms",
        ARM_NAMES.len(),
    );
    let ab_on = spread(std::env::var("DS4_V41_AB_ON").ok(), ab_flags.len())
        .unwrap_or_else(|| vec!["1".to_string(); ab_flags.len()]);
    let ab_off = spread(std::env::var("DS4_V41_AB_OFF").ok(), ab_flags.len());
    assert_eq!(
        ab_on.len(),
        ab_flags.len(),
        "DS4_V41_AB_ON needs one value, or one per flag in DS4_V41_AB_FLAG",
    );
    if let Some(off) = ab_off.as_ref() {
        assert_eq!(
            off.len(),
            ab_flags.len(),
            "DS4_V41_AB_OFF needs one value, or one per flag in DS4_V41_AB_FLAG",
        );
    }
    // (position, arm, wall ms, bytes uploaded, outputs recycled, expert-pool hits).
    // The last three are the deterministic observables: each lever under test has
    // to move at least one of them, or the clock is being read on two arms that
    // were never different.
    let mut ab_rows: Vec<AbRow> = Vec::new();
    for pos in 0..total as u32 {
        // A MIRRORED BLOCK of 2k positions for k arms: 0 1 .. k-1 k-1 .. 1 0.
        // For two arms that is exactly A B B A, so the pattern generalises the
        // one every earlier result was taken with. Mirrored rather than cyclic
        // so no arm always follows the same arm, and each arm gets an equal
        // share of both parities -- the compressor's publish half runs on odd
        // positions only, so the parities have different baselines.
        let k = arm_specs.len().max(2);
        let arm = {
            let i = pos as usize % (2 * k);
            ARM_NAMES[if i < k { i } else { 2 * k - 1 - i }]
        };
        if !arm_specs.is_empty() {
            // EXPLICITLY "0", not unset. `DS4_V41_OUT_POOL` defaults ON now, so
            // an arm that said "off" by removing the variable would be the
            // treated arm -- and the per-arm counters would be the only sign.
            // Every flag here reads 0 as off (`flag_enabled`, and a slot count
            // of 0 fails its own `>= used` filter), so 0 is the one value that
            // means off whatever a flag's default is.
            for v in arm_vars.iter() {
                std::env::set_var(v, "0");
            }
            let idx = ARM_NAMES.iter().position(|n| *n == arm).unwrap();
            for (var, val) in arm_specs[idx].iter() {
                std::env::set_var(var, val);
            }
        }
        for (i, flag) in ab_flags.iter().enumerate() {
            match (arm, ab_off.as_ref().map(|o| o[i].as_str())) {
                ("A", _) => std::env::set_var(flag, &ab_on[i]),
                ("B", Some(off)) if !off.is_empty() => std::env::set_var(flag, off),
                // "0" rather than unset, for the same reason as above.
                _ => std::env::set_var(flag, "0"),
            }
        }
        bridge.reset_cost();
        let started = std::time::Instant::now();
        let (out, report) = v41_step::decode_step(
            &bridge, &source, &shape, &mut state, 0, pos, seq[pos as usize],
            engram.as_mut(), &mut pre, &mut (), true,
        )
        .unwrap_or_else(|e| panic!("{label} position {pos}: {e}"));
        bridge.close_cost();
        let c = bridge.cost();
        if !ab_flags.is_empty() || !arm_specs.is_empty() {
            ab_rows.push(AbRow {
                pos,
                arm,
                ms: started.elapsed().as_secs_f64() * 1e3,
                bytes_up: c.bytes_up,
                out_recycled: c.out_recycled,
                out_allocs: c.out_allocs,
                expert_hits: c.expert_hits,
                dispatches: c.by_site_dispatch.iter().sum(),
                out_alloc_ms: c.out_alloc_ns as f64 / 1e6,
                upload_ms: c.upload_ns as f64 / 1e6,
                encode_ms: c.encode_ns as f64 / 1e6,
                gpu_ms: c.gpu_ns as f64 / 1e6,
                drain_ms: c.drain_ns as f64 / 1e6,
            });
            eprintln!(
                "{label} position {pos}: ARM {arm} {:.0} ms wall, {:.2} GiB uploaded",
                started.elapsed().as_secs_f64() * 1e3,
                c.bytes_up as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        // WHAT THE POOL IS HOLDING, every position. A pool with no eviction is
        // only safe to default on if this converges, and the gate's four
        // positions cannot tell a converged pool from one still growing.
        eprintln!(
            "{label} position {pos}:   out-pool holds {} keys, {} buffers, {:.3} GiB",
            c.out_pool_keys,
            c.out_pool_buffers,
            c.out_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        // The pool's hit count and footprint. Without this an identical-logits
        // result cannot be told from a pool that never recycled anything, which
        // is the same hole the poison mode closes one level down.
        if c.out_recycled > 0 || std::env::var("DS4_V41_OUT_POOL").as_deref() == Ok("1") {
            eprintln!(
                "{label} position {pos}:   out-pool {} of {} allocations recycled, {:.2} GiB asked",
                c.out_recycled,
                c.out_allocs,
                c.out_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        // The sharded path does NOT register a mapping -- `register_model` takes
        // one slice and a shard set is five -- so every non-routed weight is
        // copied to the GPU rather than bound no-copy. That shows up here as
        // gibibytes a token, and it is the first thing a resident version
        // removes. Reported, not asserted: it is a plumbing cost, not a rate.
        eprintln!(
            "{label} position {pos}: {:.0} ms wall, {} command buffers (+{} host charges), {:.2} GiB uploaded, \
             GPU {:.0} / encode {:.0} / drain {:.0} / up {:.0} ({} bufs) / out-alloc {:.0} ({} bufs) \
             / engram {:.2} / rest {:.0} ms",
            started.elapsed().as_secs_f64() * 1e3,
            c.command_buffers,
            c.host_charges,
            c.bytes_up as f64 / (1024.0 * 1024.0 * 1024.0),
            c.gpu_ns as f64 / 1e6,
            c.encode_ns as f64 / 1e6,
            c.drain_ns as f64 / 1e6,
            c.upload_ns as f64 / 1e6,
            c.uploads,
            c.out_alloc_ns as f64 / 1e6,
            c.out_allocs,
            report.engram_ns as f64 / 1e6,
            (started.elapsed().as_secs_f64() * 1e3)
                - (c.gpu_ns + c.encode_ns + c.drain_ns + c.upload_ns + c.out_alloc_ns) as f64
                    / 1e6
        );
        // The host-side marshalling, PER POSITION. `bf16_widened` and the
        // expert slab are both meant to be paid once and reused, so a warm
        // position that pays them AGAIN is the finding, not the cost -- and the
        // single table printed after the loop is the LAST position only, which
        // cannot show whether the first position warmed anything.
        // moe_slab's EFFECTIVE RATE, which is the quantity that decides whether
        // the miss path is leaving bandwidth on the table. Compare it against the
        // device's own measured pread rate at this geometry (7.3-7.9 GB/s): a
        // slab running far below that is paying page faults, not bandwidth.
        {
            let i = c.by_site.iter().position(|(s, _)| *s == "moe_slab");
            if let Some(i) = i {
                let ns = c.by_site_ns[i];
                if ns > 0 && c.slab_bytes > 0 {
                    eprintln!(
                        "{label} position {pos}:   moe_slab {:.2} GB in {:.0} ms = {:.2} GB/s",
                        c.slab_bytes as f64 / 1e9,
                        ns as f64 / 1e6,
                        c.slab_bytes as f64 / (ns as f64 / 1e9) / 1e9
                    );
                }
            }
        }
        // The FULL census when asked, ranked by command buffers, because a total
        // cannot price a fusion: 302 buffers a token is one number, and WHICH
        // operations contribute them is what decides the next chain to build.
        if std::env::var("DS4_V41_CB_CENSUS").as_deref() == Ok("1") {
            let mut rows: Vec<(&'static str, u64, u64, u64, u64)> = c
                .by_site
                .iter()
                .zip(c.by_site_ns.iter())
                .zip(c.by_site_gpu_ns.iter())
                .zip(c.by_site_dispatch.iter())
                .filter(|((((_, n), _), _), d)| *n > 0 || **d > 0)
                .map(|((((l, n), ns), g), d)| (*l, *n, *ns, *g, *d))
                .collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.1));
            let tot: u64 = rows.iter().map(|r| r.1).sum();
            eprintln!(
                "{label} position {pos}: CENSUS {tot} labelled = {} cbs + {} host charges",
                c.command_buffers, c.host_charges
            );
            // "cbs" or "host", from the bridge's OWN list of host-charge labels. The
            // column used to read "cbs" for every row, so the expert slab -- which
            // submits nothing -- printed as 40 command buffers.
            // Wall AND the GPU's own busy window, because the two together say
            // which lever a site answers to: a site whose GPU column is most of
            // its wall needs a faster kernel, and one whose GPU column is a
            // tenth of it is paying to be asked.
            let disp: u64 = rows.iter().map(|r| r.4).sum();
            eprintln!("{label} position {pos}: CENSUS {disp} dispatches");
            // WHICH kernels those dispatches are. A site is a stage; a fusion
            // candidate is a kernel, and the two do not line up.
            let runs = bridge.kernel_runs();
            let tot_runs: u64 = runs.iter().map(|r| r.1).sum();
            // DISPATCHES per kernel, which is the population a fusion removes.
            // The sum must equal the census total; a shortfall means the
            // "pipeline fetched most recently" attribution was broken by a
            // caller that fetched two pipelines before dispatching either, and
            // a ranking built on a broken attribution is worth nothing.
            {
                let (per_kernel, attributed, conflicts) = bridge.kernel_dispatches();
                let disp: u64 = c.by_site_dispatch.iter().sum();
                // CONFLICTS, not the sum. The sum was 3002 of 3002 while
                // argsort held 488 dispatches the router issues one of a layer,
                // because eight pipelines are fetched before the first dispatch
                // and the last one fetched collected them all.
                eprintln!(
                    "{label} position {pos}: DISPATCHES {attributed} of {disp} attributed, \
                     {conflicts} attribution conflicts{}",
                    if conflicts == 0 && attributed == disp {
                        ""
                    } else {
                        "  <-- the per-kernel ranking below is NOT usable"
                    }
                );
                let _ = &per_kernel;
                // GEOMETRY beside the count, because the count has now been
                // priced: `bf16_linear` is 26% of all dispatches and worth
                // under 2 ms. `tg/disp` is how much of the machine one
                // dispatch asks for -- an M1 Ultra has 64 cores, so a dispatch
                // of a handful of threadgroups cannot fill it however many
                // times it is issued, and THAT is what a fusion would fix.
                let (geom, _, _) = bridge.kernel_geometry();
                // ALL of them, not the first 20: the cap silently hid the
                // routed-expert kernels from a gate that was supposed to cover
                // the whole token, and the MoE is the top site.
                for (name, n, tg, th) in geom.iter().take(64) {
                    eprintln!(
                        "{label} position {pos}:   {name:<46} {n:5} disp ({:4.1}%)  \
                         {:8.1} tg/disp  {:4} thr/tg  {:9} threads",
                        *n as f64 * 100.0 / disp.max(1) as f64,
                        *tg as f64 / *n as f64,
                        if *tg > 0 { th / tg } else { 0 },
                        th,
                    );
                }
            }
            eprintln!(
                "{label} position {pos}: KERNELS {} distinct, {tot_runs} runs",
                runs.len()
            );
            for (k, n) in runs.iter().take(18) {
                eprintln!(
                    "{label} position {pos}:   {k:<44} {n:>5} runs ({:>4.1}%)",
                    *n as f64 / tot_runs as f64 * 100.0
                );
            }
            for (l, n, ns, g, d) in rows {
                let kind = if ds4_metal::v41_bridge::BridgeCost::is_host_site(l) {
                    "host"
                } else {
                    "cbs "
                };
                let ms = ns as f64 / 1e6;
                let gms = g as f64 / 1e6;
                eprintln!(
                    "{label} position {pos}:   {l:<28} {n:>5} {kind} {ms:>7.1} ms wall, \
                     {gms:>6.1} ms GPU ({:>3.0}%), {d:>5} dispatches{}",
                    if ms > 0.0 { gms / ms * 100.0 } else { 0.0 },
                    if d > 0 {
                        format!(" at {:>5.1} us", ms * 1e3 / d as f64)
                    } else {
                        String::new()
                    }
                );
            }
        }
        for site in ["bf16_widen", "moe_slab", "moe_prefetch", "router", "rope_quant"] {
            if let Some(i) = c.by_site.iter().position(|(s, _)| *s == site) {
                eprintln!(
                    "{label} position {pos}:   {site:<13} {:>6.0} ms  x{}",
                    c.by_site_ns[i] as f64 / 1e6,
                    c.by_site[i].1
                );
            }
        }
        {
            let (spans, taken, declined) = pread_delta(&bridge, pread_base);
            let (armed, failed) = bridge.nocache_stats();
            eprintln!(
                "{label} position {pos}:   pread {spans} spans, {taken} taken, \
                 {declined} declined (this export only), nocache {armed} armed / \
                 {failed} failed"
            );
        }
        let (a, t) = check_run(label, &out, &shape, pos);
        r.argmax.push(a);
        r.top.push(t);
        if (pos as usize) + 1 >= seq.len() {
            seq.push(a as i32);
        }
        r.report = report;
        r.by_site = c.by_site.to_vec();
        r.by_site_ns = c.by_site_ns.to_vec();
        r.command_buffers = c.command_buffers;
        r.host_charges = c.host_charges;
        r.out_recycled = c.out_recycled;
        r.out_pool_keys = c.out_pool_keys;
        r.out_pool_bytes = c.out_pool_bytes;
        r.dispatches = c.by_site_dispatch.iter().sum();
        r.out_allocs = c.out_allocs;
    }
    if !ab_flags.is_empty() || !arm_specs.is_empty() {
        let flag = if arm_specs.is_empty() {
            ab_flags.join(",")
        } else {
            std::env::var("DS4_V41_AB_ARMS").unwrap_or_default()
        };
        // Positions below the settle point are never read. 0 is cold and 1 still
        // carries the BF16 widening, whose +-90 ms once made a 10 ms effect read
        // as a regression -- but under `DS4_V41_AUTOREGRESS` the ramp is far
        // longer than two positions, because the context grows: one run went
        // 400, 304, 291, 256 ms before flattening at ~245 from position 12, and
        // anything that warms a cache is still warming over the same stretch.
        //
        // `DS4_V41_AB_SKIP` is therefore explicit and reported, rather than a
        // threshold chosen after seeing which value gave the better answer.
        let skip: u32 = std::env::var("DS4_V41_AB_SKIP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let rows: Vec<&AbRow> = ab_rows.iter().filter(|r| r.pos >= skip).collect();
        eprintln!("{label}: AB reads positions {skip}.. ({} of {})", rows.len(), ab_rows.len());
        // EVERY arm, with its mechanism counters. For more than two arms the
        // pairwise statistics are left to the fit; what has to be here is the
        // per-arm median beside the counters proving that arm's lever fired,
        // because an arm whose counters match the control's measured nothing.
        if arm_specs.len() > 2 {
            for (i, name) in ARM_NAMES.iter().enumerate().take(arm_specs.len()) {
                let mut v: Vec<f64> =
                    rows.iter().filter(|r| r.arm == *name).map(|r| r.ms).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let pick = |f: fn(&AbRow) -> u64| -> u64 {
                    rows.iter().filter(|r| r.arm == *name).map(|r| f(r)).max().unwrap_or(0)
                };
                let spec: Vec<String> = arm_specs[i]
                    .iter()
                    .map(|(k, val)| format!("{k}={val}"))
                    .collect();
                eprintln!(
                    "{label}: ARM {name} n={:3} median {:6.1} ms  [{:.0}..{:.0}]  \
                     recycled {:5}/{:<5} expert hits {:4}  {:5} dispatches  \
                     uploaded {:.2} GiB   {}",
                    v.len(),
                    if v.is_empty() { f64::NAN } else { v[v.len() / 2] },
                    v.first().copied().unwrap_or(f64::NAN),
                    v.last().copied().unwrap_or(f64::NAN),
                    pick(|r| r.out_recycled),
                    pick(|r| r.out_allocs),
                    pick(|r| r.expert_hits),
                    pick(|r| r.dispatches),
                    pick(|r| r.bytes_up) as f64 / (1024.0 * 1024.0 * 1024.0),
                    if spec.is_empty() {
                        format!("(control: {} forced to 0)", arm_vars.join(" "))
                    } else {
                        spec.join(" ")
                    },
                );
                // THE ARM'S OWN MECHANISM. A treated arm whose counter sits near
                // the control's measured the treatment's cost and none of its
                // benefit, and the gap then reads as an interaction with
                // whatever else that arm had. This is how `recycled 34/1650`
                // became a +51 ms interaction between two levers.
                let (rec, all) = (pick(|r| r.out_recycled), pick(|r| r.out_allocs));
                // WHERE the arm's time went, so a 62 ms arm can be attributed
                // and not merely sized. The expert cache holds ~10 GB of slabs
                // resident; if that residency is what makes 1650 fresh
                // allocations a token expensive, the cache-only arm's
                // allocation time must be far above the control's and the two
                // pooled arms' near zero -- and the interaction is then that
                // tax, not a synergy between the kernels.
                let avg = |f: fn(&AbRow) -> f64| -> f64 {
                    let v: Vec<f64> =
                        rows.iter().filter(|r| r.arm == *name).map(|r| f(r)).collect();
                    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
                };
                eprintln!(
                    "{label}: ARM {name}   mean out-alloc {:6.1}  upload {:6.1}  \
                     encode {:6.1}  gpu {:6.1}  drain {:6.1} ms",
                    avg(|r| r.out_alloc_ms),
                    avg(|r| r.upload_ms),
                    avg(|r| r.encode_ms),
                    avg(|r| r.gpu_ms),
                    avg(|r| r.drain_ms),
                );
                if arm_specs[i].iter().any(|(k, val)| k == "DS4_V41_OUT_POOL" && val == "1")
                    && rec * 2 <= all
                {
                    eprintln!(
                        "{label}: ARM {name} <-- DID NOT FIRE: asked for the output pool \
                         and recycled {rec} of {all}; its effect is not this lever's"
                    );
                }
            }
        }
        let arm_of = |which: &str| -> Vec<f64> {
            rows.iter().filter(|r| r.arm == which).map(|r| r.ms).collect()
        };
        let bytes_of = |which: &str| -> Vec<u64> {
            rows.iter().filter(|r| r.arm == which).map(|r| r.bytes_up).collect()
        };
        // Each observable's arm maxima, so a lever that fires on one arm only is
        // visible even when the other two observables are flat.
        let obs = |which: &str, f: fn(&AbRow) -> u64| -> u64 {
            rows.iter().filter(|r| r.arm == which).map(|r| f(r)).max().unwrap_or(0)
        };
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if v.is_empty() { f64::NAN } else { v[v.len() / 2] }
        };
        let (a_ms, b_ms) = (arm_of("A"), arm_of("B"));
        let (a_by, b_by) = (bytes_of("A"), bytes_of("B"));
        // THE OBSERVABLE. Without a deterministic quantity that differs, a null
        // cannot tell "no effect" from "the arms were never different", and this
        // suite has already published one of those.
        let a_bytes = a_by.iter().copied().max().unwrap_or(0);
        let b_bytes = b_by.iter().copied().max().unwrap_or(0);
        let (a_rec, b_rec) = (obs("A", |r| r.out_recycled), obs("B", |r| r.out_recycled));
        let (a_exp, b_exp) = (obs("A", |r| r.expert_hits), obs("B", |r| r.expert_hits));
        let (a_disp, b_disp) = (obs("A", |r| r.dispatches), obs("B", |r| r.dispatches));
        eprintln!(
            "{label}: AB observables -- recycled A {a_rec} / B {b_rec}, \
             expert hits A {a_exp} / B {b_exp}, dispatches A {a_disp} / B {b_disp}, \
             uploaded A {a_bytes} / B {b_bytes} bytes"
        );
        eprintln!(
            "{label}: AB on {flag} -- A n={} median {:.1} ms, B n={} median {:.1} ms, \
             delta {:+.1} ms; uploaded max A {:.2} GiB / B {:.2} GiB{}",
            a_ms.len(),
            med(a_ms.clone()),
            b_ms.len(),
            med(b_ms.clone()),
            med(a_ms.clone()) - med(b_ms.clone()),
            a_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            b_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if a_bytes == b_bytes && a_rec == b_rec && a_exp == b_exp && a_disp == b_disp {
                "  <-- IDENTICAL on every observable: the arms may never have differed"
            } else {
                ""
            }
        );
        // SEPARATION is the test, not the gap between two medians: two arms whose
        // ranges do not touch are resolved, and two whose ranges overlap are not,
        // whatever their medians say.
        {
            let mut sa = a_ms.clone();
            let mut sb = b_ms.clone();
            sa.sort_by(|x, y| x.partial_cmp(y).unwrap());
            sb.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let sep = match (sa.last(), sb.first(), sb.last(), sa.first()) {
                (Some(amax), Some(bmin), _, _) if amax < bmin => "A FASTER, ranges disjoint",
                (_, _, Some(bmax), Some(amin)) if bmax < amin => "B FASTER, ranges disjoint",
                _ => "NOT RESOLVED: the ranges overlap",
            };
            eprintln!(
                "{label}:   A {:?} | B {:?} -- {sep}",
                sa.iter().map(|x| x.round() as i64).collect::<Vec<_>>(),
                sb.iter().map(|x| x.round() as i64).collect::<Vec<_>>()
            );
        }
        // Paired WITHIN a parity, because odd and even positions have different
        // baselines, and separation per stratum rather than a pooled range: a
        // pooled view of four cleanly separated positions in this lane read as
        // "not resolved".
        for parity in [0u32, 1] {
            let p = |which: &str| -> Vec<f64> {
                rows.iter()
                    .filter(|r| r.arm == which && r.pos % 2 == parity)
                    .map(|r| r.ms)
                    .collect()
            };
            let (pa, pb) = (p("A"), p("B"));
            let name = if parity == 0 { "even" } else { "odd " };
            eprintln!(
                "{label}:   {name} positions: A {:?} median {:.1} | B {:?} median {:.1} \
                 | delta {:+.1} ms",
                pa.iter().map(|x| x.round() as i64).collect::<Vec<_>>(),
                med(pa.clone()),
                pb.iter().map(|x| x.round() as i64).collect::<Vec<_>>(),
                med(pb.clone()),
                med(pa) - med(pb)
            );
        }
    }
    if autoregress > tokens.len() {
        let distinct: std::collections::BTreeSet<i32> = seq.iter().copied().collect();
        eprintln!(
            "{label}: autoregressive {} positions, {} DISTINCT tokens ({:.1}%) -- a \
             sequence that collapsed to a few tokens is not evidence about locality",
            seq.len(),
            distinct.len(),
            distinct.len() as f64 / seq.len() as f64 * 100.0
        );
    }
    Some(r)
}

/// Do the chained stage boundaries change the model's output?
///
/// Two conversions now keep an activation on the device across a stage
/// boundary: `expand_then_mix_norm` holds the HC expand's `after_attn`, and
/// `attention_output_then_after_attention` holds the output projection's
/// `block` as well, so a layer's whole run from the roped heads to `ffn_norm`
/// is one command buffer instead of three.
///
/// Both have their own focused gates, but those use synthetic weights. This is
/// the one that runs the REAL model through the real walk and compares the
/// logits that come out, which is the only check that exercises the shapes,
/// the quant kinds and the per-layer type mixture the export actually has --
/// UD-IQ1_S has IQ1_S gate/up with an IQ2_XXS down, and layer 32's three
/// expert tensors do not share a mapping with the others'.
///
/// Compared as BIT PATTERNS for the reason the focused gate records: both arms
/// run the same kernels on the same inputs, so anything but equality is a real
/// difference, and `NaN == NaN` being false makes a float comparison report
/// differences where the bits agree.
/// The gate switches `V41Bridge`'s OWN flag list, not a copy of it.
///
/// A second list here would make this gate's coverage a fact about whoever
/// added the last conversion. Importing the one the bridge reads means a
/// conversion cannot be added without this gate switching it.
use ds4_metal::v41_bridge::PHASE_FLAGS;

#[test]
fn the_chained_stage_boundaries_do_not_change_the_logits() {
    let _serial = env_gate();
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }
    let tokens: Vec<i32> = (0..4).map(|i| 100 + i * 7).collect();
    let arm = |chained: bool| -> Option<Run> {
        for k in PHASE_FLAGS {
            if chained {
                std::env::remove_var(k);
            } else {
                std::env::set_var(k, "0");
            }
        }
        run_sharded("phase-gate", &dir, &tokens)
    };
    // Separate, chained, separate -- so a difference caused by run order rather
    // than by the arm shows up as the two separate runs disagreeing.
    let a = arm(false);
    let c = arm(true);
    let b = arm(false);
    for k in PHASE_FLAGS {
        std::env::remove_var(k);
    }
    let (a, c, b) = match (a, c, b) {
        (Some(a), Some(c), Some(b)) => (a, c, b),
        // The precondition above (`!dir.is_dir()`) is the ONLY legitimate skip:
        // it is tested before any walk is invoked, so "absent model" and "walk
        // failed" stay distinguishable. Here the walks WERE invoked and returned
        // `None`, which means one of them errored. Reporting that as a skip
        // prints the same thing as "the model is missing" while a failure goes
        // unexamined -- the defect this gate exists to catch.
        _ => panic!(
            "the sharded walk did not run: one of the three arms returned None AFTER being \
             asked to walk. A walk that was invoked and failed is a FAILURE, not a skip."
        ),
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(a.argmax, b.argmax, "the separate path's argmaxes are not reproducible");
    assert_eq!(
        bits(&a.top),
        bits(&b.top),
        "the separate path's top logits are not reproducible"
    );
    assert_eq!(
        a.argmax, c.argmax,
        "chaining the stage boundaries changed the argmax: {:?} vs {:?}",
        a.argmax, c.argmax
    );
    assert_eq!(
        bits(&a.top),
        bits(&c.top),
        "chaining the stage boundaries changed the top logit"
    );
    // And the chaining must actually have happened: fewer command buffers is
    // the observable that says the flag did something, so a gate that passed
    // because both arms took the same path would fail here.
    assert!(
        c.command_buffers < a.command_buffers,
        "the chained arm used {} command buffers and the separate one {} -- the \
         flag did nothing, so this comparison proves nothing",
        c.command_buffers,
        a.command_buffers
    );
    eprintln!(
        "phase gate: {} command buffers chained vs {} separate, logits bit-identical over {} \
         positions",
        c.command_buffers,
        a.command_buffers,
        a.argmax.len()
    );
}

/// `DS4_V41_DOUBLE_KERNEL` prices one kernel's GPU time by issuing each of its
/// dispatches twice. The wall delta is only that kernel's cost if running it
/// twice leaves the OUTPUT unchanged, which holds for a kernel that writes its
/// result and fails for one that accumulates into it -- `kernel_add2_f32` and
/// `kernel_dsv41_engram_add` would double their own effect.
///
/// So the instrument carries its own validity gate: A C B over the same four
/// tokens, C doubled, logits compared BIT-for-bit, and the dispatch total
/// asserted to have risen so a pass cannot come from the flag doing nothing.
/// Name an accumulating kernel and this test is expected to FAIL -- that is
/// the detector working, not a defect, and it is why the price is never quoted
/// without this gate green for the same kernel name.
#[test]
fn doubling_a_writing_kernel_does_not_change_the_logits() {
    let _serial = env_gate();
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }
    let want = std::env::var("DS4_V41_DOUBLE_KERNEL")
        .unwrap_or_else(|_| "laguna_q6_K_matmul".to_string());
    let tokens: Vec<i32> = (0..4).map(|i| 100 + i * 7).collect();
    let arm = |doubled: bool| -> Option<Run> {
        if doubled {
            std::env::set_var("DS4_V41_DOUBLE_KERNEL", &want);
        } else {
            std::env::remove_var("DS4_V41_DOUBLE_KERNEL");
        }
        run_sharded("double-gate", &dir, &tokens)
    };
    let a = arm(false);
    let c = arm(true);
    let b = arm(false);
    std::env::remove_var("DS4_V41_DOUBLE_KERNEL");
    let (a, c, b) = match (a, c, b) {
        (Some(a), Some(c), Some(b)) => (a, c, b),
        // The precondition above (`!dir.is_dir()`) is the ONLY legitimate skip:
        // it is tested before any walk is invoked, so "absent model" and "walk
        // failed" stay distinguishable. Here the walks WERE invoked and returned
        // `None`, which means one of them errored. Reporting that as a skip
        // prints the same thing as "the model is missing" while a failure goes
        // unexamined -- the defect this gate exists to catch.
        _ => panic!(
            "the sharded walk did not run: one of the three arms returned None AFTER being \
             asked to walk. A walk that was invoked and failed is a FAILURE, not a skip."
        ),
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let disp = |r: &Run| -> u64 { r.dispatches };
    // The arm must have fired, and "fired" here means MORE dispatches. A
    // pattern that matches no kernel name leaves the total untouched, which is
    // exactly how a typo in the name would otherwise read as a clean null.
    assert!(
        disp(&c) > disp(&a),
        "{want}: the doubled arm issued {} dispatches and the control {} -- the \
         pattern matched no kernel, so this comparison proves nothing",
        disp(&c),
        disp(&a)
    );
    assert_eq!(a.argmax, b.argmax, "the control path's argmaxes are not reproducible");
    assert_eq!(bits(&a.top), bits(&b.top), "the control path's top logits are not reproducible");
    assert_eq!(
        a.argmax, c.argmax,
        "doubling {want} changed the argmax, so it does not write its output \
         idempotently and cannot be priced this way: {:?} vs {:?}",
        a.argmax, c.argmax
    );
    assert_eq!(
        bits(&a.top),
        bits(&c.top),
        "doubling {want} changed the top logit, so it accumulates rather than writes"
    );
    eprintln!(
        "double gate: {want} doubled -- {} dispatches vs {}, logits bit-identical over {} \
         positions",
        disp(&c),
        disp(&a),
        a.argmax.len()
    );
}

#[test]
fn a_whole_token_walks_both_exports() {
    let _serial = env_gate();
    // The same two tokens `v41_forward` uses, so the runs are comparable.
    // DS4_V41_TOKENS_FILE supplies a longer REAL token sequence, encoded with the
    // model's own vocabulary and merge ranks. The fixture is twelve tokens, which is
    // too short for a routing-locality question, and feeding the model's own argmax
    // back degenerated (301 positions, 8 distinct tokens). Teacher-forcing real ids
    // has neither problem: the sequence is coherent and does not depend on the
    // engine's generation quality at all.
    let tokens: Vec<i32> = match std::env::var("DS4_V41_TOKENS_FILE") {
        Ok(path) => std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("DS4_V41_TOKENS_FILE {path}: {e}"))
            .lines()
            .filter(|l| !l.trim().is_empty())
            .take(positions_run())
            .map(|l| l.trim().parse().expect("a token"))
            .collect(),
        Err(_) => include_str!("v41_ref/france_meander_tokens.txt")
            .lines()
            .take(positions_run())
            .map(|l| l.trim().parse().expect("a token"))
            .collect(),
    };

    // UD-IQ1_S first: it is on internal NVMe while the Q2-imatrix export is on
    // a USB volume, and the cold walk is page-fault bound, so the slow one
    // should not decide whether the fast one ever reports.
    let iq1s = run_sharded("UD-IQ1_S", &iq1s_dir(), &tokens);
    // The USB-backed export costs ~450 s a token, so a long run opts out of it
    // with DS4_V41_SKIP_Q2=1 rather than spending an hour to re-confirm it.
    let q2 = if std::env::var("DS4_V41_SKIP_Q2").as_deref() == Ok("1") {
        eprintln!("SKIP Q2-imatrix: DS4_V41_SKIP_Q2=1");
        None
    } else {
        run_single("Q2-imatrix", &q2_path(), &tokens)
    };

    if let Some(r) = &q2 {
        // That export is Q8_0 on both, so the fused paths must have run.
        assert!(r.report.fused_attn_output, "Q2-imatrix: the fused attention output did not run");
    }
    if let Some(r) = &iq1s {
        // And UD-IQ1_S is K-quant on both, so it must have taken the general path.
        assert!(
            !r.report.fused_attn_output,
            "UD-IQ1_S took the Q8_0 fused attention output, which cannot read a K-quant"
        );
    }

    if let (Some(a), Some(b)) = (&q2, &iq1s) {
        // Cross-quantisation agreement, reported rather than asserted tightly:
        // the UD-IQ1_S run has no engram rows (see `run_sharded`), so a
        // disagreement here is expected and the number is the interesting part.
        for pos in 0..tokens.len() {
            eprintln!(
                "position {pos}: Q2-imatrix argmax {} (top {:.3}) vs UD-IQ1_S argmax {} (top {:.3})",
                a.argmax[pos], a.top[pos], b.argmax[pos], b.top[pos]
            );
        }
    }
    // WHERE the command buffers go. Each one is a host block, so this is a
    // ranking of what chaining buys, and it is the only way to aim that work:
    // 1883 a token is a number, and "most of them are in the matvecs" is a plan.
    if let Some(r) = &iq1s {
        // Ranked by TIME, with the count beside it. Removing 280 of 1883
        // command buffers moved the wall clock 3%, so the count ranks the wrong
        // quantity; it is kept because count-per-time is what says whether a
        // site is many cheap calls or few expensive ones.
        let mut sites: Vec<(&str, u64, u64)> = r
            .by_site
            .iter()
            .copied()
            .zip(r.by_site_ns.iter().copied())
            .filter(|((_, n), ns)| *n > 0 || *ns > 0)
            .map(|((s, n), ns)| (s, n, ns))
            .collect();
        sites.sort_by_key(|(_, _, ns)| std::cmp::Reverse(*ns));
        let total_n: u64 = sites.iter().map(|(_, n, _)| n).sum();
        let total_ns: u64 = sites.iter().map(|(_, _, ns)| ns).sum();
        eprintln!(
            "UD-IQ1_S a token, by site ({total_n} command buffers, {:.2} s attributed):",
            total_ns as f64 / 1e9
        );
        for (site, n, ns) in &sites {
            eprintln!(
                "    {site:16} {:7.0} ms {:5.1}%   {n:5} cbs  {:6.2} ms a cb",
                *ns as f64 / 1e6,
                100.0 * *ns as f64 / total_ns.max(1) as f64,
                *ns as f64 / 1e6 / (*n).max(1) as f64
            );
        }
        assert_eq!(
            total_n,
            r.command_buffers + r.host_charges,
            "the attribution does not sum to the total (cbs + host charges)"
        );
    }

    for (label, r) in [("Q2-imatrix", &q2), ("UD-IQ1_S", &iq1s)] {
        if let Some(r) = r {
            let scored: Vec<(usize, u32, u32)> = r
                .argmax
                .iter()
                .enumerate()
                .filter_map(|(p, a)| reference_argmax(p).map(|x| (p, *a, x)))
                .collect();
            let hits = scored.iter().filter(|(_, a, x)| a == x).count();
            eprintln!(
                "{label}: argmax agrees with the reference's own dump at {hits}/{} positions",
                scored.len()
            );
            for (p, a, x) in &scored {
                if a != x {
                    eprintln!("    position {p}: ours {a}, reference {x}");
                }
            }
            // No threshold asserted. The reference's dump is a DIFFERENT export
            // of the model, so the right rate is not known a priori and a
            // threshold would be a number invented to pass. What IS asserted is
            // that the walk is not producing noise: a run agreeing on NOTHING
            // over several positions would be a port that happens to be finite.
            // Not asserted when the tokens were overridden: the reference dump is the
            // reference engine's run of the FIXTURE prompt, so against another token
            // sequence agreement is zero by construction rather than by breakage. The
            // assertion stays exactly as it is for the default path, which is the one
            // it was written for -- a run on other tokens simply has no reference to
            // agree with, and pretending otherwise would either fail a sound walk or
            // weaken the check for everyone.
            let overridden = std::env::var("DS4_V41_TOKENS_FILE").is_ok();
            if scored.len() >= 4 && !overridden {
                assert!(
                    hits > 0,
                    "{label}: the argmax agrees with the reference at none of {} positions, \
                     which is what a broken walk producing plausible numbers looks like",
                    scored.len()
                );
            }
        }
    }
    assert!(
        q2.is_some() || iq1s.is_some(),
        "neither export is available, so this test checked nothing"
    );
    eprintln!("the walk completed {N_LAYER} layers on every available export");
}

/// The recycled output pool must not change a single logit, and the POISON arm
/// is what makes that claim mean anything.
///
/// 1648 allocations a token cost 11 ms, and recycling them is worth a measured
/// -15.1 ms (SE 3.2) at 0.20 GiB held over. The hazard is that a recycled buffer
/// arrives holding the previous token's bytes where a fresh one from Metal
/// happens to arrive zeroed -- happens to, because Metal promises nothing of the
/// kind, so a kernel that writes only part of its output is relying on an
/// allocator detail. `DS4_V41_OUT_POOL_POISON=1` fills every recycled buffer
/// with 0xA5 first, and without it this gate could not tell "nothing relies on
/// a zero background" from "the previous token's bytes happened to match".
///
/// This gate also asserts the pool RECYCLED. The first version of it reported
/// identical logits while keying the free list on `buffer.length()` -- which
/// Metal rounds up to a page -- so 0 of 1648 were ever reused and the arms were
/// the same arm. A pool that recycles nothing is bit-identical for a reason that
/// has nothing to do with safety.
///
/// COVERAGE. The shard set is K-quant on both halves and takes the general
/// attention-output path; the Q2-imatrix export is Q8_0 and takes the FUSED one,
/// which this gate never touched. That export is a single 365 GB file on a USB
/// volume, so it is opt-in with `DS4_V41_POOL_GATE_Q2=1` -- and the skip prints
/// what is therefore unproven, because a gate that silently covers one of two
/// code paths reads exactly like a gate that covers both.
///
/// Cost, measured rather than feared: 46.7 s for both exports' four positions
/// and two arms with that volume warm. The 450 s a token on record is the COLD
/// walk, which is a different measurement.
#[test]
fn the_recycled_output_pool_does_not_change_the_logits() {
    let _serial = env_gate();
    // LONG ENOUGH FOR EVICTION TO FIRE. At four positions neither bound is ever
    // reached: age evicts at 8 tokens idle and the byte cap at 512 MiB, so the
    // gate that proved this pool safe had never run a single eviction. 24
    // positions with the cap forced to 32 MiB puts both paths under the poison.
    let n: usize = std::env::var("DS4_V41_POOL_GATE_POSITIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let tokens: Vec<i32> = (0..n).map(|i| 100 + (i as i32 * 7) % 4000).collect();
    // One comparison, run against whichever export the caller has. `open` is the
    // only difference between the two, so neither can drift from the other.
    let compare = |label: &str,
                   open: &dyn Fn(&str, &[i32]) -> Option<Run>,
                   want_fused: bool|
     -> bool {
        let arm = |pooled: bool| -> Option<Run> {
            if pooled {
                std::env::set_var("DS4_V41_OUT_POOL", "1");
                std::env::set_var("DS4_V41_OUT_POOL_POISON", "1");
                // A cap this tight evicts on nearly every token, so the LRU
                // path runs under the poison rather than only in a benchmark.
                std::env::set_var("DS4_V41_OUT_POOL_CAP_MIB", "32");
            } else {
                // "0", because the pool is default ON: removing the variable
                // would make the control arm the treated arm, and the only
                // thing that would catch it is the `fresh.out_recycled == 0`
                // assertion below -- which is exactly why that assertion is
                // there, but a gate should not depend on its own safety net.
                std::env::set_var("DS4_V41_OUT_POOL", "0");
                std::env::remove_var("DS4_V41_OUT_POOL_POISON");
            }
            let r = open(if pooled { "pooled+poisoned" } else { "fresh" }, &tokens);
            std::env::remove_var("DS4_V41_OUT_POOL");
            std::env::remove_var("DS4_V41_OUT_POOL_POISON");
            std::env::remove_var("DS4_V41_OUT_POOL_CAP_MIB");
            r
        };
        let (fresh, pooled) = match (arm(false), arm(true)) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                eprintln!("SKIP {label}: it did not open. Nothing was compared.");
                return false;
            }
        };
        // THE BRANCH. Without this the Q2 arm could run the general path and
        // report success for coverage it never had.
        assert_eq!(
            pooled.report.fused_attn_output, want_fused,
            "{label}: fused attention output ran = {}, wanted {want_fused}, so this \
             arm did not exercise the path it was added for",
            pooled.report.fused_attn_output
        );
        assert!(
            pooled.out_recycled * 2 > pooled.out_allocs,
            "{label}: the pool recycled only {} of {} allocations, so this gate \
             compared a pool that barely ran -- bit-identity here would say \
             nothing about recycling",
            pooled.out_recycled,
            pooled.out_allocs
        );
        assert_eq!(
            fresh.out_recycled, 0,
            "{label}: the control arm recycled {} buffers, so the arms were not different",
            fresh.out_recycled
        );
        assert_eq!(
            fresh.argmax, pooled.argmax,
            "{label}: the poisoned pool changed the argmax sequence: {:?} fresh \
             against {:?} pooled",
            fresh.argmax, pooled.argmax
        );
        assert_eq!(
            fresh.top, pooled.top,
            "{label}: the poisoned pool changed the top logit: {:?} fresh against {:?} pooled",
            fresh.top, pooled.top
        );
        // THE EVICTION ITSELF. A cap of 32 MiB against a 0.20 GiB-a-token ask
        // must leave the pool well under what one token allocates; if it does
        // not, nothing was evicted and this arm proved only what the
        // four-position version proved.
        assert!(
            pooled.out_pool_bytes < 64 * 1024 * 1024,
            "{label}: the pool holds {} bytes under a 32 MiB cap, so eviction did \
             not run and the poison never covered it",
            pooled.out_pool_bytes
        );
        eprintln!(
            "{label}: the recycled pool is bit-identical over {} positions -- {} of {} \
             allocations recycled and poisoned, {} keys / {:.1} MiB held under a 32 MiB \
             cap, fused attention output {}, argmax {:?} unchanged",
            pooled.argmax.len(),
            pooled.out_recycled,
            pooled.out_allocs,
            pooled.out_pool_keys,
            pooled.out_pool_bytes as f64 / (1024.0 * 1024.0),
            pooled.report.fused_attn_output,
            pooled.argmax
        );
        true
    };

    let dir = iq1s_dir();
    let mut covered = 0;
    if dir.is_dir() {
        let open = |label: &str, t: &[i32]| run_sharded(label, &dir, t);
        covered += compare("UD-IQ1_S (general attention output)", &open, false) as u32;
    } else {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
    }
    let q2 = q2_path();
    if std::env::var("DS4_V41_POOL_GATE_Q2").as_deref() == Ok("1") && q2.is_file() {
        let open = |label: &str, t: &[i32]| run_single(label, &q2, t);
        covered += compare("Q2-imatrix (fused attention output)", &open, true) as u32;
    } else {
        eprintln!(
            "NOT COVERED: the Q2-imatrix export at {} was not run, so the pool's \
             bit-identity is unproven on the Q8_0 FUSED attention-output path. \
             Set DS4_V41_POOL_GATE_Q2=1 (46.7 s with that volume warm).",
            q2.display()
        );
    }
    assert!(covered > 0, "no export was compared, so this gate checked nothing");
}

/// TWO SESSIONS ON ONE BRIDGE, ADVANCED IN AN INTERLEAVED SCHEDULE.
///
/// The four-slot KPI is defined as `sum(generated-1)/sum(end - first chunk)`
/// and reaches 4x per-slot "only when the requests actually decode in one
/// step" (cluster_kpi's own protocol note). We measure 0.98x of ONE slot, and
/// bank_four pins the shape: four ~28 s windows summing to 112.4 s sit inside a
/// 992 s wall, so the slots take turns in a serial stream.
///
/// Before any serving-path rewrite, the cheap question is whether a
/// second session can even keep its own state while a first is advanced
/// between its steps. `42adf2b` keyed the device KV mirrors by (slot, layer),
/// which is what should make that true. This test is the executable form of
/// that claim, and it is deliberately COUNTS-BASED: it asserts bit-identity of
/// each session's logits under interleaving and points at the slot mirrors,
/// rather than quoting a wall-clock ratio that this host's 39% drift would
/// make meaningless.
///
/// It is NOT a concurrency measurement. Two sessions interleaved on one host
/// thread still serialise: each `decode_step` commits and waits per buffer. It
/// answers "is the state separable", which is the precondition for the
/// scheduler work, and nothing about overlap.
///
/// The validity gate: if both sessions were silently the same slot, the test
/// would pass on identical state and prove nothing. So the second session is
/// required to be constructed on a DIFFERENT slot, and the two slots' device
/// window rows are asserted to DIFFER. The two sessions are deliberately fed
/// different token streams, because two sessions given the same tokens have
/// byte-identical rows for a legitimate reason -- which would make that check
/// pass on aliased slots. A first version of this test made exactly that
/// mistake and reported a false alias.
#[test]
fn two_interleaved_sessions_keep_their_own_state() {
    let _serial = env_gate();
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let source = V41Source::Sharded(&g);
    let Some(bridge) = V41Bridge::open().ok() else {
        eprintln!("SKIP: no Metal bridge here.");
        return;
    };
    let slices = g.shard_slices();
    for (sl, path) in slices.iter().zip(paths.iter()) {
        unsafe { bridge.register_mapping_file(sl, path) };
    }
    let layout = ds4_engine::engram::EngramLayout::from_gguf(g.meta_gguf())
        .expect("this export does not describe its own engram");
    let new_engram = || -> Box<dyn ds4_engine::engram::EngramRows> {
        Box::new(
            ds4_engine::engram::EngramReader::open_sharded(&g, &paths, layout.clone())
                .expect("open the engram reader"),
        )
    };

    // The two slots, asserted distinct so a scheduler bug cannot hide here.
    let (slot_a, slot_b) = (0usize, 1usize);
    assert_ne!(
        slot_a, slot_b,
        "the two sessions must occupy different slots, or this compares a \
         session with itself and passes on aliased state"
    );

    // DIFFERENT TOKEN STREAMS, deliberately. Two sessions fed the same tokens
    // have byte-identical KV rows for a legitimate reason, which would make the
    // ring-divergence check below pass on aliased slots -- it only means
    // something if the two sessions are supposed to differ. B's stream is A's
    // shifted, so the two windows overlap in position but not in content.
    let tokens_a: Vec<i32> = (0..4).map(|i| 100 + i * 7).collect();
    let tokens_b: Vec<i32> = (0..4).map(|i| 400 + i * 13).collect();
    assert_ne!(tokens_a, tokens_b, "the two sessions must be given different work");

    // SOLO: one session walked alone, which is the reference the interleaved
    // run must reproduce. Reproducibility alone would only say the schedule is
    // deterministic; matching the solo walk is what says the OTHER session's
    // steps did not perturb this one.
    let solo = |slot: usize, tokens: &[i32]| -> Vec<u32> {
        let mut state = V41State::new(&shape);
        let mut pre = Vec::new();
        let mut engram = new_engram();
        let mut amax = Vec::new();
        for (pos, tok) in tokens.iter().enumerate() {
            let (out, _report) = v41_step::decode_step(
                &bridge, &source, &shape, &mut state, slot, pos as u32, *tok,
                engram.as_mut(), &mut pre, &mut (), true,
            )
            .unwrap_or_else(|e| panic!("solo slot {slot} position {pos}: {e}"));
            amax.push(check_run("solo", &out, &shape, pos as u32).0);
        }
        amax
    };
    let solo_a = solo(slot_a, &tokens_a);
    let solo_b = solo(slot_b, &tokens_b);

    // Run BOTH sessions once, interleaved A,B,A,B..., each holding its own
    // `V41State` and its own engram history across the loop.
    let interleaved = || -> (Vec<u32>, Vec<u32>) {
        let mut sa = V41State::new(&shape);
        let mut sb = V41State::new(&shape);
        let mut pa = Vec::new();
        let mut pb = Vec::new();
        let mut ea = new_engram();
        let mut eb = new_engram();
        let mut amax = Vec::new();
        let mut bmax = Vec::new();
        for pos in 0..tokens_a.len() {
            // Session A's step for this position, then B's. Nothing about A's
            // step is allowed to depend on B having run or not run.
            let (oa, _) = v41_step::decode_step(
                &bridge, &source, &shape, &mut sa, slot_a, pos as u32, tokens_a[pos],
                ea.as_mut(), &mut pa, &mut (), true,
            )
            .unwrap_or_else(|e| panic!("interleaved A position {pos}: {e}"));
            let (ob, _) = v41_step::decode_step(
                &bridge, &source, &shape, &mut sb, slot_b, pos as u32, tokens_b[pos],
                eb.as_mut(), &mut pb, &mut (), true,
            )
            .unwrap_or_else(|e| panic!("interleaved B position {pos}: {e}"));
            amax.push(check_run("interleaved A", &oa, &shape, pos as u32).0);
            bmax.push(check_run("interleaved B", &ob, &shape, pos as u32).0);
        }
        // Each session's own index cache grows once per position: the local
        // half of the state that must survive interleaving.
        assert_eq!(
            sa.index_rows(3, shape.n_indexer_head_dim),
            tokens_a.len(),
            "session A's index cache did not grow once per position while interleaved"
        );
        assert_eq!(
            sb.index_rows(3, shape.n_indexer_head_dim),
            tokens_b.len(),
            "session B's index cache did not grow once per position while interleaved"
        );
        (amax, bmax)
    };

    let (a_max, b_max) = interleaved();
    // Reproducibility first: the interleaved schedule must be deterministic, or
    // the comparison below is against noise.
    let (a_max2, b_max2) = interleaved();
    assert_eq!(a_max, a_max2, "session A's interleaved argmaxes are not reproducible");
    assert_eq!(b_max, b_max2, "session B's interleaved argmaxes are not reproducible");

    // THE CLAIM: interleaving must not change either session's answer. If slot
    // separation is incomplete, B's steps land on A's rows (or vice versa) and
    // the argmax sequence diverges from the solo walk here.
    assert_eq!(
        a_max, solo_a,
        "session A's argmaxes changed when B was interleaved between its steps: \
         {:?} interleaved vs {:?} solo",
        a_max, solo_a
    );
    assert_eq!(
        b_max, solo_b,
        "session B's argmaxes changed when A was interleaved between its steps: \
         {:?} interleaved vs {:?} solo",
        b_max, solo_b
    );

    // The device mirrors are per-slot, so the two slots must be able to hold
    // DIFFERENT rows at once. This is the aliasing detector: before 42adf2b both
    // sessions blitted into one 128-row ring at `pos % 128`, so a second session
    // advancing a position would overwrite the first's row. Both sessions are
    // now fed DIFFERENT tokens, so identical snapshots here can only mean the
    // two slots are sharing one mirror.
    let snap_a = bridge.window_snapshot(slot_a);
    let snap_b = bridge.window_snapshot(slot_b);
    let mut differing_layers = 0usize;
    for (la, lb) in snap_a.iter().zip(snap_b.iter()) {
        if let (Some(ra), Some(rb)) = (la.as_ref(), lb.as_ref()) {
            let same = ra.len() == rb.len()
                && ra.iter().zip(rb.iter()).all(|(x, y)| x.to_bits() == y.to_bits());
            if !same {
                differing_layers += 1;
            }
        }
    }
    eprintln!(
        "two-session slot separation: {} layer(s) differ between slot {} and slot {} \
         ({} of {} layers hold device rows)",
        differing_layers,
        slot_a,
        slot_b,
        snap_a.iter().filter(|r| r.is_some()).count(),
        snap_a.len()
    );
    assert!(
        snap_a.iter().any(|r| r.is_some()),
        "neither slot holds any device window rows after four decoded positions, \
         so the divergence check below would pass vacuously"
    );
    assert!(
        differing_layers > 0,
        "slots {slot_a} and {slot_b} hold identical window rows after both sessions \
         advanced different token streams -- the slot key is not separating them, so \
         one session's rows are landing in the other's mirror"
    );
    eprintln!(
        "two interleaved sessions: A argmax {a_max:?} over {} tokens, B argmax \
         {b_max:?} over {} tokens; each matched its solo walk bit for bit and the \
         slot mirrors stayed separate",
        tokens_a.len(),
        tokens_b.len()
    );
}

/// The widened entry point must agree with the single-token walk it replaces.
///
/// `decode_step_batch` exists so several slots can share one forward pass. The
/// first increment implements only `n_tokens == 1`, by delegating -- so equality
/// there is true BY CONSTRUCTION and this gate cannot fail for a reason that
/// would matter later. It is still worth running: it pins the signature, the
/// per-slot argument threading, and the return shape, so that when the N-wide
/// body lands underneath the SAME signature, this gate is already in place to
/// catch it.
///
/// Compared as BIT PATTERNS for the reason the phase gate records: both arms run
/// the same kernels on the same inputs, so anything but equality is a real
/// difference, and `NaN == NaN` being false makes a float comparison report
/// differences where the bits agree.
///
/// The arm is also proved LIVE. A gate whose treatment arm silently fell back to
/// the control would pass and prove nothing, so this asserts that the same entry
/// point REFUSES `n_tokens > 1` -- if that refusal ever disappears, the widened
/// body has landed and this gate needs its N-wide comparison instead.
#[test]
fn the_batched_entry_agrees_with_the_single_token_walk() {
    let _serial = env_gate();
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        eprintln!("SKIP: the shard dir holds no .gguf files. Nothing was compared.");
        return;
    }
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let source = V41Source::Sharded(&g);
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("SKIP: no Metal device ({e}). Nothing was compared.");
            return;
        }
    };
    // SAFETY: `g` owns the mappings and is declared before `bridge`, so the
    // bridge drops first and no cached window outlives the memory it points at.
    let slices = g.shard_slices();
    for (sl, path) in slices.iter().zip(paths.iter()) {
        unsafe { bridge.register_mapping_file(sl, path) };
    }
    let tokens: Vec<i32> = (0..2).map(|i| 100 + i * 7).collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();

    let layout = ds4_engine::engram::EngramLayout::from_gguf(g.meta_gguf());
    let layout = match layout {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: this export does not describe its own engram ({e}).");
            return;
        }
    };
    let new_engram = || -> Option<Box<dyn ds4_engine::engram::EngramRows>> {
        match ds4_engine::engram::EngramReader::open_sharded(&g, &paths, layout.clone()) {
            Ok(r) => Some(Box::new(r) as Box<dyn ds4_engine::engram::EngramRows>),
            Err(e) => {
                eprintln!("SKIP: the engram reader would not open ({e}). Nothing was compared.");
                None
            }
        }
    };

    // CONTROL: the single-token walk, `decode_step` called once per position.
    //
    // The walk is a closure over a slot because the bridge keeps ONE device
    // window mirror per (slot, layer) -- it is uploaded from the host ring on
    // first use and only the new row is blitted after that. Pointing both arms
    // at slot 0 would run the second arm on top of the first arm's KV ring, and
    // then every position after the first would differ for a reason that has
    // nothing to do with the entry point. Giving each arm its own slot is what
    // keeps the comparison about the code path. It is a legitimate thing to do
    // here because both arms are slot 0 of their own timeline: same tokens, same
    // positions, a state they built themselves.
    let single = |slot: usize| -> Option<(Vec<Vec<u32>>, Vec<bool>)> {
        let mut state = V41State::new(&shape);
        let Some(mut engram) = new_engram() else { return None };
        let mut pre = Vec::new();
        let mut logits: Vec<Vec<u32>> = Vec::new();
        let mut fused: Vec<bool> = Vec::new();
        for (pos, tok) in tokens.iter().enumerate() {
            match v41_step::decode_step(
                &bridge, &source, &shape, &mut state, slot, pos as u32, *tok,
                engram.as_mut(), &mut pre, &mut (), true,
            ) {
                Ok((out, report)) => {
                    logits.push(bits(&out));
                    fused.push(report.fused_attn_output);
                }
                // HARD FAILURE, not a skip. A bailed reference yields no logits,
                // and every consumer of `None` below returns without asserting
                // anything, so the harness reported PASS while this gate compared
                // NOTHING. That is how it passed vacuously for a long time; see
                // the ledger row. `capture = true` is what makes this walk the
                // independent host-readback reference, so an error here is news,
                // never a reason to stop looking.
                Err(e) => panic!("the single-token reference walk did not run: {e}"),
            }
        }
        Some((logits, fused))
    };

    // The N-wide gate needs a control that walks ONE token at ONE position on a
    // given slot. `single` above cannot serve: it always walks the two-token
    // `tokens` vector, so its first entry is token 100 no matter which slot it
    // is handed. Using it for token 107 would compare the batch's token 107
    // against a walk of token 100, which differs for a reason that has nothing
    // to do with the widened body. This closure takes the token explicitly.
    let solo = |slot: usize, tok: i32| -> Option<(Vec<u32>, bool)> {
        let mut state = V41State::new(&shape);
        let Some(mut engram) = new_engram() else { return None };
        let mut pre = Vec::new();
        match v41_step::decode_step(
            &bridge, &source, &shape, &mut state, slot, 0, tok,
            engram.as_mut(), &mut pre, &mut (), true,
        ) {
            Ok((out, report)) => Some((bits(&out), report.fused_attn_output)),
            // HARD FAILURE, not a skip -- same reason as in `single` above: the
            // N-wide section below would otherwise compare against nothing and
            // pass. This is a reference walk, so its error is a defect in the
            // reference or in the shape, and both are worth failing on.
            Err(e) => panic!("the explicit-token reference walk did not run: {e}"),
        }
    };

    // TREATMENT: the batched entry point at N == 1, one slot's worth of
    // arguments, same tokens, same positions.
    let batched = |slot: usize| -> Option<(Vec<Vec<u32>>, Vec<bool>)> {
        let mut state = V41State::new(&shape);
        let Some(mut engram) = new_engram() else { return None };
        let mut pre = Vec::new();
        let mut logits: Vec<Vec<u32>> = Vec::new();
        let mut fused: Vec<bool> = Vec::new();
        for (pos, tok) in tokens.iter().enumerate() {
            // The engram trait is `rows_for(&mut self, ..)` and nothing else --
            // deliberately, because the history advances inside the call. So a
            // reader cannot be cloned or rebound per arm; it is BORROWED here
            // and walked in position order, which is the contract.
            let mut states = [&mut state];
            let mut engrams: [&mut dyn ds4_engine::engram::EngramRows; 1] = [engram.as_mut()];
            let mut pres: [&mut Vec<f32>; 1] = [&mut pre];
            let one = [*tok];
            let slot_of = [slot];
            match v41_step::decode_step_batch(
                &bridge, &source, &shape, &mut states, &slot_of, &one, pos as u32,
                &mut engrams, &mut pres, &mut (), true,
            ) {
                Ok((l, reports)) => {
                    assert_eq!(l.len(), 1, "N==1 returned {} logits vectors", l.len());
                    assert_eq!(reports.len(), 1, "N==1 returned {} report(s)", reports.len());
                    logits.push(bits(&l[0]));
                    fused.push(reports[0].fused_attn_output);
                }
                // The batched entry point was ASKED to walk and came back an
                // error. This test exists to gate exactly that path, so a
                // failure here must be loud: returning `None` would let the
                // whole gate report PASSED with zero assertions run, which is
                // the hole this file closes.
                Err(e) => panic!("the batched entry point did not run: {e}"),
            }
        }
        Some((logits, fused))
    };

    let cslot = 0usize;
    // The treatment gets its own slot, asserted DISTINCT so that a driver change
    // which made every session land on slot 0 cannot quietly turn this back into
    // the arm-on-top-of-arm comparison.
    let tslot = 1usize;
    assert_ne!(cslot, tslot, "the two arms must walk on different device slots");
    // A `None` here can only mean the engram reader declined to open: that is a
    // precondition evaluated before any walk is invoked, and it prints its own
    // SKIP line. Every walk that WAS invoked either produced logits or panicked
    // inside the closure above. Re-state the skip loudly so this exit can never
    // be confused with the old silent pass it replaced.
    let Some((control, control_fused)) = single(cslot) else {
        eprintln!("SKIP: the engram reader would not open, so no walk ran. Nothing was compared.");
        return;
    };
    let Some((treated, treated_fused)) = batched(tslot) else {
        eprintln!("SKIP: the engram reader would not open, so no walk ran. Nothing was compared.");
        return;
    };

    assert_eq!(
        control.len(),
        treated.len(),
        "the two arms walked a different number of positions"
    );
    // Diagnose a mismatch before asserting on it: an off-by-one in the engram
    // history looks nothing like unrelated state, and the two need different
    // fixes. Report which control position each treated position matches best.
    for i in 0..treated.len() {
        let mut best = (usize::MAX, 0usize, 0usize);
        for (j, c) in control.iter().enumerate() {
            let d = c.iter().zip(treated[i].iter()).filter(|(a, b)| a != b).count();
            if d < best.0 {
                best = (d, j, c.len());
            }
        }
        eprintln!(
            "batch gate: treated position {i} best-matches control position {} \
             ({}/{} floats differ)",
            best.1, best.0, best.2
        );
    }
    for i in 0..control.len() {
        assert_eq!(
            control[i], treated[i],
            "position {i}: the batched entry point's logits are not bit-identical to the \
             single-token walk ({} of {} floats differ)",
            control[i].iter().zip(treated[i].iter()).filter(|(a, b)| a != b).count(),
            control[i].len()
        );
    }
    assert_eq!(
        control_fused, treated_fused,
        "the two arms disagreed on whether the fused attention-output path ran"
    );

    // The delegation is gone, so the arm above is no longer the whole story:
    // `decode_step_batch` now runs its own N-wide body. Below, four tokens at ONE
    // position go through a single widened call, and each is compared to a
    // single-token walk of its OWN token, at the SAME slot. Same slot per index
    // is the point: a slot carries the KV ring, so comparing slot 3's batched
    // output against a control that walked on slot 0 would be an arm-to-arm
    // confound -- exactly the mistake an earlier revision of this gate made.
    let wide_tokens: Vec<i32> = (0..4).map(|i| 100 + i * 7).collect();
    let mut control4: Vec<(Vec<u32>, bool)> = Vec::new();
    for i in 0..4usize {
        match solo(i, wide_tokens[i]) {
            Some(c) => control4.push(c),
            None => return,
        }
    }

    let mut four_states: Vec<V41State> = (0..4).map(|_| V41State::new(&shape)).collect();
    let mut four_p0: Vec<f32> = Vec::new();
    let mut four_p1: Vec<f32> = Vec::new();
    let mut four_p2: Vec<f32> = Vec::new();
    let mut four_p3: Vec<f32> = Vec::new();
    let mut four_pres: [&mut Vec<f32>; 4] = [&mut four_p0, &mut four_p1, &mut four_p2, &mut four_p3];
    let mut four_e0 = match new_engram() { Some(e) => e, None => return };
    let mut four_e1 = match new_engram() { Some(e) => e, None => return };
    let mut four_e2 = match new_engram() { Some(e) => e, None => return };
    let mut four_e3 = match new_engram() { Some(e) => e, None => return };
    let mut four_engrams: [&mut dyn ds4_engine::engram::EngramRows; 4] =
        [four_e0.as_mut(), four_e1.as_mut(), four_e2.as_mut(), four_e3.as_mut()];
    let mut four_states_ref: Vec<&mut V41State> = four_states.iter_mut().collect();
    let wide = match v41_step::decode_step_batch(
        &bridge,
        &source,
        &shape,
        &mut four_states_ref,
        &[0, 1, 2, 3],
        &wide_tokens,
        0,
        &mut four_engrams,
        &mut four_pres,
        &mut (),
        true,
    ) {
        Ok(v) => v,
        // HARD FAILURE, not a skip. Returning here would leave the whole N-wide
        // comparison unexecuted -- zero assertions, harness PASS -- which is the
        // vacuous pass this test is supposed to prevent. If the widened body
        // cannot run, that IS the finding.
        Err(e) => panic!("the widened N==4 batched call did not run: {e}"),
    };
    assert_eq!(
        wide.0.len(),
        4,
        "the widened call returned {} logits vectors, not 4",
        wide.0.len()
    );
    assert_eq!(
        wide.1.len(),
        4,
        "the widened call returned {} reports, not 4",
        wide.1.len()
    );

    let mut differed_total = 0usize;
    for i in 0..4 {
        let got = bits(&wide.0[i]);
        let want = &control4[i].0;
        assert_eq!(
            got.len(),
            want.len(),
            "token {i}: the widened call produced {} logits, the single-token walk {}",
            got.len(),
            want.len()
        );
        let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
        differed_total += differ;
        eprintln!(
            "wide gate: slot {i} token {} ({}/{} floats differ)",
            wide_tokens[i],
            differ,
            got.len()
        );
        assert_eq!(
            differ, 0,
            "token {i} at slot {i}: the widened body differs from the single-token walk \
             in {differ} of {} logits",
            got.len()
        );
        assert_eq!(
            wide.1[i].fused_attn_output, control4[i].1,
            "token {i} at slot {i}: the widened body reports fused_attn_output = {}, the \
             single-token walk {}",
            wide.1[i].fused_attn_output,
            control4[i].1
        );
    }
    eprintln!(
        "wide gate: 4 tokens at one position, distinct slots 0..3, {differed_total} of {} \
         floats differ from the four independent single-token walks; fused_attn_output \
         agrees on all four",
        4 * control4[0].0.len()
    );
}

/// The phase-A command-buffer merge, gated on bit identity where it RUNS.
///
/// `the_batched_entry_agrees_with_the_single_token_walk` above passes
/// `capture = true`, which forces the host-readback reference walk and is exactly
/// what makes it an independent reference. The merge's own contract is the
/// opposite: it exists to drop host reads, so the configuration that must be
/// bit-identical is `capture = false` with `DS4_V41_MERGE=1`. Nothing checked
/// that, so a merged run that produced all-zero logits (129280 of 129280 floats,
/// argmax pinned at the last index) still left the gate green.
///
/// Two things are asserted, and the first keeps the second honest:
///
/// - the merged arm really merges. The merge folds a stage into a command buffer
///   a later stage shares, so on the arm that can carry one it must LOWER the
///   open count; an arm that quietly declined would compare two identical runs
///   and prove nothing. The default phase set leaves the output chain unfused and
///   the merge must decline there (see `merge_fuses` in `v41_step`), so the
///   engaging arm sets `DS4_V41_PHASE_ATTN_OUT=1`.
/// - every logit is bit-identical, merge off versus merge on, as `f32::to_bits`.
///
/// N=1 is a control in the sense that the cross-slot carrier has nothing to
/// share with, so the DEFAULT unfused count must not move; the fused N=1 arm
/// still folds stages WITHIN the one slot and so does get cheaper. Both must be
/// bit-identical either way.
#[test]
fn the_merged_arm_is_bit_identical_where_it_runs() {
    let _serial = env_gate();
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was compared.", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        eprintln!("SKIP: the shard dir holds no .gguf files. Nothing was compared.");
        return;
    }
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let source = V41Source::Sharded(&g);
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("SKIP: no Metal device ({e}). Nothing was compared.");
            return;
        }
    };
    let slices = g.shard_slices();
    for (sl, path) in slices.iter().zip(paths.iter()) {
        unsafe { bridge.register_mapping_file(sl, path) };
    }
    let layout = match ds4_engine::engram::EngramLayout::from_gguf(g.meta_gguf()) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: this export does not describe its own engram ({e}).");
            return;
        }
    };
    let new_engram = || -> Option<Box<dyn ds4_engine::engram::EngramRows>> {
        match ds4_engine::engram::EngramReader::open_sharded(&g, &paths, layout.clone()) {
            Ok(r) => Some(Box::new(r) as Box<dyn ds4_engine::engram::EngramRows>),
            Err(e) => {
                eprintln!("SKIP: the engram reader would not open ({e}). Nothing was compared.");
                None
            }
        }
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();

    // `merge` off/on, `fused` selecting the arm the merge can ride in.
    //
    // The sweep is the WHOLE flag list, not just the two chained flags this test
    // sets. `PHASE_FLAGS` is process-global and the tests in this binary run in
    // one process; a gate that clears only its own two vars reads whatever the
    // previous test left behind, and the default arm then trips the loud bail for
    // a phase the merge never asked for. Every arm starts from a clean list.
    let set_phase = |merge: bool, fused: bool| {
        for k in PHASE_FLAGS {
            std::env::remove_var(k);
        }
        if merge {
            std::env::set_var("DS4_V41_MERGE", "1");
        } else {
            std::env::remove_var("DS4_V41_MERGE");
        }
        if fused {
            std::env::set_var("DS4_V41_PHASE_ATTN_OUT", "1");
            std::env::set_var("DS4_V41_PHASE_ATTN_HEADS", "1");
        } else {
            std::env::remove_var("DS4_V41_PHASE_ATTN_OUT");
            std::env::remove_var("DS4_V41_PHASE_ATTN_HEADS");
        }
    };
    let clear_phase = || {
        std::env::remove_var("DS4_V41_MERGE");
        std::env::remove_var("DS4_V41_PHASE_ATTN_OUT");
        std::env::remove_var("DS4_V41_PHASE_ATTN_HEADS");
        for k in PHASE_FLAGS {
            std::env::remove_var(k);
        }
    };
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(usize::MAX)
    };
    let report = |label: &str, off: &[Vec<u32>], on: &[Vec<u32>], cb_off: u64, cb_on: u64| -> usize {
        let mut differed = 0usize;
        let mut total = 0usize;
        for (i, (a, b)) in off.iter().zip(on.iter()).enumerate() {
            assert_eq!(a.len(), b.len(), "{label} pos {i}: logits length");
            let d = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            differed += d;
            total += a.len();
            let fa: Vec<f32> = a.iter().map(|x| f32::from_bits(*x)).collect();
            let fb: Vec<f32> = b.iter().map(|x| f32::from_bits(*x)).collect();
            eprintln!(
                "merge gate [{label}] pos {i}: {d} of {} floats differ | merge off argmax {} \
                 finite {}/{} | merge on argmax {} finite {}/{}",
                a.len(),
                argmax(&fa),
                fa.iter().filter(|x| x.is_finite()).count(),
                fa.len(),
                argmax(&fb),
                fb.iter().filter(|x| x.is_finite()).count(),
                fb.len()
            );
        }
        eprintln!(
            "merge gate [{label}]: {differed} of {total} floats differ; command buffers \
             {cb_off} -> {cb_on}"
        );
        differed
    };
    // The merge must either engage or, on an arm that cannot carry it, leave the
    // count alone. Anything else makes the bit comparison vacuous or unsafe.
    let check_engagement = |label: &str, fused: bool, cb_off: u64, cb_on: u64| {
        if fused {
            assert!(
                cb_on < cb_off,
                "merge gate [{label}]: the merged arm opened {cb_on} command buffers against \
                 {cb_off} unmerged. It did not engage, so the bit-identity comparison would be \
                 two identical runs and would prove nothing."
            );
        } else {
            assert_eq!(
                cb_on, cb_off,
                "merge gate [{label}]: the unfused merged arm opened {cb_on} command buffers \
                 against {cb_off} unmerged. The merge must decline here -- the unfused output \
                 chain never encodes into the carrier, so opening one strands it and the \
                 readback returns zeros."
            );
        }
    };

    // Single-token walk: `decode_step` per position. Slot per arm, because the
    // bridge keeps ONE device window mirror per (slot, layer) and reusing a slot
    // would run the second arm on the first arm's KV ring. capture = false is the
    // point of this test: it is the configuration the merge is built for.
    let run_single = |merge: bool, fused: bool, slot: usize, tokens: &[i32]| -> (Vec<Vec<u32>>, u64) {
        set_phase(merge, fused);
        let mut state = V41State::new(&shape);
        let mut engram = new_engram()
            .unwrap_or_else(|| panic!("the engram reader did not open; that is a failure, not a skip"));
        let mut pre = Vec::new();
        let mut logits: Vec<Vec<u32>> = Vec::new();
        bridge.reset_cost();
        for (pos, tok) in tokens.iter().enumerate() {
            match v41_step::decode_step(
                &bridge, &source, &shape, &mut state, slot, pos as u32, *tok,
                engram.as_mut(), &mut pre, &mut (), false,
            ) {
                Ok((out, _report)) => logits.push(bits(&out)),
                // Same rule as the repaired gate above: a reference that cannot
                // run is a FAILURE. A silent `None` here would let "the merge
                // agreed" and "the merge never ran" print the same thing.
                Err(e) => panic!(
                    "the merged-arm reference walk did not run (merge={merge} fused={fused}): {e}"
                ),
            }
        }
        bridge.close_cost();
        let cbs = bridge.cost().command_buffers;
        clear_phase();
        (logits, cbs)
    };

    for (label, fused, tokens) in [
        ("N=1 unfused (default)", false, vec![100i32]),
        ("N=1 fused", true, vec![100]),
        ("N=2 unfused (default)", false, vec![100, 107]),
        ("N=2 fused", true, vec![100, 107]),
    ] {
        let (off, cb_off) = run_single(false, fused, 0, &tokens);
        let (on, cb_on) = run_single(true, fused, 1, &tokens);
        check_engagement(label, fused, cb_off, cb_on);
        let differed = report(label, &off, &on, cb_off, cb_on);
        assert_eq!(
            differed, 0,
            "merge gate [{label}]: the merge changed {differed} logits floats \
             (merge off {cb_off} command buffers, merge on {cb_on})"
        );
    }

    // Batched walk: the carrier, and therefore the cross-slot half of the merge,
    // only exists here. `decode_step` passes `carry::Buffers::None`
    // unconditionally, so the single-token loop above cannot exercise it. Four
    // tokens in one forward pass, capture = false, merge off versus merge on,
    // with four DISTINCT slots per arm so no lane lands on the other arm's ring.
    let run_batch = |merge: bool, fused: bool| -> (Vec<Vec<u32>>, u64) {
        set_phase(merge, fused);
        let toks = [100i32, 107, 114, 121];
        // Four lanes need four slots and the device keeps exactly
        // `MAX_DECODE_SLOTS = 4` window mirrors, so there is no room to give the
        // merged arm a disjoint slot range. Both arms therefore walk slots 0..3
        // with FRESH states: each arm's window is seeded by its own first token,
        // and the unmerged arm has fully drained before the merged one starts, so
        // the two passes cannot read each other's rings. Handing the merged arm
        // slots 4..7 is not an option -- `ensure_window` rejects the slot.
        let slots = [0usize, 1, 2, 3];
        // Four separate bindings: `eng[i].as_mut()` borrows the whole array, so
        // the four `&mut` views cannot coexist unless the readers are distinct
        // locals. Same for states, pres.
        let mut e0 = new_engram().unwrap_or_else(|| panic!("engram 0 did not open"));
        let mut e1 = new_engram().unwrap_or_else(|| panic!("engram 1 did not open"));
        let mut e2 = new_engram().unwrap_or_else(|| panic!("engram 2 did not open"));
        let mut e3 = new_engram().unwrap_or_else(|| panic!("engram 3 did not open"));
        let mut en: [&mut dyn ds4_engine::engram::EngramRows; 4] =
            [e0.as_mut(), e1.as_mut(), e2.as_mut(), e3.as_mut()];
        let mut s0 = V41State::new(&shape);
        let mut s1 = V41State::new(&shape);
        let mut s2 = V41State::new(&shape);
        let mut s3 = V41State::new(&shape);
        let mut st: [&mut V41State; 4] = [&mut s0, &mut s1, &mut s2, &mut s3];
        let mut p0 = Vec::new();
        let mut p1 = Vec::new();
        let mut p2 = Vec::new();
        let mut p3 = Vec::new();
        let mut pr: [&mut Vec<f32>; 4] = [&mut p0, &mut p1, &mut p2, &mut p3];
        let mut out: Vec<Vec<u32>> = Vec::new();
        bridge.reset_cost();
        match v41_step::decode_step_batch(
            &bridge, &source, &shape, &mut st, &slots, &toks, 0,
            &mut en, &mut pr, &mut (), false,
        ) {
            Ok((l, _r)) => {
                for v in l {
                    out.push(bits(&v));
                }
            }
            Err(e) => panic!(
                "the merged-arm batched walk did not run (merge={merge} fused={fused}): {e}"
            ),
        }
        bridge.close_cost();
        let cbs = bridge.cost().command_buffers;
        clear_phase();
        (out, cbs)
    };

    for (label, fused) in [("N=4 unfused (default)", false), ("N=4 fused", true)] {
        let (off, cb_off) = run_batch(false, fused);
        let (on, cb_on) = run_batch(true, fused);
        assert_eq!(off.len(), 4, "{label}: expected four lanes unmerged");
        assert_eq!(on.len(), 4, "{label}: expected four lanes merged");
        check_engagement(label, fused, cb_off, cb_on);
        let differed = report(label, &off, &on, cb_off, cb_on);
        eprintln!(
            "merge gate [{label}]: {cb_off} -> {cb_on} command buffers over 4 lanes, which is \
             {:.1} per lane before and {:.1} after",
            cb_off as f64 / 4.0,
            cb_on as f64 / 4.0
        );
        assert_eq!(
            differed, 0,
            "merge gate [{label}]: the merge changed {differed} logits floats across 4 lanes \
             (merge off {cb_off} command buffers, merge on {cb_on})"
        );
    }
}
