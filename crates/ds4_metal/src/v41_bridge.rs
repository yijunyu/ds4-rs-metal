//! Dispatch the REFERENCE's own V4.1 kernels from our host.
//!
//! This is where the V4.1 port stops modelling the reference on the CPU and
//! starts driving it. `v41_first_stage`'s
//! `the_cpu_model_cannot_reach_an_unrounded_reduction` pins why: `ds41_hc_mix`
//! opens with a plain RMS norm over the whole 4x5120 residual, with no
//! per-channel weight and — unlike `ds41_norm` — no BF16 round, so every one of
//! the 20480 outputs carries one reciprocal derived from one 20480-term sum of
//! squares. The reference reduces that sum as a tree (per-thread `float4` dots,
//! `simd_sum` within each simdgroup, then across simdgroups through
//! threadgroup memory). Neither an f64 nor an f32 sequential CPU sum reproduces
//! it, and the two CPU orders differ from each other in all 20480 values.
//!
//! So from here a stage is compared GPU-to-GPU: the same kernel the reference
//! dispatches, out of `V41_BRIDGE_SOURCE`, with HIS argument struct, HIS buffer
//! order, HIS threadgroup width and HIS threadgroup memory. Any difference is
//! then a host bug of ours and nothing else, which is the bar the Qwen3.8 port
//! used ("run the host on the reference's OWN kernels first").
//!
//! Every number below was read out of `ds4_metal.m` at the pinned commit, not
//! chosen: the struct from `ds4_gpu_rms_norm_args`, its contents from
//! `ds4_gpu_make_rms_norm_args`, the bindings and the 32-float threadgroup
//! allocation from `ds4_gpu_rms_norm_plain_rows_tensor`, and the width from
//! `ds4_gpu_rms_norm_threads`.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use anyhow::{anyhow, bail, Context, Result};
use metal::{CommandQueue, ComputePipelineState, Device, Library, MTLResourceOptions, MTLSize};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

/// `ds4_gpu_rms_norm_args` from `ds4_metal.m`, field for field.
///
/// The three trailing `[3]` groups look redundant for a 1-row norm and are not
/// optional: `kernel_rms_norm_fuse_impl` indexes `nbf1[0]`, `nef*[1..2]` and
/// `nbf*[1..2]` unconditionally, even in the `F == 1` plain form that reads
/// neither fused operand, so a short struct would have it read past the bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NormArgs {
    pub ne00: i32,
    pub ne00_t: i32,
    pub nb1: u64,
    pub nb2: u64,
    pub nb3: u64,
    pub eps: f32,
    pub nef1: [i32; 3],
    pub nef2: [i32; 3],
    pub nef3: [i32; 3],
    pub nbf1: [u64; 3],
    pub nbf2: [u64; 3],
    pub nbf3: [u64; 3],
}

impl NormArgs {
    /// `ds4_gpu_make_rms_norm_args(n, rows, eps)`.
    pub fn rows(n: u32, rows: u32, eps: f32) -> Result<Self> {
        if n == 0 || rows == 0 {
            bail!("rms norm args: n={n}, rows={rows}");
        }
        if n % 4 != 0 {
            // His host refuses this outright; the kernel is float4-typed.
            bail!("rms norm args: n={n} is not a multiple of 4");
        }
        let row_bytes = n as u64 * 4;
        Ok(Self {
            ne00: n as i32,
            ne00_t: (n / 4) as i32,
            nb1: row_bytes,
            nb2: row_bytes * rows as u64,
            nb3: row_bytes * rows as u64,
            eps,
            nef1: [rows as i32, 1, 1],
            nef2: [1, 1, 1],
            nef3: [1, 1, 1],
            nbf1: [row_bytes; 3],
            nbf2: [row_bytes * rows as u64, row_bytes, row_bytes],
            nbf3: [row_bytes * rows as u64, row_bytes, row_bytes],
        })
    }
}

/// `ds4_gpu_rms_norm_threads`: 32, doubled while below `n/4` and below 1024,
/// then clamped down to `n/4`.
///
/// This is the width the dispatch must use, not a width that merely fits. The
/// kernel's reduction tree is a function of it — a thread sums `x[i]` for
/// `i = tid, tid + width, ...` — so dispatching 512 threads where he sends 1024
/// gives a different, equally valid sum and different last bits.
pub fn rms_norm_threads(n: u32) -> u64 {
    let ne00_t = (n / 4) as u64;
    let mut nth: u64 = 32;
    while nth < ne00_t && nth < 1024 {
        nth *= 2;
    }
    if nth > ne00_t {
        nth = ne00_t;
    }
    nth.max(1)
}

/// `ds4_gpu_env_bool`: unset is -1, an empty or truthy value 1, a falsy value 0.
fn env_bool(name: &str) -> i32 {
    match std::env::var(name) {
        Err(_) => -1,
        Ok(v) => {
            let t = v.trim();
            if t.is_empty() {
                return 1;
            }
            match t.to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => 1,
                "0" | "false" | "no" | "off" => 0,
                _ => -1,
            }
        }
    }
}

/// The preprocessor macros his host sets when it compiles the library, with his
/// defaults.
///
/// **This is not a detail.** `kernel_dsv4_hc_split_sinkhorn`'s sigmoids are
/// `#ifdef DS4_METAL_HC_STABLE`: with the macro they are `0.5 * tanh(0.5 z) +
/// 0.5` and `1 + tanh(0.5 z)`, without it `1 / (1 + exp(-z))` and `2 / (1 +
/// exp(-z))`. Both are sigmoids and they differ in the last digits — except in
/// the tail, where tanh saturates to exactly 1 and gives a gate of exactly 0
/// while the exp form gives 1.8e-9. Compiling the bridge with no macros built a
/// library his engine never runs, and the HC split disagreed in all eight gate
/// values while the 16 Sinkhorn values matched, which is what exposed it.
///
/// `hc_stable` and `norm_unify` are ON unless the environment turns them off
/// (his `!= 0` on an unset `-1`); the other three are OFF unless turned on
/// (his `> 0`). The env vars are honoured so a run that sets one is not
/// silently given a different library than it asked for.
pub fn bridge_macros() -> Vec<(&'static str, &'static str)> {
    let mut m = Vec::new();
    if env_bool("DS4_METAL_HC_STABLE") != 0 {
        m.push(("DS4_METAL_HC_STABLE", "1"));
    }
    if env_bool("DS4_METAL_NORM_RSQRT_DISABLE") != 0 {
        m.push(("DS4_METAL_NORM_RSQRT_DISABLE", "1"));
    }
    if env_bool("DS4_METAL_KV_RAW_F32") > 0 {
        m.push(("DS4_METAL_KV_RAW_F32", "1"));
    }
    if env_bool("DS4_METAL_ROPE_EXP2_LOG2") > 0 {
        m.push(("DS4_METAL_ROPE_EXP2_LOG2", "1"));
    }
    // DS4_METAL_HAS_TENSOR is NOT here: his engine sets it only where the
    // Metal 4 tensor API is available, which this hardware is not. See
    // v41_pipelines::hardware_gated_kernel_is_absent_for_the_stated_reason.
    m
}

/// `V41_BRIDGE_SOURCE` with those macros defined, which is the library his
/// engine actually runs. Prepending `#define`s is what `-D` does, and keeps the
/// definitions visible in the source a failure dumps.
pub fn bridge_source_as_he_compiles_it() -> String {
    let mut s = String::new();
    for (k, v) in bridge_macros() {
        s.push_str(&format!("#define {k} {v}\n"));
    }
    s.push_str(crate::v41_source::v41_bridge_source());
    s
}

/// The reference's kernels, compiled once, with pipelines cached by host name.
pub struct V41Bridge {
    device: Device,
    queue: CommandQueue,
    /// CRSI round 9 (`DS4_V41_PIN_WINDOWS=1`): an MTLResidencySet, attached to
    /// `queue`, holding every no-copy weight window `weight_buffer` builds, so
    /// file-backed weights are wired resident instead of faulting on GPU access.
    /// Stored as the raw object pointer; 0 means none yet.
    residency: Mutex<usize>,
    lib: Library,
    /// Our own emitted V4.1 kernels, when they compile. `None` when the
    /// emitted library is empty, which keeps the bridge usable for the
    /// reference-only gates.
    ours: Option<Library>,
    pipelines: Mutex<HashMap<String, ComputePipelineState>>,
    /// Host names whose dispatch actually came from `ours`, and those that fell
    /// back to his. The no-fallback gate reads this.
    taken: Mutex<(Vec<String>, Vec<String>)>,
    /// Per-token cost of the current structure: command buffers committed and
    /// bytes uploaded.
    ///
    /// These are not a speed measurement; they are the thing a GPU-resident
    /// rewrite has to remove. Counting them makes "the harness reads
    /// everything back" a number rather than an impression.
    cost: Mutex<BridgeCost>,
    /// The site a dispatch is charged to, published as an atomic by
    /// `command_buffer_at`, and the per-site dispatch counters.
    ///
    /// Separate from `cost` because they are written on the ENCODE path, once
    /// per dispatch, where taking the census lock is not affordable.
    live_site: std::sync::atomic::AtomicUsize,
    live_dispatch: [std::sync::atomic::AtomicU64; BridgeCost::SITES],
    /// Read bytes per site, accumulated atomically for the same reason
    /// `live_dispatch` is: the charge site holds the expert-pool lock.
    live_read_bytes: [std::sync::atomic::AtomicU64; BridgeCost::SITES],
    /// Read bytes, copy bytes, routed ids and misses PER LAYER. Expert shapes
    /// are uniform within a layer, so `read/copy == ids/misses` holds there
    /// byte-exactly; over a whole step it holds only as well as the layers'
    /// shapes agree, which is why the gate is per layer and not global.
    live_lread: [std::sync::atomic::AtomicU64; crate::v41_step::N_LAYER as usize],
    live_lcopy: [std::sync::atomic::AtomicU64; crate::v41_step::N_LAYER as usize],
    live_lids: [std::sync::atomic::AtomicU64; crate::v41_step::N_LAYER as usize],
    live_lmiss: [std::sync::atomic::AtomicU64; crate::v41_step::N_LAYER as usize],
    /// Command buffers committed and not yet waited on, drained together at the
    /// token boundary.
    ///
    /// The host currently encodes, commits and BLOCKS at every site, 146 times
    /// a token, so the ~19 ms it spends encoding never overlaps the device's
    /// ~62 ms of work. Metal's queue is serial, so deferring the wait preserves
    /// GPU execution order for free; what forces a wait is a host READBACK.
    ///
    /// ⛔`DS4_V41_NO_WAIT=1` DEFERS EVERY WAIT, AND THAT CANNOT RUN -- which is
    /// the point of keeping it. It is a READBACK DETECTOR, not a ceiling arm:
    /// the host's own control flow depends on GPU results, so position 0 ends
    /// in `the logits span only 0` and position 1 in `routed ids: expert
    /// 1048575999 is outside 0..384`. Each failure NAMES the next readback that
    /// needs an explicit drain, so the audit of 59 `.contents()` sites can be
    /// driven by the guards instead of by hand.
    ///
    /// It also means the lever cannot be priced by skipping waits: with garbage
    /// expert ids the slab would copy one expert eight times and the arm would
    /// look fast for a reason unrelated to overlap. The bound is analytic
    /// instead -- you cannot hide more than the 19 ms of encode that measurably
    /// runs with the GPU idle.
    ///
    /// Drained in `close_cost`, so in-flight work never crosses a token
    /// boundary and the process never exits with buffers outstanding.
    /// Buffers committed but not yet waited on. The SITE travels with each so a
    /// deferred wait can still be attributed to whoever opened the buffer --
    /// without it, selective deferral would move drain out of the per-site
    /// columns and into a total, which is the defect row 143 fixed.
    ///
    /// `usize::MAX` marks the `no_wait` ceiling arm, whose buffers are waited at
    /// `close_cost` and charged nothing (row 141: that arm aborts, so its
    /// numbers are a cost of dying, not of running).
    deferred_cbs: Mutex<Vec<(usize, metal::CommandBuffer)>>,
    no_wait: std::sync::atomic::AtomicBool,
    /// `set_no_wait` has been called, so the environment must stop overwriting
    /// it at each token boundary. See `set_no_wait`.
    no_wait_forced: std::sync::atomic::AtomicBool,
    /// SELECTIVE WAIT-DEFERRAL. On, a site commits and moves on; the host only
    /// blocks where it actually reads a result back.
    ///
    /// This is the middle ground between the engine's present behaviour (wait at
    /// every site, 306 waits a step) and `no_wait` (defer every wait, which
    /// aborts). Row 151 sized it: 306 command buffers, of which 80 carry a host
    /// readback, so 226 waits -- about 65 ms of blocking -- are not required by
    /// anything the host goes on to read.
    ///
    /// It is CORRECTNESS-PRESERVING BY CONSTRUCTION in a way `no_wait` is not:
    /// `no_wait` never waits before a read, so the read copies an unwritten
    /// buffer. Here `wait_deferred` is called at each reader first, so the
    /// copy sees what it would have seen. Metal guarantees that command
    /// buffers on one queue execute in commit order, so deferring a wait does
    /// not reorder any GPU work.
    ///
    /// What it is NOT: free. The upload pool's cursors are cleared only after a
    /// wait, so deferring means the pool cannot hand a buffer back until then --
    /// allocations grow, and the memory has to go somewhere.
    defer_waits: std::sync::atomic::AtomicBool,
    /// WHICH sites may defer, as a bitmask over `BridgeCost::LABELS`. Zero means
    /// "every site" when `defer_waits` is on; a mask limits it, so a suspect
    /// site can be excluded without turning the arm off.
    ///
    /// This exists because the global arm was wrong twice in a row -- first a
    /// reader was unhooked, then twenty-five drains were inserted and it was
    /// still wrong -- and an arm that can only be all-on or all-off gives no way
    /// to find which site breaks it.
    defer_mask: std::sync::atomic::AtomicU64,
    /// `DS4_V41_DRAIN_SPLIT=1`: also charge `drain_ns` into `drain_pre_ns`
    /// (commit -> GPU start) and `drain_post_ns` (GPU end -> host wake). Off
    /// by default; costs two mach clock reads per command buffer when on.
    drain_split: std::sync::atomic::AtomicBool,
    /// MEASUREMENT ONLY (`DS4_V41_BF16_SKIP=1`): make `encode_bf16` a no-op.
    ///
    /// It changes the bits, so it is not a shippable configuration and never
    /// becomes a default. It exists to price the CEILING of the bf16-fusion
    /// programme before writing fifteen fusions: `kernel_dsv41_bf16_linear`
    /// holds 793 of the 3002 dispatches a token, 26%, and every one is its own
    /// encoder on the cheapest kernel in the graph. Folding the round into
    /// each producer's epilogue can save at most what deleting it saves, and
    /// deleting it costs one line to measure. The arm's own proof that it
    /// fired is the dispatch total, which must fall by that population.
    bf16_skip: std::sync::atomic::AtomicBool,
    /// `set_bf16_skip` was called, so `reset_cost` must stop re-reading the
    /// environment. Same reason as `no_wait_forced`: an arm set for one step
    /// would otherwise be replaced at the next token boundary and the "ceiling"
    /// would silently run as a control.
    bf16_skip_forced: std::sync::atomic::AtomicBool,
    /// Rows per simdgroup in OUR slots6 pair kernel — the `ds4_slots6_pair_nr0`
    /// function constant (index 601). 4 is the served control; 8 doubles the rows
    /// per threadgroup (NSG stays 2), which halves the number of threadgroups and
    /// therefore the codebook loads and barriers per row. A runtime knob so both
    /// geometries come from ONE binary and can be interleaved in one process; the
    /// reference's slots6 pair bakes 4 in its source, so this is honoured only
    /// when the pair is forced to `Ours` and that arm asserts the swap took.
    slots6_pair_nr0: std::sync::atomic::AtomicU32,
    /// Threadgroup HEIGHT for OUR slots6 pair — the `ds4_slots6_pair_nsg`
    /// function constant (index 600, the same index the upstream kernels use for
    /// NSG). The lever is the product with `slots6_pair_nr0`: rows per threadgroup
    /// is NSG*NR0. Default 2 is the served geometry; 4 is the untested shape that
    /// doubles the threads while keeping 4 rows a simdgroup. Our kernel's codebook
    /// loads are bounded so a wider threadgroup cannot overrun the tables.
    slots6_pair_nsg: std::sync::atomic::AtomicU32,
    /// OUR slots6 pair, load-only diagnostic (Metal function constant 602). On,
    /// the kernel reads the same global bytes but skips the dequant arithmetic
    /// and writes garbage, so a test can price the load path against the full
    /// kernel. Never served; default false.
    slots6_pair_loadonly: std::sync::atomic::AtomicBool,
    /// OUR slots6 pair, no-dot diagnostic (Metal function constant 603): keeps the
    /// codebook gathers and sign selects, replaces the four float4 dots with adds.
    /// GARBAGE output; timed only. Default false.
    slots6_pair_nodot: std::sync::atomic::AtomicBool,
    /// OUR slots6 sum6, load-only diagnostic (Metal function constant 604).
    slots6_sum6_loadonly: std::sync::atomic::AtomicBool,
    /// OUR slots6 sum6, no-fold diagnostic (Metal function constant 605).
    slots6_sum6_nofold: std::sync::atomic::AtomicBool,
    /// Expert-id pool misses then hits, indexed by `usize::from(hit)`.
    live_expert: [std::sync::atomic::AtomicU64; 2],
    /// `DS4_V41_DOUBLE_KERNEL=<substring>`: issue every dispatch of the
    /// matching kernel TWICE.
    ///
    /// A per-kernel GPU PRICE, which the census cannot give -- Metal reports
    /// GPU time per command buffer, so 61.7 ms across 3040 dispatches of
    /// sixteen kernels is an association, not an attribution. Doubling one
    /// kernel's dispatches makes the wall delta that kernel's own serial GPU
    /// cost, because a compute encoder's dispatches are serial by default.
    ///
    /// Unlike `BF16_SKIP` this arm is **bit-identical**: these kernels write
    /// their output rather than accumulate into it, so running one twice
    /// recomputes the same bytes. Every correctness gate therefore still
    /// applies to the treated arm, which is what makes it usable on a kernel
    /// whose output the degenerate-logits guard validates -- a skip arm is
    /// not, because garbage logits abort the run that was supposed to time it.
    ///
    /// Resolved to a SLOT when the name is first seen, so the dispatch path
    /// compares one atomic instead of taking the name mutex.
    double_pattern: Mutex<Option<String>>,
    /// `set_double_pattern` was called, so `reset_cost` must stop re-reading the
    /// environment.
    ///
    /// The THIRD field to need this latch, after `no_wait_forced` and
    /// `bf16_skip_forced`, and the only one where the omission was found by a
    /// probe that silently priced nothing: the doubled arm reported 0 extra
    /// dispatches for all three kernels tried, because `reset_cost` runs at every
    /// token boundary and `set_double_pattern(None)` -- from an unset
    /// `DS4_V41_DOUBLE_KERNEL` -- overwrote the pattern before the step encoded
    /// a single dispatch. An arm that never binds reports a delta of ~0, which is
    /// indistinguishable from a genuine null result; `double_bound()` exists for
    /// exactly this and the probe did not ask it.
    double_forced: std::sync::atomic::AtomicBool,
    double_slot: std::sync::atomic::AtomicUsize,
    /// THREADGROUPS and THREADS per kernel slot, summed over the token.
    ///
    /// A dispatch count cannot answer an occupancy question, and occupancy is
    /// what is left now that the largest population by count has been priced
    /// at under 2 ms. `encode_matmul_qk_grouped` issues one dispatch per group
    /// inside a single encoder, each `ceil(rank / 4)` threadgroups of 64
    /// threads; whether that is a few hundred threads an occupancy or a full
    /// machine is the difference between a lever and a dead end, and it is
    /// free to measure here because `counted_dispatch` is already handed both
    /// sizes.
    live_kernel_tg: [std::sync::atomic::AtomicU64; Self::KERNEL_SLOTS],
    live_kernel_threads: [std::sync::atomic::AtomicU64; Self::KERNEL_SLOTS],
    /// Dispatches attributed to the kernel whose pipeline was last fetched,
    /// indexed by `kernel_slot`.
    ///
    /// WHY THIS AND NOT `pipe_hits`: a census read 1734 pipeline lookups and
    /// 3002 dispatches in the same token, because one encoder sets a pipeline
    /// once and dispatches many times. The per-kernel figure that ranked the
    /// fusion candidates was a lookup count divided by a dispatch total -- two
    /// populations -- and a fusion is only worth the DISPATCHES it removes.
    live_kernel: std::sync::atomic::AtomicUsize,
    live_kernel_dispatch: [std::sync::atomic::AtomicU64; Self::KERNEL_SLOTS],
    /// Dispatches by (SITE, KERNEL). The per-kernel histogram above is global,
    /// and the per-site dispatch count says only how many. Row 146 left the
    /// gap between them open: `routed_moe` is charged 11 dispatches a layer
    /// while `encode_routed_moe_n` issues 2, and the other 9 could only be
    /// guessed at from reading the tail encoders (which gave ~5, not 9).
    /// This is the matrix that names them instead.
    ///
    /// 33 sites x 64 kernel slots x 8 bytes is under 17 KB, so it is charged
    /// unconditionally on the same path as `note_dispatch` rather than behind a
    /// flag that would make the answer depend on a setting.
    live_site_kernel: [[std::sync::atomic::AtomicU64; Self::KERNEL_SLOTS]; BridgeCost::SITES],
    /// Whether the currently published slot has had a dispatch charged to it.
    live_kernel_used: std::sync::atomic::AtomicBool,
    /// Times a pipeline was fetched while the PREVIOUS fetch had not yet
    /// dispatched, which makes the stretch between them ambiguous.
    ///
    /// ⛔THE SUM CHECK CANNOT SEE THIS. `3002 of 3002 attributed` is a
    /// conservation check: it proves no dispatch was dropped and says nothing
    /// about whether any landed in the right bucket. `router_select` fetches
    /// eight pipelines up front and then dispatches, so the last one fetched
    /// collected all eight kernels' dispatches -- argsort read 488 where the
    /// router issues ONE a layer, and the total was right the whole time.
    live_kernel_conflicts: std::sync::atomic::AtomicU64,
    /// Pipeline object pointer -> kernel slot, filled lazily by `set_pipeline`.
    pso_slot: Mutex<HashMap<usize, usize>>,
    /// Slot -> kernel name, assigned on first lookup.
    kernel_slots: Mutex<Vec<String>>,
    /// How many times each kernel was asked for, which for a census is how
    /// many times it ran: every dispatch resolves its pipeline through
    /// `pipeline()`, and the cache means the lookup is the only shared step.
    ///
    /// Per-site dispatch counts say WHERE the 2969 are; this says WHICH, and a
    /// fusion candidate is picked by name, not by site.
    pipe_hits: Mutex<HashMap<String, u64>>,
    /// Recycled output buffers, keyed by (length, resource options), and the
    /// ones handed out for the token in flight.
    ///
    /// Reclaimed at the TOKEN boundary rather than at a wait: a stage's output
    /// is read by the host AFTER its command buffer completes, and some chained
    /// stages hold their buffers across the wait to read at the end, so
    /// recycling at the wait would hand a live buffer to the next stage. Within
    /// one token nothing is reused at all; across tokens a buffer arrives
    /// holding the previous token's bytes, which is the behaviour change the
    /// flag and the poison mode exist to test.
    /// Free lists by (requested length, resource options), each with the token
    /// it was last used on so the pool can be bounded.
    ///
    /// MEASURED: without eviction this reached 1304 keys, 27304 buffers and
    /// 4.590 GiB over 400 positions, still climbing at 19 MiB a position --
    /// decode's shapes grow with the context, so every new context length mints
    /// keys whose buffers are never freed. The per-token ask is 0.20 GiB; the
    /// RETAINED figure is a different quantity and it was the one that mattered.
    out_pool: Mutex<HashMap<(u64, u64), (u64, Vec<metal::Buffer>)>>,
    /// The token index the pool is on, for that eviction.
    out_pool_token: std::sync::atomic::AtomicU64,
    /// Each live buffer WITH the key it was asked for.
    ///
    /// Keying the return on `buffer.length()` recycled 0 of 1648 a token:
    /// Metal rounds an allocation up (page granularity), so the length a buffer
    /// reports is not the length it was requested at, and the lookup key never
    /// matched. The requested key travels with the buffer now.
    out_live: Mutex<Vec<((u64, u64), metal::Buffer)>>,
    /// Per-owner index-cache mirror on the device. The host still owns the
    /// authoritative rows; this only avoids re-uploading the whole cache on
    /// every `indexer_score_one` call.
    ///
    /// Indexed `[slot][owner]`. Slot 0 is the single-session case and is the
    /// only one any caller used before slot concurrency existed; keeping the
    /// slot in the key is what stops two sessions writing the same mirror.
    key_cache_dev: Mutex<Vec<Vec<Option<(metal::Buffer, usize)>>>>,
    /// Per-layer raw-KV ring mirror on the device (128 rows of head_dim).
    ///
    /// Indexed `[slot][layer]`. One ring per (slot, layer) is what makes two
    /// sessions independent: before this, two sessions wrote `pos % 128` into
    /// the SAME ring and silently read each other's rows, which the bridge's
    /// own doc comment called out as "WRONG" for any out-of-order adopt.
    window_dev: Mutex<Vec<Vec<Option<metal::Buffer>>>>,
    /// Read ONCE a token in `reset_cost`, not per allocation: `env::var`
    /// allocates, and 1648 of them a token is ~1.6 ms of the very quantity
    /// being measured. Per-token is also exactly the granularity the
    /// within-process A/B toggles at.
    out_pool_on: std::sync::atomic::AtomicBool,
    out_pool_poison: std::sync::atomic::AtomicBool,
    /// Poison only the allocations of ONE site, so the kernel that relies on a
    /// zero background can be bisected instead of read for.
    out_poison_site: Mutex<Option<String>>,
    /// The mapped model file, when a caller has registered it: (base, len).
    ///
    /// A weight slice inside this range is bound NO-COPY instead of uploaded,
    /// which is what makes the weights resident rather than re-sent every
    /// token.
    /// Mappings whose slices may be bound no-copy, as (base address, length).
    ///
    /// A list rather than one, because a split export is several files: V4.1-1017
    /// UD-IQ1_S is five shards, and with one slot only one of them could ever be
    /// registered, so the other four's weights were allocated and copied afresh
    /// on every single call -- 6.34 GiB a token, measured.
    models: Mutex<Vec<(usize, usize)>>,
    /// A label to attribute the next dispatches to, so a caller can separate a
    /// stage that reuses a generic matvec from the generic matvec itself.
    site_override: Mutex<Option<&'static str>>,
    /// The site whose command buffer is still open, and when it opened.
    ///
    /// Every stage in this host commits and BLOCKS before the next begins, so
    /// the interval between two `command_buffer_at` calls is the previous
    /// stage's whole cost -- encode, commit, wait, readback. Measuring it this
    /// way needs no change at thirty call sites, and it cannot drift from them.
    open_site: Mutex<Option<(usize, std::time::Instant)>>,
    /// When the command buffer currently being encoded was opened, so the wait
    /// can split its own cost into encode, drain and GPU. Separate from
    /// `open_site`, which spans a whole stage including the host work after it.
    cb_opened: Mutex<Option<std::time::Instant>>,
    /// BF16 weights already widened to F32, keyed on (address, length).
    widened: Mutex<HashMap<(usize, usize), Arc<Vec<u8>>>>,
    /// DS4_V41_WIDENED_BUF (default on): the Metal buffer for each `widened`
    /// vector, keyed on the VECTOR's (address, length). Without it every bind of a
    /// widened weight fell through `weight_buffer` to a full upload, because the
    /// vector is heap memory outside every registered mapping: ~1.5 GB/call.
    widened_bufs: Mutex<HashMap<(usize, usize), metal::Buffer>>,
    /// Per-layer expert-keyed slot pools, built on first use. Empty unless
    /// DS4_V41_EXPERT_CACHE names a slot count, so the default path is untouched.
    expert_pool: Mutex<HashMap<u32, LayerPool>>,
    /// Host-side nanoseconds already charged to a HOST site since the currently
    /// open command-buffer site was opened.
    ///
    /// Host work (the BF16 widen, the expert slab, the prefetch) runs BETWEEN
    /// two command buffers, so it sits inside the interval `command_buffer_at`
    /// attributes to the previously opened site. Charging it to its own label as
    /// well counted it twice, and the sum of the table then EXCEEDED the token's
    /// wall clock -- 3.29 s attributed to a 1.80 s token, the excess equal to
    /// the host sites exactly. Subtracting this from the enclosing interval
    /// keeps the table a partition of the token instead of an overcount.
    open_host_ns: Mutex<u64>,
    /// Reused GPU buffers for the routed-expert slabs: gate, up, down.
    ///
    /// Each remembers its length and is reallocated only if a larger one is
    /// asked for, so a decode allocates three buffers at the first layer and
    /// none after. Writing straight into `contents()` also removes a copy: the
    /// first version went mmap -> Vec -> `new_buffer_with_data`, and this goes
    /// mmap -> buffer.
    expert_slabs: Mutex<[Option<(u64, metal::Buffer)>; 3]>,
    /// Reusable upload buffers, keyed by exact byte length, with a per-length
    /// cursor handed out within one command buffer's lifetime.
    ///
    /// A token allocates ~1176 separate `MTLBuffer`s for its activation and
    /// norm-weight operands, at about 35 us each: **41 ms a token, almost all
    /// of it allocation rather than copying** -- the bytes come to roughly
    /// 23 MB, under a millisecond at this machine's memcpy rate.
    ///
    /// Reuse is safe for the same reason `expert_slab`'s is: every dispatch in
    /// this host commits and `wait_until_completed`s before returning, so once
    /// a command buffer has drained, every input buffer it read is free. The
    /// cursors are therefore reset in `wait_and_charge_gpu`, AFTER the wait,
    /// and within one command buffer the cursor only advances so no two
    /// operands can be handed the same buffer.
    ///
    /// Only UPLOADS are pooled. Output buffers come from `device.new_buffer`
    /// and stay fresh, so a stale output can never be read as a result.
    upload_pool: Mutex<HashMap<u64, Vec<metal::Buffer>>>,
    upload_cursor: Mutex<HashMap<u64, usize>>,
    /// Page-aligned no-copy windows already made, keyed by (page base, span),
    /// so a weight used every token costs one `MTLBuffer` for the run.
    windows: Mutex<HashMap<(usize, u64), metal::Buffer>>,
    /// An explicit choice for this handle, overriding the environment.
    ///
    /// The environment is process-wide and the tests share a process, so a
    /// gate that compared the two libraries by setting `DS4_V41_KERNELS`
    /// around each call would race every other test in the binary. This is
    /// per-handle and therefore deterministic.
    forced: Mutex<Option<KernelSource>>,
    /// Per-kernel overrides, which beat `forced`. The bisect campaign the
    /// `DS4_V41_KERNEL_*` comment describes needs one kernel swapped at a
    /// time, and an env var cannot do that inside one test process.
    forced_one: Mutex<std::collections::HashMap<String, KernelSource>>,
}

/// What one pass through the bridge costs in plumbing.
/// One layer's expert-keyed slot pool: S slots per role, and who owns each.
///
/// The slab this replaces is keyed by SELECTION ORDER -- six slots, every selected expert
/// copied in unconditionally every layer every token -- so it can never serve a repeat.
/// Keying on the expert id makes a repeat free: no bytes, no copy, only a different slot
/// index handed to the kernel. Measured over 400 real positions in two domains, that is
/// 61% of accesses at 32 slots a layer and 87% at 160, the latter being both the knee of
/// the curve and the largest pool that fits the 48 GiB residency step.
///
/// LRU rather than a popularity prior, because Belady beats LRU by only ~2pp at 160 slots
/// -- though by ~15pp at 32, so the size has to be chosen before the policy is judged.
struct LayerPool {
    /// gate, up, down: each `slots * stride` bytes.
    bufs: [metal::Buffer; 3],
    /// slot -> the expert id it holds, or -1.
    owner: Vec<i32>,
    /// slot -> the clock value when it was last used.
    used_at: Vec<u64>,
    clock: u64,
    hits: u64,
    misses: u64,
}

/// Drop every entry of an address-keyed cache that cannot still describe live memory,
/// given that `(base, len)` is a mapping that does.
///
/// Same invariant as the pread span registry: two live mappings are disjoint, so an entry
/// whose own `(address, length)` straddles a mapping just declared belongs to a mapping
/// that has already been unmapped -- and `mmap` reuses freed address space, so the stale
/// entry's key can be matched EXACTLY by unrelated bytes. A free function rather than a
/// method so the arithmetic is unit-testable without a Metal device.
fn drop_overlapping_keyed<K, V>(
    map: &mut HashMap<K, V>,
    base: usize,
    len: usize,
    key_span: impl Fn(&K) -> (usize, usize),
) -> usize
where
    K: Copy + Eq + std::hash::Hash,
{
    if base == 0 || len == 0 {
        return 0;
    }
    let before = map.len();
    map.retain(|k, _| {
        let (a, alen) = key_span(k);
        // Kept when it lies wholly INSIDE the mapping being declared (that is this
        // mapping's own content, which is what the cache is for) or wholly outside it.
        let inside = a >= base && a.saturating_add(alen) <= base.saturating_add(len);
        let disjoint =
            a.saturating_add(alen) <= base || base.saturating_add(len) <= a;
        inside || disjoint
    });
    before - map.len()
}

impl LayerPool {
    /// The slot holding `expert`, and whether it was already there.
    fn slot_for(&mut self, expert: i32) -> (usize, bool) {
        self.clock += 1;
        if let Some(i) = self.owner.iter().position(|&o| o == expert) {
            self.used_at[i] = self.clock;
            self.hits += 1;
            return (i, true);
        }
        // An empty slot first, else the least recently used one.
        let victim = self
            .owner
            .iter()
            .position(|&o| o < 0)
            .unwrap_or_else(|| {
                let mut best = 0;
                for i in 1..self.used_at.len() {
                    if self.used_at[i] < self.used_at[best] {
                        best = i;
                    }
                }
                best
            });
        self.owner[victim] = expert;
        self.used_at[victim] = self.clock;
        self.misses += 1;
        (victim, false)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgeCost {
    /// Command buffers committed and waited on. Each one is a round trip: the
    /// host blocks until the GPU drains it.
    pub command_buffers: u64,
    /// Host-side charges, which are NOT command buffers.
    ///
    /// `charge_host_site` used to increment `command_buffers`, so the headline figure
    /// for a token counted the expert-slab copy and the bf16 widen as though they were
    /// GPU submissions. At a settled position that was 40 of 308 -- the plumbing number
    /// this lane quotes was 15% high, and the per-command-buffer drain derived from it
    /// was 15% low. They are counted apart now; `by_site` still attributes both, so the
    /// sum of the census equals `command_buffers + host_charges`.
    pub host_charges: u64,
    /// Command buffers by the method that opened them, so the count can be
    /// attributed instead of just totalled.
    pub by_site: [(&'static str, u64); BridgeCost::SITES],
    /// Nanoseconds attributed to each site.
    ///
    /// The COUNT turned out not to be the cost: removing 280 of 1883 command
    /// buffers a token (-14.9%) moved the wall clock by 3%, so the ones removed
    /// were cheap and the average was not the marginal cost. This is the
    /// quantity the ranking actually needs.
    pub by_site_ns: [u64; BridgeCost::SITES],
    /// Dispatches a site issued, which is the population the command-buffer
    /// plan should have counted.
    ///
    /// 146 submissions a token carry about 1650 dispatches, and the A/B that
    /// retracted the drain saving showed the submission count is worth under
    /// 10 ms a token -- so a fusion has to remove DISPATCHES to be worth
    /// anything, and this is the column that ranks the candidates.
    pub by_site_dispatch: [u64; BridgeCost::SITES],
    /// Weight bytes a site asked the GPU to READ, summed over its dispatches.
    ///
    /// This is the column row 137 named as missing: `by_site_gpu_ns` alone
    /// cannot say whether a site is slow because its kernel streams badly or
    /// because it was asked to move a lot, and dividing one by the other needs
    /// the bytes. Charged in `weight_buffer`, which is the single funnel every
    /// matvec weight passes through, against whichever site is OPEN at that
    /// moment -- the same `open_site` the dispatch counter uses, so a site's
    /// bytes and its dispatches cannot land on different sites.
    ///
    /// Not a DRAM-traffic count: a weight read twice is charged twice, which is
    /// what a rate over this column means. It also cannot see no-copy windows
    /// being re-read by a second dispatch, only the binding.
    pub by_site_bytes: [u64; BridgeCost::SITES],
    /// Weight bytes a site's kernels READ, which differs from `by_site_bytes`
    /// exactly where a weight is reused.
    ///
    /// `by_site_bytes` is charged in `weight_buffer`, so it sees only bindings:
    /// the routed experts skip it on a cache hit (`pool.slot_for` returns an
    /// existing slot and the code `continue`s), so 110 misses charged 973 MB
    /// while the kernels read all 240 slots -- 2.10 GB. Row 139 caught that and
    /// named this column as the fix.
    ///
    /// This one is charged where the slot is HANDED to the kernel, once per
    /// expert per token regardless of whether it was copied, so its total is
    /// what the kernels actually stream. For a site whose weights are bound
    /// once and reused, the two are equal; they differ only on reuse, which is
    /// exactly the case worth separating.
    pub by_site_read_bytes: [u64; BridgeCost::SITES],
    /// HOST READBACKS: how many times the host copied a device result out of a
    /// buffer it had to wait for first, and how many bytes each copy moved.
    ///
    /// This is the quantity row 141 named and could not count. It argued from
    /// the code that the walk cannot overlap host encoding with GPU execution
    /// because `router_select` reads its selection back every layer -- but "40 a
    /// token, one per layer" was INFERRED from the loop structure, not counted,
    /// and an inferred count is exactly the kind this campaign has had to
    /// retract before (row 131's expert count was a tensor dimension, not a
    /// read).
    ///
    /// It matters that the BYTES are small and the COUNT is not: a router
    /// selection is 192 f32 probs + 6 i32 ids + 6 f32 weights = 816 B, so 40
    /// layers a token move 32 KB -- nothing. The cost of a readback is the
    /// WAIT that precedes it, not the copy, which is why the count is the
    /// number to watch and a bytes-per-token figure would make the lever look
    /// free when it is a per-layer serialisation point.
    ///
    /// Counted rather than timed on purpose: see `readback_ns` for why the
    /// clock is not the instrument here.
    pub readbacks: u64,
    pub readback_bytes: u64,
    /// Wall time spent inside the readback copies themselves, which is the
    /// CHEAP half and is recorded so the two can be told apart.
    ///
    /// It does NOT include the wait that makes the read valid -- that lands in
    /// `drain_ns`, and deliberately so: attributing a wait to the readback
    /// would require knowing which command buffer's wait was for this reader,
    /// and the walk already charges it once at the submission. What this
    /// column answers is narrower and honest: how much of a step is spent
    /// physically copying device results to the host, so that if it is tiny the
    /// lever is confirmed to be the barrier and not the memcpy.
    pub readback_ns: u64,
    /// Bytes asked of `out_buffer`, so the output pool's footprint is a number
    /// rather than a guess, and how many of those came from the pool.
    pub out_alloc_bytes: u64,
    pub out_recycled: u64,
    /// Expert-id pool outcomes for this token: a hit copied no bytes at all,
    /// which is the entire mechanism `DS4_V41_EXPERT_CACHE` exists for.
    ///
    /// `LayerPool` counted these from the day it was written and nothing read
    /// them, so the cache's A/B was decided on wall time and uploaded bytes
    /// with no observable proving the pool was even consulted. A lever needs a
    /// counter that fires, asserted before the clock is read.
    pub expert_hits: u64,
    pub expert_misses: u64,
    /// Per-layer routed bytes and id counts. Expert shapes are uniform within a
    /// layer and not across layers, so `layer_read/layer_copy ==
    /// layer_ids/layer_miss` holds byte-exactly per layer while the same
    /// identity on the step totals is only an average. A probe that wants to
    /// verify the read column against the copy column has to use this, not
    /// `by_site_read_bytes / by_site_bytes`.
    pub layer_read: [u64; crate::v41_step::N_LAYER as usize],
    pub layer_copy: [u64; crate::v41_step::N_LAYER as usize],
    pub layer_ids: [u64; crate::v41_step::N_LAYER as usize],
    pub layer_miss: [u64; crate::v41_step::N_LAYER as usize],
    /// What the output pool is HOLDING, as a snapshot when the cost is read:
    /// distinct (length, options) keys, buffers on the free lists, and their
    /// bytes.
    ///
    /// A pool with no eviction is only safe to default ON if this stops
    /// growing. The free list is keyed by requested length, and the shapes a
    /// decode asks for change with the context, so an unbounded key set is the
    /// failure mode a four-position gate cannot see.
    pub out_pool_keys: u64,
    pub out_pool_buffers: u64,
    pub out_pool_bytes: u64,
    /// Of that per-site wall, the part the GPU reported as its own busy window
    /// (`GPUEndTime - GPUStartTime`, summed over the site's command buffers).
    ///
    /// The pair is the instrument the command-buffer plan lacked: `by_site_ns`
    /// alone cannot say whether a stage is slow because its kernels are slow or
    /// because the host spends the time asking. Charged to whichever site was
    /// open when the buffer was waited on, which is the site that opened it.
    pub by_site_gpu_ns: [u64; BridgeCost::SITES],
    /// Drain time attributed to each site, split the same way as `gpu_ns`.
    ///
    /// Row 142 established that the router's readback copies 32.6 KB in 0.034 ms
    /// and named the follow-up: how much of `drain_ns` the 40 dependent waits
    /// actually own. That could not be answered, because drain was a single
    /// total charged to no site -- so the router's 40 waits were invisible in
    /// it. This is that column.
    ///
    /// It is charged to whichever site was OPEN when the buffer was waited on,
    /// which is the site that opened it, exactly as `by_site_gpu_ns` is. The
    /// sum over sites therefore equals `drain_ns` minus whatever was drained in
    /// `close_cost` (the deferred arm's buffers, which belong to no single wait
    /// site), and that residual is asserted rather than assumed in the probe.
    ///
    /// Read as a RATIO between sites, never as an absolute: the host moves this
    /// step's wall time by 4x across runs (234 / 256 / 1056 ms observed in one
    /// sitting), while the share each site owns is what survives that.
    pub by_site_drain_ns: [u64; BridgeCost::SITES],
    /// Weight bytes the SHARED EXPERT read, separately from the routed experts
    /// it shares a command buffer with.
    ///
    /// Row 147 established that the `routed_moe` site's GPU time is a blend:
    /// 2 of its 11 dispatches a layer are the IQ1_M/IQ2 routed kernels at the
    /// ~94 GB/s row 144 measured in isolation, and the other 9 are the shared
    /// expert (three Q5_K matvecs, three BF16 widens, a SwiGLU) plus `add2` and
    /// `hc_expand4`. The shared expert is Q5_K, the format that reaches the
    /// ~297 GB/s line, so the blend hides two very different rates in one
    /// column.
    ///
    /// What was missing to split them was a DENOMINATOR on the shared side:
    /// `by_site_bytes` and `by_site_read_bytes` both charge routed experts only
    /// for this site, so dividing the tail's time by either would invent a
    /// rate. This is charged from the three weight slices the encoder is
    /// actually handed, times the token count, so it is the bytes the kernels
    /// read rather than the bytes any binding happened to see.
    pub shared_expert_bytes: u64,
    /// Bytes uploaded into fresh buffers. Readbacks are deliberately NOT
    /// counted: they happen through raw pointer copies at a dozen shapes, and
    /// a field that was always zero would read as "no readbacks" rather than
    /// "not measured". The command-buffer count already carries the cost that
    /// matters, since each one is a host block.
    pub bytes_up: u64,
    /// Nanoseconds the GPU was actually BUSY, summed over every command buffer
    /// this pass committed, from Metal's own `GPUStartTime`/`GPUEndTime`.
    ///
    /// This is the quantity the interval instrument cannot give. `by_site_ns`
    /// measures the gap between two `command_buffer_at` calls, so it charges
    /// encode, commit, queue latency, drain and readback to one site and
    /// overstates the GPU by whatever the host did next. Wall minus this is the
    /// host's share, and it is the only number that can say whether the engine
    /// is doing work or waiting to be asked.
    ///
    /// Per command buffer, `GPUEndTime - GPUStartTime` excludes the submit and
    /// completion latency around it, so a SUM over many small buffers
    /// understates the device's own occupancy -- which is the point: the
    /// difference between that sum and the wall clock is exactly the plumbing.
    pub gpu_ns: u64,
    /// Nanoseconds spent ENCODING, from `command_buffer_at` to the `commit`
    /// that precedes the wait. Includes building the encoder, setting buffers
    /// and the commit call itself.
    ///
    /// Chaining phases into one command buffer does NOT remove this -- the same
    /// dispatches still have to be encoded -- so it is the part of the host's
    /// share that a device-resident activation type cannot win back.
    pub encode_ns: u64,
    /// Nanoseconds inside `counted_buffer_with_data`: allocating a Metal buffer
    /// and copying host bytes into it.
    ///
    /// Every upload in this host goes through that one function, so this cannot
    /// drift from `bytes_up`. It is part of what the four-way split calls
    /// "other host", which at 308 command buffers is the LARGEST component of
    /// the token and had never been broken down.
    pub upload_ns: u64,
    /// How many separate `MTLBuffer`s were allocated for uploads. Together with
    /// `upload_ns` and `bytes_up` this says whether the cost is per BYTE or per
    /// ALLOCATION, which decides whether a reuse pool would help.
    pub uploads: u64,
    /// Nanoseconds and count for OUTPUT buffers -- the ones the GPU writes,
    /// which `new_buffer_with_data` never touches.
    ///
    /// Measured because the input side turned out to be 1176 allocations and
    /// 43 ms a token, almost all of it allocation. The output side uses a
    /// different call and was never counted, so whether the same cost is
    /// hiding there is a question, not an assumption.
    pub out_alloc_ns: u64,
    pub out_allocs: u64,
    /// Bytes the routed-expert slab copied, so `moe_slab`'s own EFFECTIVE RATE
    /// can be read rather than inferred.
    ///
    /// The site's ms alone cannot distinguish a cheap memcpy from a slow fault:
    /// warm it runs at a memcpy rate and cold at a page-fault rate, and the
    /// blend of the two is what the wall shows. Dividing these bytes by this
    /// site's ns gives the rate to compare against the device's own pread
    /// figure, which is the test of whether the miss path is leaving
    /// bandwidth on the table.
    pub slab_bytes: u64,
    /// Nanoseconds blocked in `wait_until_completed` that the GPU was NOT busy:
    /// the submit latency ahead of the work and the completion delivery after
    /// it. This is the per-command-buffer round-trip price, and it is exactly
    /// what chaining removes.
    pub drain_ns: u64,
    /// Split of `drain_ns` into its two homes, which imply OPPOSITE fixes.
    /// `pre` = commit -> GPUStartTime: submit latency, queue wait and residency
    /// before the GPU runs. `post` = GPUEndTime -> host wake: completion
    /// delivery back to the CPU. Both share `GPUStartTime`'s mach timebase via
    /// `mach_now_secs`, so bracketing the wait splits `drain` exactly.
    ///
    /// Only populated when `DS4_V41_DRAIN_SPLIT=1`; otherwise both stay 0 and
    /// `drain_ns` is unaffected. See `macos.rs:5078` for why this must be
    /// measured before choosing between batching (attacks `pre`) and a shared
    /// event (attacks `post`).
    pub drain_pre_ns: u64,
    pub drain_post_ns: u64,
}

impl BridgeCost {
    /// The labelled sites. Fixed so the struct stays `Copy` and cheap.
    ///
    /// A LABEL IS NOT A FUNCTION, and reading it as one produced a wrong ranking.
    /// Several `command_buffer_at` sites deliberately share a label because they are
    /// alternative implementations of ONE stage and only one of them runs on a given
    /// path -- `attn_out_chain` (fused and unfused), `attn_project`, `routed_moe`
    /// (slots6 and ids), `rope_quant`, `rms_norm`, `hc_mix_norm`. Those are sound.
    ///
    /// What was NOT sound was four sites doing DIFFERENT work under a neighbour's
    /// label: the indexer's topk counted as `router`, and the indexer's scores, the
    /// KV gather and the fused Q8_0 low projection all counted as `attention`. A plan
    /// then ranked the work to be done off those totals and put the attention third
    /// at 48 buffers when it was 40, and called the topk a pure host round trip when
    /// it submits a buffer of its own. They have their own slots now.
    ///
    /// `hc` and `engram_pool` still cover more than one operation each. Both are
    /// small on the decode path, and that is the only reason they are left -- not a
    /// claim that the distinction does not matter.
    pub const SITES: usize = 33;
    pub const LABELS: [&'static str; Self::SITES] = [
        "matvec_f16",
        "matvec_f32",
        "matvec_q8_0",
        // The K-quant matvecs UD-IQ1_S uses almost everywhere. Without these
        // they fell into "other", which was 30.5% of the command buffers a
        // token -- a third of the cost unattributed, in the one bucket a
        // ranking cannot use.
        "matvec_q5_K",
        "matvec_q6_K",
        // The grouped attention-output fallback, which is EIGHT dispatches a
        // layer where the fused Q8_0 path is one. Labelled apart from the other
        // K-quant matvecs because that multiplier is the point.
        "attn_out_low",
        // Host-side, not a command buffer: the BF16 weight widening.
        "bf16_widen",
        // Host-side: faulting the routed experts in before the MoE dispatch.
        "moe_prefetch",
        // Host-side: copying the routed experts into an allocated slab.
        "moe_slab",
        "bf16_round",
        "quantize",
        "rope",
        "rms_norm",
        "hc",
        // The fused HC weighted sum + weighted RMS norm.
        "hc_sum_norm",
        // `ds41_hc_mix` plus that sum and norm: four command buffers in one,
        // twice a layer. Needs its own slot because without one it landed in
        // "other", and "other" went from 0 to 80 cbs the moment it was wired.
        "hc_mix_norm",
        // The shared expert's gate, up, SwiGLU and down in one buffer.
        "shexp",
        // A projection and the weighted norm that follows it, in one buffer.
        "proj_norm",
        // A rope and the quantize after it, or a pair of each, in one buffer.
        "rope_quant",
        // The inverse rope, low-rank and output projections in one buffer.
        "attn_out_chain",
        // ds41_attention_project plus the ropes after it, in one buffer.
        "attn_project",
        // The MoE block's BF16 round and the HC expand after it, in one buffer.
        "moe_tail",
        "swiglu",
        "router",
        // The indexer's top-k over the compressed scores. Counted under "router"
        // until the census was read per operation: it is not the router, and it is
        // not purely host work either -- it submits a buffer a layer.
        "indexer_topk",
        "routed_moe",
        "attention",
        // The indexer's per-position scores, the compressed-KV gather, and the fused
        // Q8_0 low projection. All three used to count as "attention", which made
        // `attention_decode_heads` look like 48 buffers a token when it was 40.
        "indexer_score",
        "gather_kv",
        "attn_out_low_q8",
        "engram_pool",
        // The whole compressor publish path in one buffer: the pooled-KV matvec, the
        // gate matvec, pool2, the compressor norm, the indexer-key projection and its
        // norm, and the rope pair with its two quantizes.
        "compressor",
        "other",
    ];

    /// The labels charged by `charge_host_site`, which are HOST time and NOT command
    /// buffers.
    ///
    /// ONE list, asserted by `charge_host_site` itself, so a census reader can tell a
    /// submission from a host charge without knowing which function wrote the row. The
    /// full census printed both kinds in a column headed "cbs", which read as 40
    /// command buffers for the expert slab when the slab submits none -- a label and a
    /// count are not enough on their own to say what was counted.
    pub const HOST_SITES: [&'static str; 3] = ["bf16_widen", "moe_prefetch", "moe_slab"];

    /// Is this label host time rather than a command buffer?
    pub fn is_host_site(label: &str) -> bool {
        Self::HOST_SITES.contains(&label)
    }

    /// The index of a site's row. Public so a probe can address a column by
    /// name rather than by the position of a string in `LABELS`.
    pub fn slot(label: &str) -> usize {
        Self::LABELS.iter().position(|l| *l == label).unwrap_or(Self::SITES - 1)
    }
}

impl Default for BridgeCost {
    fn default() -> Self {
        let mut by_site = [("", 0u64); BridgeCost::SITES];
        for (i, l) in BridgeCost::LABELS.iter().enumerate() {
            by_site[i] = (l, 0);
        }
        Self {
            command_buffers: 0,
            host_charges: 0,
            by_site,
            by_site_ns: [0; BridgeCost::SITES],
            by_site_gpu_ns: [0; BridgeCost::SITES],
            by_site_drain_ns: [0; BridgeCost::SITES],
            shared_expert_bytes: 0,
            by_site_bytes: [0; BridgeCost::SITES],
            by_site_read_bytes: [0; BridgeCost::SITES],
            readbacks: 0,
            readback_bytes: 0,
            readback_ns: 0,
            by_site_dispatch: [0; BridgeCost::SITES],
            out_alloc_bytes: 0,
            out_recycled: 0,
            expert_hits: 0,
            expert_misses: 0,
            layer_read: [0; crate::v41_step::N_LAYER as usize],
            layer_copy: [0; crate::v41_step::N_LAYER as usize],
            layer_ids: [0; crate::v41_step::N_LAYER as usize],
            layer_miss: [0; crate::v41_step::N_LAYER as usize],
            out_pool_keys: 0,
            out_pool_buffers: 0,
            out_pool_bytes: 0,
            bytes_up: 0,
            gpu_ns: 0,
            encode_ns: 0,
            drain_ns: 0,
            drain_pre_ns: 0,
            drain_post_ns: 0,
            upload_ns: 0,
            uploads: 0,
            out_alloc_ns: 0,
            out_allocs: 0,
            slab_bytes: 0,
        }
    }
}

/// Which library a kernel is taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelSource {
    /// The reference's own kernels out of `V41_BRIDGE_SOURCE`.
    Antirez,
    /// Ours out of `V41_EMITTED_SOURCE`, where a counterpart exists.
    Ours,
}

/// Our emitted name for one of his host names: the same name with a `ds4_`
/// prefix, which is what `mlir_to_msl` emits.
pub fn ours_name(host_name: &str) -> String {
    format!("ds4_{host_name}")
}

/// `DS4_V41_KERNELS` (`ours` or `antirez`, default `antirez`), overridden per
/// kernel by `DS4_V41_KERNEL_<host name>`.
///
/// Two levels on purpose: the campaign runs everything on his kernels first,
/// then swaps one kernel at a time, so a divergence bisects to a single name
/// rather than to a library.
pub fn kernel_source(host_name: &str) -> KernelSource {
    let parse = |v: &str| match v.trim() {
        "ours" => Some(KernelSource::Ours),
        "antirez" | "his" | "reference" => Some(KernelSource::Antirez),
        _ => None,
    };
    if let Ok(v) = std::env::var(format!("DS4_V41_KERNEL_{host_name}")) {
        if let Some(k) = parse(&v) {
            return k;
        }
    }
    std::env::var("DS4_V41_KERNELS")
        .ok()
        .and_then(|v| parse(&v))
        .unwrap_or(KernelSource::Antirez)
}

/// A command buffer that one call is handed and a LATER call is asked for.
///
/// The merge threads one submission through the N slots of a layer's phase A: the
/// first thing that encodes opens it, everything after appends to it, and the layer
/// commits it exactly once. `Buffers` is how a call says "encode into this one and
/// give it back" without opening a second. `None` is the single-token walk and every
/// arm that cannot deliver a buffer; `Opened` is the one flag that says someone has
/// to commit what comes back, and it is the caller's job, never the callee's.
pub mod carry {
    /// What a caller offers a stage.
    pub enum Buffers<'a> {
        /// No buffer to offer. The stage opens its own, or settles, or encodes nothing.
        None,
        /// Encode into this one and hand it back UNCOMMITTED.
        Passenger(&'a metal::CommandBuffer),
    }
}

pub struct HcProject {
    pub split: Vec<f32>,
    pub norm: Vec<f32>,
    pub qr: Vec<f32>,
    pub q: metal::Buffer,
    pub kv: metal::Buffer,
    /// The same split the host vector carries, still on the device. The output
    /// chain reads its gates from HERE: the host readback exists only for taps
    /// and for the compressor, so a caller that does not need it can skip the
    /// wait without changing a single arithmetic operation.
    pub split_dev: metal::Buffer,
    /// The project's command buffer, UNCOMMITTED, when the caller asked for no
    /// host readback. The caller appends the attention and output chain to it
    /// and commits once, which is the stage-dataflow merge: one submission
    /// where there were two. `None` means the buffer was already committed and
    /// waited here, as the capture path does.
    pub cb: Option<metal::CommandBuffer>,
    /// The caller's own buffer, still OPEN, on the one arm that has no buffer of
    /// its own to return: an unchained project (`PHASE_PROJECT` off, or a mix
    /// weight that is not F32) with no host readback. That arm encodes nothing, so
    /// it leaves the carrier untouched and hands it straight back -- `cb` is `None`
    /// there, and a caller that held a carrier and saw `cb: None` would otherwise
    /// have no way to tell "encoded into yours" from "never used it".
    pub cb_open: Option<metal::CommandBuffer>,
}

impl V41Bridge {
    /// Distinct kernel names the dispatch census can attribute. The census has
    /// found 16; the headroom is so a new kernel does not silently land in
    /// "unattributed", which the sum check would then report as a defect.
    const KERNEL_SLOTS: usize = 64;

    /// Compile `V41_BRIDGE_SOURCE` on the default device.
    ///
    /// About a megabyte of MSL and 436 entry points, so this takes seconds; a
    /// caller that dispatches more than once should keep the handle.
    pub fn open() -> Result<Self> {
        if crate::v41_source::v41_bridge_source().is_empty() {
            bail!(
                "the V4.1 bridge is empty: no upstream tree was baked. Set \
                 DS4_V41_UPSTREAM_DIR and rebuild ds4_metal."
            );
        }
        let src = bridge_source_as_he_compiles_it();
        let device = Device::system_default().context("no Metal device")?;
        let lib = device
            .new_library_with_source(&src, &metal::CompileOptions::new())
            .map_err(|e| anyhow!("the V4.1 bridge does not compile: {e}"))?;
        let queue = device.new_command_queue();
        // Our emitted library is optional: an empty bake leaves the
        // reference-only gates working and makes `ours` mode refuse loudly
        // rather than silently fall back.
        let emitted = crate::v41_source::v41_emitted_source();
        let ours = if emitted.is_empty() {
            None
        } else {
            Some(
                device
                    .new_library_with_source(emitted, &metal::CompileOptions::new())
                    .map_err(|e| anyhow!("our emitted V4.1 library does not compile: {e}"))?,
            )
        };
        Ok(Self {
            residency: Mutex::new(0),
            device,
            queue,
            lib,
            ours,
            pipelines: Mutex::new(HashMap::new()),
            taken: Mutex::new((Vec::new(), Vec::new())),
            cost: Mutex::new(BridgeCost::default()),
            pipe_hits: Mutex::new(HashMap::new()),
            out_pool: Mutex::new(HashMap::new()),
            out_pool_token: std::sync::atomic::AtomicU64::new(0),
            out_live: Mutex::new(Vec::new()),
            // One mirror set per slot. MAX_SLOTS is the concurrency the service
            // layer is allowed to have in flight; allocating the outer vector at
            // full size keeps a slot id a plain index with no growth path on the
            // hot side. Slot 0 is allocated eagerly and behaves exactly as the
            // single-session mirror always did.
            key_cache_dev: Mutex::new(
                (0..crate::v41_step::MAX_DECODE_SLOTS).map(|_| (0..4).map(|_| None).collect()).collect(),
            ),
            window_dev: Mutex::new(
                (0..crate::v41_step::MAX_DECODE_SLOTS)
                    .map(|_| (0..crate::v41_step::N_LAYER as usize).map(|_| None).collect())
                    .collect(),
            ),
            out_pool_on: std::sync::atomic::AtomicBool::new(false),
            out_pool_poison: std::sync::atomic::AtomicBool::new(false),
            out_poison_site: Mutex::new(None),
            live_site: std::sync::atomic::AtomicUsize::new(usize::MAX),
            live_dispatch: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_read_bytes: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_lread: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_lcopy: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_lids: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_lmiss: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            deferred_cbs: Mutex::new(Vec::new()),
            no_wait: std::sync::atomic::AtomicBool::new(false),
            no_wait_forced: std::sync::atomic::AtomicBool::new(false),
            defer_waits: std::sync::atomic::AtomicBool::new(false),
            defer_mask: std::sync::atomic::AtomicU64::new(0),
            drain_split: std::sync::atomic::AtomicBool::new(false),
            bf16_skip: std::sync::atomic::AtomicBool::new(false),
            bf16_skip_forced: std::sync::atomic::AtomicBool::new(false),
            slots6_pair_nr0: std::sync::atomic::AtomicU32::new(4),
            slots6_pair_nsg: std::sync::atomic::AtomicU32::new(2),
            slots6_pair_loadonly: std::sync::atomic::AtomicBool::new(false),
            slots6_pair_nodot: std::sync::atomic::AtomicBool::new(false),
            slots6_sum6_loadonly: std::sync::atomic::AtomicBool::new(false),
            slots6_sum6_nofold: std::sync::atomic::AtomicBool::new(false),
            live_expert: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_kernel: std::sync::atomic::AtomicUsize::new(usize::MAX),
            live_kernel_used: std::sync::atomic::AtomicBool::new(true),
            live_kernel_conflicts: std::sync::atomic::AtomicU64::new(0),
            double_pattern: Mutex::new(None),
            double_forced: std::sync::atomic::AtomicBool::new(false),
            double_slot: std::sync::atomic::AtomicUsize::new(usize::MAX),
            live_kernel_tg: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            live_kernel_threads: std::array::from_fn(|_| {
                std::sync::atomic::AtomicU64::new(0)
            }),
            live_kernel_dispatch: std::array::from_fn(|_| {
                std::sync::atomic::AtomicU64::new(0)
            }),
            live_site_kernel: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0))
            }),
            pso_slot: Mutex::new(HashMap::new()),
            kernel_slots: Mutex::new(Vec::new()),
            models: Mutex::new(Vec::new()),
            site_override: Mutex::new(None),
            open_site: Mutex::new(None),
            cb_opened: Mutex::new(None),
            upload_pool: Mutex::new(HashMap::new()),
            upload_cursor: Mutex::new(HashMap::new()),
            widened: Mutex::new(HashMap::new()),
            widened_bufs: Mutex::new(HashMap::new()),
            expert_pool: Mutex::new(HashMap::new()),
            open_host_ns: Mutex::new(0),
            expert_slabs: Mutex::new([None, None, None]),
            windows: Mutex::new(HashMap::new()),
            forced: Mutex::new(None),
            forced_one: Mutex::new(std::collections::HashMap::new()),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether our emitted library is present at all.
    pub fn has_ours(&self) -> bool {
        self.ours.is_some()
    }

    /// Force every swappable kernel to one library on THIS handle, ignoring the
    /// environment. `None` restores the environment's choice.
    /// Override ONE kernel's source, which beats `force_kernel_source`.
    ///
    /// `None` clears it. This is what makes a divergence bisect to a single
    /// named kernel in-process: swap one, re-run, compare.
    pub fn force_one_kernel_source(&self, host_name: &str, source: Option<KernelSource>) {
        let mut m = self.forced_one.lock().unwrap();
        match source {
            Some(s) => {
                m.insert(host_name.to_string(), s);
            }
            None => {
                m.remove(host_name);
            }
        }
    }

    pub fn force_kernel_source(&self, source: Option<KernelSource>) {
        *self.forced.lock().unwrap() = source;
    }

    /// The library this handle will take `host_name` from.
    pub fn source_for(&self, host_name: &str) -> KernelSource {
        if let Some(s) = self.forced_one.lock().unwrap().get(host_name) {
            return *s;
        }
        self.forced.lock().unwrap().unwrap_or_else(|| kernel_source(host_name))
    }

    /// The pipeline for OUR emitted counterpart of `host_name`.
    ///
    /// Refuses rather than falling back: a silent fall back to his kernel is
    /// the whole failure mode the no-fallback gate exists to catch.
    pub fn ours_pipeline(&self, host_name: &str) -> Result<ComputePipelineState> {
        let name = ours_name(host_name);
        let key = format!("ours:{name}");
        let mut cache = self.pipelines.lock().unwrap();
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let lib = self
            .ours
            .as_ref()
            .ok_or_else(|| anyhow!("no emitted V4.1 library is baked, so {name} cannot run"))?;
        let f = lib
            .get_function(&name, None)
            .map_err(|e| anyhow!("{name} is not in our emitted library: {e}"))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{name} makes no pipeline: {e}"))?;
        cache.insert(key, pso.clone());
        Ok(pso)
    }

    /// Record which library a dispatch came from, for the no-fallback gate.
    fn note(&self, host_name: &str, source: KernelSource) {
        let mut t = self.taken.lock().unwrap();
        let bucket = match source {
            KernelSource::Ours => &mut t.0,
            KernelSource::Antirez => &mut t.1,
        };
        if !bucket.iter().any(|n| n == host_name) {
            bucket.push(host_name.to_string());
        }
    }

    /// What this handle has spent on plumbing since `open` or the last reset.
    /// The per-kernel histogram since the last `reset_cost`, most-run first.
    pub fn kernel_runs(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> =
            self.pipe_hits.lock().unwrap().iter().map(|(k, n)| (k.clone(), *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    /// Charge one host readback: how many bytes the host copied out of a device
    /// buffer, and how long the copy itself took.
    ///
    /// One funnel for both readers (`RouterSelectionHandle::resolve` and
    /// `AttnAfterBuffers::read`) so the count cannot drift from the code the
    /// way `command_buffers` did when the slab copy was counted as a
    /// submission. The `ns` is the COPY only -- the wait that made it valid is
    /// already charged to `drain_ns` at the submission, and double-charging it
    /// here would make the readback look expensive when the point is that it is
    /// not.
    pub(crate) fn charge_readback(&self, bytes: usize, ns: u64) {
        let mut c = self.cost.lock().unwrap();
        c.readbacks += 1;
        c.readback_bytes += bytes as u64;
        c.readback_ns += ns;
    }

    pub fn cost(&self) -> BridgeCost {
        self.drain_live_counters();
        let (keys, buffers, bytes) = self.out_pool_footprint();
        let mut c = self.cost.lock().unwrap();
        c.out_pool_keys = keys;
        c.out_pool_buffers = buffers;
        c.out_pool_bytes = bytes;
        *c
    }

    /// One line per token for the SERVED path, where `DS4_V41_CB_CENSUS=1`.
    ///
    /// Every census in this campaign so far came from the decode-step test, and
    /// the served step is shorter (160 ms against the test's 189). Optimising
    /// the test's attribution is not the same as optimising the server's, so
    /// the same counters are exposed here for the process that actually serves
    /// requests. Env-gated at the call site; this method only reads.
    pub fn census_summary(&self, label: &str, step_ms: f64) -> String {
        let c = self.cost();
        let mut rows: Vec<(&'static str, u64, u64, u64, u64)> = BridgeCost::LABELS
            .iter()
            .enumerate()
            .map(|(i, l)| {
                (
                    *l,
                    c.by_site_ns[i],
                    c.by_site_gpu_ns[i],
                    c.by_site_dispatch[i],
                    c.by_site_bytes[i],
                )
            })
            .filter(|r| r.1 > 0 || r.3 > 0)
            .collect();
        // Split host charges out BEFORE the top-6 cut. Sorting the whole set by
        // GPU time and taking six is exactly the cut that hides a host site: a
        // host charge has no GPU time by construction, so `moe_slab` and
        // `bf16_widen` could never reach the printed rows no matter how large
        // they grew. The census therefore reported "GPU 82.9 ms" beside a 196 ms
        // step and left the other 113 ms unaccounted for, which read as if the
        // step were mostly GPU. It is not: the slab memcpy is 41.5 MB a layer
        // and it is charged as host time.
        let mut host: Vec<(&'static str, u64, u64, u64, u64)>;
        rows.retain(|r| !BridgeCost::is_host_site(r.0));
        host = BridgeCost::LABELS
            .iter()
            .enumerate()
            .map(|(i, l)| {
                (
                    *l,
                    c.by_site_ns[i],
                    c.by_site_gpu_ns[i],
                    c.by_site_dispatch[i],
                    c.by_site_bytes[i],
                )
            })
            .filter(|r| BridgeCost::is_host_site(r.0) && r.1 > 0)
            .collect();
        let host_ns: u64 = host.iter().map(|r| r.1).sum();
        rows.sort_by_key(|r| std::cmp::Reverse(r.2));
        host.sort_by_key(|r| std::cmp::Reverse(r.1));
        let gpu: u64 = c.by_site_gpu_ns.iter().sum();
        let disp: u64 = c.by_site_dispatch.iter().sum();
        let mut s = format!(
            "ds4-census {label}: {step_ms:.1} ms step, {} cbs + {} host charges, {disp} dispatches, \
             GPU {:.1} ms, encode {:.1}, drain {:.1}, up {:.1} ({:.2} GiB)",
            c.command_buffers,
            c.host_charges,
            gpu as f64 / 1e6,
            c.encode_ns as f64 / 1e6,
            c.drain_ns as f64 / 1e6,
            c.upload_ns as f64 / 1e6,
            c.bytes_up as f64 / (1u64 << 30) as f64,
        );
        // Gated, so an unrelated census run keeps its exact old line. The two
        // halves must sum to `drain` up to clock skew; a large residual means
        // the mach bracket disagrees with the Instant bracket and the split
        // should not be trusted.
        if c.drain_pre_ns > 0 || c.drain_post_ns > 0 {
            let total = c.drain_pre_ns + c.drain_post_ns;
            s.push_str(&format!(
                "\n  drain split: pre {:.1} ms (submit/queue) + post {:.1} ms (delivery) \
                 = {:.1} ms of the {:.1} ms drain; post is {:.0}%",
                c.drain_pre_ns as f64 / 1e6,
                c.drain_post_ns as f64 / 1e6,
                total as f64 / 1e6,
                c.drain_ns as f64 / 1e6,
                if total > 0 {
                    100.0 * c.drain_post_ns as f64 / total as f64
                } else {
                    0.0
                },
            ));
        }
        s.push_str(&format!(
            "\n  experts: {} hits / {} misses ({:.1}% hit), slab {:.3} GiB",
            c.expert_hits,
            c.expert_misses,
            if c.expert_hits + c.expert_misses > 0 {
                100.0 * c.expert_hits as f64 / (c.expert_hits + c.expert_misses) as f64
            } else {
                0.0
            },
            c.slab_bytes as f64 / (1u64 << 30) as f64,
        ));
        // The host readbacks row 141 named but could not count. Printed always
        // rather than behind a flag because it is one line and it is the number
        // that says whether the host is serialised behind the GPU: a token with
        // one readback per layer cannot overlap encoding with execution, and a
        // token with a handful might. The copy time beside the count is what
        // separates "the memcpy is expensive" from "the wait before it is".
        // The shared expert's own denominator. Row 147 split the routed_moe
        // site into routed kernels + a named tail but could not RATE the tail,
        // because neither byte column covers it. This does.
        if c.shared_expert_bytes > 0 {
            s.push_str(&format!(
                "\n  shared expert: {:.2} MB read this step",
                c.shared_expert_bytes as f64 / 1e6,
            ));
        }
        if c.readbacks > 0 {
            s.push_str(&format!(
                "\n  readbacks: {} a step, {:.1} KB copied, {:.2} ms in the copy itself",
                c.readbacks,
                c.readback_bytes as f64 / 1e3,
                c.readback_ns as f64 / 1e6,
            ));
        }
        for (l, wall, site_gpu, d, byt) in rows.iter().take(6) {
            // The rate is the column row 137 said was missing: a site's GB/s,
            // from the bytes it bound over the GPU time it was charged. "--"
            // where no bytes were bound (a pure compute site), never 0.
            // `site_gpu` is NANOSECONDS, so seconds is /1e9 and GB/s is
            // bytes / (ns/1e9) / 1e9 = bytes/ns. The first cut divided by
            // (ns/1e9) only and printed 318,288,285,250 GB/s -- caught by the
            // byte probe's own output, which is why that probe prints the line.
            // Two denominators, two questions. `byt` is what the site BOUND
            // (copies); `rd` is what its kernels READ. They differ only where a
            // weight is reused, and the rate quoted is over reads because that
            // is what the GPU streamed. See `by_site_read_bytes`.
            let rd = c.by_site_read_bytes[BridgeCost::slot(l)];
            let shown = if rd > 0 { rd } else { *byt };
            let rate = if shown > 0 && *site_gpu > 0 {
                format!("{:5.0} GB/s", shown as f64 / *site_gpu as f64)
            } else {
                "     --".to_string()
            };
            // Both denominators printed where they differ, because a reused
            // weight is invisible in the copy column and the two numbers are
            // the hit rate apart. Equal columns print one number, not two.
            let cols = if rd > 0 && rd != *byt {
                format!(
                    "{:5.2} MB read / {:5.2} MB copied ({:.0}% reused)",
                    rd as f64 / 1e6,
                    *byt as f64 / 1e6,
                    100.0 * (1.0 - *byt as f64 / rd as f64),
                )
            } else {
                format!("{:5.2} MB", shown as f64 / 1e6)
            };
            let drag = c.by_site_drain_ns[BridgeCost::slot(l)];
            // Command buffers the site opened -- the denominator that turns a
            // drain total into a per-wait cost. A site with 40 buffers and 9.5 ms
            // is 0.24 ms a wait; a site with 2 buffers and the same total is 4.75.
            // Without this column a large drain reads as "expensive waits" when
            // it may be "many waits", and those have different fixes.
            let cbs = c.by_site[BridgeCost::slot(l)].1;
            let per_cb = if cbs > 0 { drag as f64 / cbs as f64 / 1e6 } else { 0.0 };
            s.push_str(&format!(
                "\n  {l:<18} {:6.1} ms GPU  {:6.1} ms wall  {:6.1} ms drain  {cbs:4} cbs  {:5.2} ms/cb  {d:4} disp  {:34}  {rate}",
                *site_gpu as f64 / 1e6,
                *wall as f64 / 1e6,
                drag as f64 / 1e6,
                per_cb,
                cols
            ));
        }
        // Host charges in their own block, ranked by host time. These submit no
        // command buffer and have no GPU time, so they are not comparable to the
        // rows above and are not printed as if they were.
        s.push_str(&format!(
            "\n  host total {:.1} ms of the {:.1} ms step ({:.0}%)",
            host_ns as f64 / 1e6,
            step_ms,
            if step_ms > 0.0 { 100.0 * (host_ns as f64 / 1e6) / step_ms } else { 0.0 }
        ));
        for (l, wall, _site_gpu, _d, _byt) in host.iter().take(4) {
            s.push_str(&format!("\n  {l:<18} {:6.1} ms HOST", *wall as f64 / 1e6));
        }
        s
    }

    /// What the free lists hold right now: keys, buffers, bytes.
    ///
    /// Snapshot rather than a running total, because the question it answers is
    /// whether the pool CONVERGES -- a retained figure that keeps climbing over
    /// a long generation is the one hazard that would make this pool unsafe to
    /// enable by default, and no per-token delta shows it.
    fn out_pool_footprint(&self) -> (u64, u64, u64) {
        let pool = self.out_pool.lock().unwrap();
        let mut buffers = 0u64;
        let mut bytes = 0u64;
        for ((len, _), (_, v)) in pool.iter() {
            buffers += v.len() as u64;
            bytes += *len * v.len() as u64;
        }
        (pool.len() as u64, buffers, bytes)
    }

    /// Bound the free lists: drop what has gone unused, then drop the least
    /// recently used until the retained bytes are under the cap.
    ///
    /// `DS4_V41_OUT_POOL_IDLE` (default 128 tokens) and
    /// `DS4_V41_OUT_POOL_CAP_MIB` (default 1536) are both env-readable so the
    /// bound can be measured rather than argued; 0 for either disables that
    /// half, which is how the unbounded behaviour stays reproducible.
    ///
    /// Age first and bytes second because the two answer different questions.
    /// The key set grows by about 3 keys a position from context lengths that
    /// will never recur, and those are pure waste that age removes at no cost
    /// to the hit rate -- the measured rate is 97% within a token, so the
    /// entries age evicts are ones nothing asks for again. The byte cap is the
    /// backstop for the case age cannot see: a workload whose shapes recur just
    /// often enough to stay young while still growing.
    fn evict_out_pool(
        pool: &mut HashMap<(u64, u64), (u64, Vec<metal::Buffer>)>,
        tok: u64,
    ) {
        let env_u64 = |name: &str, default: u64| -> u64 {
            std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
        };
        let idle = env_u64("DS4_V41_OUT_POOL_IDLE", 128);
        if idle > 0 {
            pool.retain(|_, (last, _)| tok.saturating_sub(*last) <= idle);
        }
        let cap = env_u64("DS4_V41_OUT_POOL_CAP_MIB", 1536) * 1024 * 1024;
        if cap == 0 {
            return;
        }
        let bytes = |p: &HashMap<(u64, u64), (u64, Vec<metal::Buffer>)>| -> u64 {
            p.iter().map(|((len, _), (_, v))| *len * v.len() as u64).sum()
        };
        let mut held = bytes(pool);
        while held > cap {
            // The least recently used key, with the largest as the tiebreak so
            // one pass cannot stall on a thousand tiny equally-aged entries.
            let victim = pool
                .iter()
                .map(|(k, (last, v))| (*last, k.0 * v.len() as u64, *k))
                .min_by_key(|(last, size, _)| (*last, std::cmp::Reverse(*size)))
                .map(|(_, _, k)| k);
            match victim {
                Some(k) => {
                    if let Some(((len, _), (_, v))) = pool.remove_entry(&k) {
                        held = held.saturating_sub(len * v.len() as u64);
                    }
                }
                None => break,
            }
        }
    }

    /// Set the `DS4_V41_NO_WAIT` ceiling arm at RUNTIME.
    ///
    /// `reset_cost` reads this from the environment, which forces the arm to a
    /// whole process. Rows 65.6/65.7 and 130-139 paid for that: this host's
    /// step time drifts up to 39% within one protocol, so an arm chosen at
    /// startup and compared against a differently-started process measures the
    /// machine. This setter exists so the ceiling and the control can be
    /// interleaved inside ONE process lifetime, where drift is common-mode.
    ///
    /// `reset_cost` also stores from the environment on every token, so an arm
    /// set here survives only until the next token boundary -- which is exactly
    /// the granularity a caller interleaving per step wants.
    /// Set the `DS4_V41_BF16_SKIP` ceiling arm at RUNTIME.
    ///
    /// The arm makes `encode_bf16` a no-op, so it changes the bits and is not a
    /// shippable configuration -- it exists to price the CEILING of folding the
    /// BF16 round into each producer's epilogue. `kernel_dsv41_bf16_linear` is
    /// the single most frequent kernel in the step, so the ceiling is worth
    /// knowing before anyone writes those fusions.
    ///
    /// Because it changes the bits, the probe that drives it must show the
    /// output DIFFERS -- otherwise the arm did not fire and the "ceiling" is a
    /// second control, which is the defect `set_no_wait` exists to make
    /// impossible.
    pub fn set_bf16_skip(&self, on: bool) {
        self.bf16_skip_forced
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.bf16_skip
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn set_no_wait(&self, on: bool) {
        self.no_wait_forced
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.no_wait
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Rows per simdgroup in OUR slots6 pair kernel (function constant 601).
    ///
    /// 4 is the served control and the reference's baked value; 8 doubles the rows
    /// per threadgroup while NSG stays 2. Values are clamped to 1..=8 because the
    /// kernel's accumulator arrays are sized for 8 rows a simdgroup. Requesting a
    /// value other than 4 while the reference's pair is selected is refused at the
    /// dispatch site, since his kernel hardcodes 4 and would otherwise run control
    /// under an experimental label.
    pub fn set_slots6_pair_nr0(&self, n: u32) {
        self.slots6_pair_nr0
            .store(n.clamp(1, 8), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn slots6_pair_nr0(&self) -> u32 {
        self.slots6_pair_nr0
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Threadgroup height for OUR slots6 pair (function constant 600).
    ///
    /// The lever is `NSG * NR0` rows a threadgroup, so this pairs with
    /// `set_slots6_pair_nr0`. Clamped to 1..=8; our kernel's codebook loads are
    /// bounded at 256 entries / 128 signs, so a wider group cannot overrun them.
    /// The reference's slots6 pair has the same unguarded load and bakes
    /// `N_R0_IQ2_XXS`, so its arms stay at NSG=2 and the dispatch site refuses
    /// anything else when it is selected.
    pub fn set_slots6_pair_nsg(&self, n: u32) {
        self.slots6_pair_nsg
            .store(n.clamp(1, 8), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn slots6_pair_nsg(&self) -> u32 {
        self.slots6_pair_nsg
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Load-only diagnostic for OUR slots6 pair (function constant 602).
    ///
    /// On, the kernel still reads every global byte the full kernel reads but
    /// skips the codebook gathers, sign selects and float4 dots, and writes
    /// garbage. It exists to price the load path against the full kernel; it is
    /// never a served configuration. The reference's slots6 pair does not
    /// declare 602, so the dispatch site refuses this arm on his kernel.
    pub fn set_slots6_pair_loadonly(&self, on: bool) {
        self.slots6_pair_loadonly
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn slots6_pair_loadonly(&self) -> bool {
        self.slots6_pair_loadonly
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// No-dot diagnostic for OUR slots6 pair (function constant 603).
    pub fn set_slots6_pair_nodot(&self, on: bool) {
        self.slots6_pair_nodot
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn slots6_pair_nodot(&self) -> bool {
        self.slots6_pair_nodot
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Load-only diagnostic for OUR slots6 sum6 (function constant 604).
    pub fn set_slots6_sum6_loadonly(&self, on: bool) {
        self.slots6_sum6_loadonly
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn slots6_sum6_loadonly(&self) -> bool {
        self.slots6_sum6_loadonly
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// No-fold diagnostic for OUR slots6 sum6 (function constant 605).
    pub fn set_slots6_sum6_nofold(&self, on: bool) {
        self.slots6_sum6_nofold
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn slots6_sum6_nofold(&self) -> bool {
        self.slots6_sum6_nofold
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Start counting again.
    /// Set (or clear) the `DOUBLE_KERNEL` pattern at RUNTIME.
    ///
    /// `reset_cost` reads the pattern from the environment, which means the
    /// served path can only choose an arm at server startup. Rounds 65.6 and
    /// 65.7 tried to price `routed_moe` and then `attn_out_chain` that way and
    /// were defeated by drift: the treated and control arms ran minutes apart
    /// on a host whose within-run step time moved by up to 39% (round 66.0),
    /// so a sub-2 ms effect was buried in the machine's own variation.
    ///
    /// This exists so the two arms can be INTERLEAVED inside one process. The
    /// pattern is re-resolved against the already-registered slot names on
    /// every call, exactly as `reset_cost` does, and it carries the same two
    /// constraints that comment records: a slot is only matched when a
    /// pipeline name is FIRST looked up, and the resolved slot must be cleared
    /// when the pattern is cleared or a "control" arm would keep doubling
    /// whatever the previous arm resolved.
    pub fn set_double_pattern(&self, pattern: Option<String>) {
        self.double_forced
            .store(true, std::sync::atomic::Ordering::Relaxed);
        use std::sync::atomic::Ordering::Relaxed;
        *self.double_pattern.lock().unwrap() = pattern;
        if self.double_pattern.lock().unwrap().is_none() {
            self.double_slot.store(usize::MAX, Relaxed);
        } else {
            // Re-resolve against the names already registered, since a slot is
            // only matched when a pipeline's name is FIRST looked up and every
            // name is already known by the second token.
            let want = self.double_pattern.lock().unwrap().clone().unwrap();
            let slot = self
                .kernel_slots
                .lock()
                .unwrap()
                .iter()
                .position(|n| n.contains(&want));
            self.double_slot.store(slot.unwrap_or(usize::MAX), Relaxed);
        }
    }

    /// The pattern currently resolving to a live slot, or `None` if the arm is
    /// off or the name has not been seen. Read-only, for asserting in tests
    /// that a toggle actually took effect.
    pub fn double_pattern(&self) -> Option<String> {
        self.double_pattern.lock().unwrap().clone()
    }

    /// Did the arm resolve to a real kernel? This is the question the pricing
    /// print must ask, and `double_pattern().is_some()` does NOT answer it:
    /// `set_double_pattern` stores the requested pattern whether or not any
    /// registered name contains it, so a typo'd or non-existent selector still
    /// reads as `Some(..)` while `double_slot` sits at `usize::MAX` and every
    /// step quietly runs the control path. An arm that never bound reports a
    /// paired delta of ~0.00 ms, which is indistinguishable from a genuine null
    /// result, so it would retire a lever that was never tested. Ask here
    /// instead: `usize::MAX` means nothing matched.
    pub fn double_bound(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        self.double_slot.load(Relaxed) != usize::MAX
    }

    pub fn reset_cost(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        // The token boundary: last token's outputs go back to the pool, and the
        // flags are re-read here so a per-position A/B can toggle them.
        // DEFAULT ON. -22.7 ms a token (SE 4.2, rank z +8.56) against a control
        // in the same process, 191.0 -> 168.5 ms median, and bit-identical under
        // 0xA5 poison over 24 positions on BOTH quantisation paths with
        // eviction firing. Bounded at 512 MiB, which held 0.378 GiB at position
        // 399 where the unbounded version held 4.590 and was still climbing.
        //
        // `flag_enabled` rather than `== Ok("1")`, because a default-on flag
        // read for presence makes `DS4_V41_OUT_POOL=0` turn the feature ON --
        // the inversion this repo has hit at nineteen sites across two crates.
        self.out_pool_on.store(
            ds4_engine::env_flags::flag_enabled("DS4_V41_OUT_POOL", true),
            Relaxed,
        );
        self.out_pool_poison.store(
            std::env::var("DS4_V41_OUT_POOL_POISON").as_deref() == Ok("1"),
            Relaxed,
        );
        // `set_no_wait` outranks the environment, so a caller interleaving the
        // ceiling arm per step keeps it: without this the store below would
        // reset the arm at every token boundary and the "ceiling" step would
        // silently run as a control while reporting as a ceiling.
        if !self.no_wait_forced.load(Relaxed) {
            self.no_wait.store(
                std::env::var("DS4_V41_NO_WAIT").as_deref() == Ok("1"),
                Relaxed,
            );
        }
        self.drain_split.store(
            std::env::var("DS4_V41_DRAIN_SPLIT").as_deref() == Ok("1"),
            Relaxed,
        );
        if !self.bf16_skip_forced.load(Relaxed) {
            self.bf16_skip.store(
                ds4_engine::env_flags::flag_enabled("DS4_V41_BF16_SKIP", false),
                Relaxed,
            );
        }
        // The pattern is read once per token rather than per dispatch, and the
        // slot it resolves to is NOT cleared: slots are stable for the life of
        // the bridge, so a kernel first seen in an earlier token stays priced.
        //
        // `"0"` is OFF, not a pattern. The A/B harness sets every variable an
        // arm omits to "0" rather than removing it, and "0" is a substring of
        // `kernel_bin_fuse_f32_f32_f32_s1300=0_...` -- so a control arm would
        // have silently doubled three kernels and the measured delta would
        // have been the DIFFERENCE of two treatments.
        // Only from the environment when no arm has claimed the knob at runtime;
        // otherwise a caller interleaving arms inside one process has its pattern
        // wiped at every token boundary and prices nothing (see `double_forced`).
        if !self.double_forced.load(Relaxed) {
            self.set_double_pattern(
                std::env::var("DS4_V41_DOUBLE_KERNEL")
                    .ok()
                    .filter(|v| !v.is_empty() && v != "0"),
            );
        }
        *self.out_poison_site.lock().unwrap() =
            std::env::var("DS4_V41_OUT_POOL_POISON_SITE").ok();
        // UNCONDITIONALLY, whatever the flag now says. `out_live` holds the
        // PREVIOUS position's outputs, and a buffer only ever enters it while
        // the pool is on, so there is nothing an off position could contaminate
        // it with -- while gating this on the flag destroys exactly the buffers
        // a later on position needs.
        //
        // Gated, it silently broke any design where an off position can sit
        // between two on positions. A four-arm run read `recycled 34 of 1650`
        // on the pool-only arm against 1575 on the arm that also had the expert
        // cache, because only the one arm that happened to repeat gave the pool
        // a warm handoff; the pool-only arm measured the cost of the treatment
        // with none of its benefit, and the difference then presented itself as
        // a +51 ms interaction between two levers that do not interact.
        //
        // Off stops USING the pool; it does not empty it and it no longer
        // throws the carry away.
        let tok = self.out_pool_token.fetch_add(1, Relaxed) + 1;
        {
            let live = std::mem::take(&mut *self.out_live.lock().unwrap());
            let mut pool = self.out_pool.lock().unwrap();
            for (key, b) in live {
                let e = pool.entry(key).or_insert_with(|| (tok, Vec::new()));
                e.0 = tok;
                e.1.push(b);
            }
            Self::evict_out_pool(&mut pool, tok);
        }
        self.pipe_hits.lock().unwrap().clear();
        for d in self
            .live_dispatch
            .iter()
            .chain(self.live_expert.iter())
            .chain(self.live_read_bytes.iter())
            .chain(self.live_lread.iter())
            .chain(self.live_lcopy.iter())
            .chain(self.live_lids.iter())
            .chain(self.live_lmiss.iter())
            .chain(self.live_kernel_dispatch.iter())
            .chain(self.live_site_kernel.iter().flat_map(|r| r.iter()))
            .chain(self.live_kernel_tg.iter())
            .chain(self.live_kernel_threads.iter())
        {
            d.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.live_kernel_conflicts.store(0, Relaxed);
        self.live_kernel.store(usize::MAX, Relaxed);
        self.live_kernel_used.store(true, Relaxed);
        *self.cost.lock().unwrap() = BridgeCost::default();
        *self.open_site.lock().unwrap() = None;
        *self.open_host_ns.lock().unwrap() = 0;
        self.upload_cursor.lock().unwrap().clear();
    }

    /// Attribute the still-open interval, so the last stage of a token counts.
    ///
    /// Without this the final command buffer's time lands nowhere, which for a
    /// stage that runs once a token -- the head -- is the whole of it.
    pub fn close_cost(&self) {
        // THE DRAIN. Every deferred buffer is waited on here, so in-flight work
        // never crosses a token boundary and the process cannot exit with
        // command buffers outstanding.
        {
            let deferred = std::mem::take(&mut *self.deferred_cbs.lock().unwrap());
            for (_, cb) in deferred.iter() {
                cb.wait_until_completed();
            }
            if !deferred.is_empty() {
                self.upload_cursor.lock().unwrap().clear();
            }
        }
        let now = std::time::Instant::now();
        let mut open = self.open_site.lock().unwrap();
        if let Some((prev, started)) = open.take() {
            let host = std::mem::take(&mut *self.open_host_ns.lock().unwrap());
            let mut c = self.cost.lock().unwrap();
            c.by_site_ns[prev] +=
                (now.duration_since(started).as_nanos() as u64).saturating_sub(host);
        }
    }

    /// Charge host-side work to its own site, and remember it so the enclosing
    /// command-buffer interval can subtract it.
    ///
    /// Every host site goes through here, so neither the charge nor the
    /// subtraction can drift from the other.
    fn charge_host_site(&self, label: &'static str, ns: u64) {
        debug_assert!(
            BridgeCost::is_host_site(label),
            "{label} is charged as host time but is not in HOST_SITES, so the census \
             would print it as command buffers"
        );
        let i = BridgeCost::slot(label);
        {
            let mut c = self.cost.lock().unwrap();
            c.by_site_ns[i] += ns;
            c.by_site[i].1 += 1;
            c.host_charges += 1;
        }
        *self.open_host_ns.lock().unwrap() += ns;
    }

    fn charge_up(&self, bytes: u64) {
        self.cost.lock().unwrap().bytes_up += bytes;
    }

    /// Register the mapped model file, so weight slices inside it are bound
    /// no-copy rather than uploaded.
    ///
    /// # Safety
    ///
    /// The mapping must stay valid for as long as this bridge is used: Metal
    /// keeps the pointer, not a copy. Pass the slice from a live
    /// `MmapSource`, and keep that source alive.
    ///
    /// **It must outlive the bridge itself, not merely the last call.**
    /// `weight_buffer` caches the no-copy windows it builds, so those
    /// `MTLBuffer`s hold pointers into the mapping for the bridge's whole
    /// lifetime. In a function where both are locals that means declaring the
    /// `MmapSource` BEFORE the bridge, since Rust drops in reverse declaration
    /// order -- both call sites in this tree had it the other way round, under
    /// SAFETY notes claiming the mapping outlived the bridge.
    pub unsafe fn register_model(&self, bytes: &[u8]) {
        // The pread span registry is process-global while the mapping list is per-bridge,
        // so replacing the model has to forget the spans too -- otherwise a span armed for
        // a PREVIOUS model keeps serving reads, and because mmap reuses freed addresses it
        // can do so without ever declining. Measured: five stale shard spans served a
        // second export's entire slab, 1440 preads taken and 0 declined, every logit
        // non-finite.
        crate::quantized_experts::clear_gguf_spans();
        // Both caches below are keyed by something that does NOT identify the model:
        // `widened` by (address, length), `expert_pool` by layer index. Replacing the
        // model therefore invalidates every entry -- an address can be handed to a
        // different mapping, and layer 7's expert 42 is a different tensor in a
        // different export. Neither was cleared here, which is the same defect as the
        // span registry one line up, in a cache that had not yet been reached because
        // nothing outside the tests reuses a bridge across models.
        self.widened.lock().unwrap().clear();
        self.widened_bufs.lock().unwrap().clear();
        self.expert_pool.lock().unwrap().clear();
        // `windows` is the worst of the three: it holds `new_buffer_with_bytes_no_copy`
        // buffers that ALIAS the mapping's raw virtual addresses, so a stale entry is not
        // merely stale data -- it is a device-visible alias of memory that has been
        // unmapped, or handed to a different mapping. Safe to drop here because
        // registering a model happens at load, with no command buffer in flight; dropping
        // a buffer a live command buffer still references would be a use-after-free.
        self.windows.lock().unwrap().clear();
        let mut m = self.models.lock().unwrap();
        m.clear();
        m.push((bytes.as_ptr() as usize, bytes.len()));
    }

    /// Register one more mapping, for an export that is several files.
    ///
    /// Call it once per shard. `register_model` replaces the whole list, so a
    /// caller with a shard set uses this for all of them -- including the first,
    /// since there is nothing to replace.
    ///
    /// # Safety
    ///
    /// Same as [`Self::register_model`]: every registered mapping must outlive
    /// the bridge, because the no-copy windows built into it are cached for the
    /// bridge's lifetime.
    pub unsafe fn register_mapping(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // Additive for the mapping list, but a span overlapping this mapping cannot be
        // live -- two live mappings are disjoint -- so it is dropped here rather than left
        // to be matched by address containment, which cannot tell the two apart.
        crate::quantized_experts::drop_overlapping_spans(
            bytes.as_ptr() as usize,
            bytes.len(),
        );
        // A split export registers its shards one at a time, so this must stay additive
        // for anything belonging to THIS export -- hence overlap, not clear, for the
        // address-keyed cache. The expert pool has no address in its key at all, so a
        // changed mapping set invalidates it outright; registration happens at load, with
        // the pool still empty, so that costs nothing in practice.
        let base = bytes.as_ptr() as usize;
        drop_overlapping_keyed(&mut self.widened.lock().unwrap(), base, bytes.len(), |&(a, l)| {
            (a, l)
        });
        drop_overlapping_keyed(&mut self.windows.lock().unwrap(), base, bytes.len(), |&(a, l)| {
            (a, l as usize)
        });
        self.expert_pool.lock().unwrap().clear();
        let entry = (bytes.as_ptr() as usize, bytes.len());
        let mut m = self.models.lock().unwrap();
        if !m.contains(&entry) {
            m.push(entry);
        }
    }

    /// Register one shard AND arm the pread fast path for it.
    ///
    /// `register_mapping` gives the bridge a (base, len) so weights inside it bind no-copy;
    /// this additionally records the matching FILE, so the routed-expert slab can read its
    /// misses with `pread` instead of faulting cold mmap pages -- measured ~4 GB/s against
    /// ~1.3 under memory pressure (`quantized_experts.rs:990`).
    ///
    /// Returns whether the span armed. It declines rather than guesses when the slice is
    /// not the whole file, so a caller that paired a slice with another shard's path gets
    /// the memcpy, not another file's bytes.
    ///
    /// # Safety
    ///
    /// Same as [`Self::register_mapping`].
    pub unsafe fn register_mapping_file(&self, bytes: &[u8], path: &std::path::Path) -> bool {
        self.register_mapping(bytes);
        crate::quantized_experts::add_gguf_span(
            bytes.as_ptr() as usize,
            bytes.len(),
            path,
        )
    }

    /// Spans armed for the pread fast path, and how often it was taken or declined.
    ///
    /// A gate that means to measure pread has to be able to assert it was ON: the recorded
    /// failure mode is that it stays off silently at ~3x slower with no error, which makes
    /// a slow measurement indistinguishable from a fast one.
    pub fn pread_stats(&self) -> (usize, u64, u64) {
        use std::sync::atomic::Ordering;
        (
            crate::quantized_experts::gguf_spans(),
            crate::quantized_experts::PREAD_TAKEN.load(Ordering::Relaxed),
            crate::quantized_experts::PREAD_DECLINED.load(Ordering::Relaxed),
        )
    }

    /// Descriptors armed to bypass the file cache, and descriptors where arming failed.
    ///
    /// Reported so a run can assert the flag took effect. It proves arming and nothing
    /// more: the expert spans are mapped, so their pages stay resident because of the
    /// mapping and this flag only stops these descriptors adding to the cache. A fully
    /// armed run measured the same rate as an unarmed one, so neither is a storage
    /// figure -- a cold number needs a first touch in a fresh process.
    pub fn nocache_stats(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering;
        (
            crate::quantized_experts::NOCACHE_ARMED.load(Ordering::Relaxed),
            crate::quantized_experts::NOCACHE_FAILED.load(Ordering::Relaxed),
        )
    }

    /// A reused slab buffer of at least `len` bytes for role `slot` (0..3).
    ///
    /// # Safety of reuse
    ///
    /// The caller writes into the returned buffer while the GPU may, in
    /// principle, still be reading the previous contents. It cannot here: every
    /// dispatch in this host commits and `wait_until_completed`s before
    /// returning, so the previous use has finished. A chained or asynchronous
    /// host would need a fence or a ring of slabs, and this comment is the
    /// warning for whoever writes it.
    fn expert_slab(&self, slot: usize, len: u64) -> metal::Buffer {
        // DS4_V41_MOE_SLAB_REUSE=0 allocates a fresh buffer every time, so the
        // reuse can be A/B'd from one binary instead of across two builds.
        if std::env::var("DS4_V41_MOE_SLAB_REUSE").as_deref() == Ok("0") {
            return self.out_buffer_kept(len, MTLResourceOptions::StorageModeShared);
        }
        // DS4_V41_MOE_SLAB_PAD=<bytes> allocates a much LARGER slab than the
        // content needs, to separate two explanations for why the no-copy path
        // was slow. The slab reads the same ~14 MB either way; only the bound
        // buffer's size changes. If a padded slab is slow too, the cost is the
        // SIZE of the bound range per command buffer; if it stays fast, the cost
        // was the file-backed mapping. The conclusion I wrote down was the
        // second, and the attention matvecs -- ~139 MB a layer through no-copy
        // windows at about 32 GB/s -- say it cannot be the whole story.
        let pad: u64 = std::env::var("DS4_V41_MOE_SLAB_PAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let alloc = len.max(pad);
        let mut slabs = self.expert_slabs.lock().unwrap();
        if let Some((have, buf)) = &slabs[slot] {
            if *have >= alloc {
                return buf.clone();
            }
        }
        let buf = self
            .device
            .new_buffer(alloc, MTLResourceOptions::StorageModeShared);
        slabs[slot] = Some((alloc, buf.clone()));
        buf
    }

    /// A BF16 weight widened to F32, cached and charged to its own site.
    ///
    /// The widening is pure host work between two command buffers, so the
    /// interval instrument was charging it to whichever stage happened to run
    /// before it -- which is how a 512-value `quantize` came to show 30.9 ms a
    /// call. It is charged here instead.
    ///
    /// And cached, because a weight does not change: UD-IQ1_S has 27 BF16
    /// tensors and the walk was widening every one of them on every token.
    /// Keyed on the slice's address and length, which identifies a mapped
    /// tensor exactly.
    fn bf16_widened(&self, weight: &[u8], in_dim: u32, out_dim: u32) -> Result<Arc<Vec<u8>>> {
        let key = (weight.as_ptr() as usize, weight.len());
        if let Some(v) = self.widened.lock().unwrap().get(&key) {
            return Ok(v.clone());
        }
        let started = std::time::Instant::now();
        let v = Arc::new(bf16_bytes_to_f32_bytes(weight, in_dim, out_dim)?);
        self.charge_host_site("bf16_widen", started.elapsed().as_nanos() as u64);
        self.widened.lock().unwrap().insert(key, v.clone());
        Ok(v)
    }

    /// Attribute dispatches to `label` until cleared with `None`.
    ///
    /// The grouped attention-output fallback is eight `matmul_plain_round` calls
    /// a layer, and in the generic bucket they are indistinguishable from the
    /// seven other K-quant matvecs. A ranking that cannot see an 8x multiplier
    /// is not a ranking.
    pub fn attribute_to(&self, label: Option<&'static str>) {
        *self.site_override.lock().unwrap() = label;
    }

    /// How many mappings are registered, for a caller checking it took.
    /// Register a heap mapping and return a no-copy window over `[off, off+len)`.
    ///
    /// The served path registers the mmapped model file so `weight_buffer` can
    /// carve windows out of it without the host writing a byte. A TEST cannot use
    /// a model file, and round 20 showed both substitutes fail: private buffers
    /// fault inside the kernel, shared ones are paid for by the host per arm.
    /// This makes the third option available -- an anonymous mapping, registered
    /// exactly as a model shard is, from which windows are carved.
    ///
    /// # Safety
    /// `mapping` must outlive every buffer handed out, which the caller enforces
    /// by keeping the `Vec<u8>` alive for the test's duration.
    pub unsafe fn register_test_mapping(&self, mapping: &[u8]) {
        self.register_mapping(mapping);
    }

    /// A buffer for a slice of a REGISTERED mapping: no copy, no per-call upload.
    pub fn registered_window(&self, w: &[u8]) -> metal::Buffer {
        self.weight_buffer(w).0
    }

    pub fn registered_mappings(&self) -> usize {
        self.models.lock().unwrap().len()
    }

    /// A buffer for a weight slice: a cached no-copy window into the
    /// registered mapping when the slice lies inside it, an upload otherwise.
    ///
    /// Returns the buffer and the offset of the slice within it, because the
    /// window has to start on a page boundary and a tensor offset does not.
    /// Read a window's pages through `pread` so the GPU does not fault them -- but only
    /// the pages that are not already resident.
    ///
    /// A window is built once per weight and reused for the run, so its pages are faulted
    /// exactly once: by the GPU, inside command buffer execution, where the wait lands in
    /// `drain`. Measured on a purged cache, that is 2548 ms of a 3204 ms first token for
    /// 1.88 GiB of windows -- 0.78 GB/s -- while `pread` on this box runs at 7.3-7.9.
    ///
    /// The residency check is what makes this safe to leave on. Reading
    /// unconditionally was measured BOTH WAYS: 3204 -> 2122 ms cold (-1.09 s) and
    /// 421 -> 1032 ms WARM (+0.61 s), because warm there is nothing to save and every
    /// read is waste. A lever validated on one regime and defaulted on would have made
    /// every warm start 2.5x slower on its first token. `mincore` costs one byte per
    /// page to ask, so the work is skipped exactly when it would be waste.
    ///
    /// Three axes, position 0, purge before every cold arm, order reversed per replicate:
    ///
    ///   axis                      off              on             effect
    ///   cold (purged)             3122/3217 ms     2209/2226 ms   -0.95 s
    ///   warm                       370/ 412 ms      496/ 494 ms   +0.10 s
    ///   cold + 48 GiB resident    3187/3243 ms     2239/2250 ms   -0.95 s
    ///
    /// Still OPT-IN because of what the third row does NOT say. 48 GiB of competing
    /// residency left 46.7 GB of reclaimable cache, so the 1.88 GiB this reads had room
    /// and nothing was contended for. True scarcity -- a page cache smaller than the
    /// working set -- needs a 90+ GB ballast, which is the configuration that once locked
    /// a 122 GB shared box out of SSH for ~4.5 minutes at exit. That number belongs
    /// before this becomes a default, not after.
    fn prefault_window(&self, page_base: usize, span: usize) {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        if page == 0 || span == 0 {
            return;
        }
        let pages = span.div_ceil(page);
        let mut resident = vec![0i8; pages];
        let rc = unsafe {
            libc::mincore(page_base as *mut libc::c_void, span, resident.as_mut_ptr())
        };
        if rc == 0 {
            // MINCORE_INCORE is bit 0. Anything already in core costs nothing to fault,
            // so a window that is wholly resident is skipped outright.
            let missing = resident.iter().filter(|&&b| b & 0x1 == 0).count();
            if missing == 0 {
                return;
            }
        }
        // One scratch buffer for the whole window, sized to the chunk rather than to the
        // span: the destination is thrown away -- the point is the page cache -- so a
        // 1.88 GiB buffer would cost more than the fault it replaces.
        const CHUNK: usize = 8 << 20;
        let mut scratch = vec![0u8; CHUNK.min(span)];
        let mut off = 0usize;
        while off < span {
            let n = CHUNK.min(span - off);
            let ok = crate::quantized_experts::pread_span(
                (page_base + off) as *const u8,
                scratch.as_mut_ptr(),
                n,
            );
            if !ok {
                // Not in an armed span. The no-copy window is still correct; it just pays
                // the fault, which is the behaviour without any of this.
                return;
            }
            off += n;
        }
    }

    fn weight_buffer(&self, w: &[u8]) -> (metal::Buffer, u64) {
        // Charge these bytes to the site that is open now. Every matvec weight
        // is bound through here, so this is the one funnel that makes a
        // per-site GB/s computable; see `BridgeCost::by_site_bytes`.
        if w.len() > 0 {
            if let Some((site, _)) = *self.open_site.lock().unwrap() {
                self.cost.lock().unwrap().by_site_bytes[site] += w.len() as u64;
            }
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let p = w.as_ptr() as usize;
        let registered = {
            let m = self.models.lock().unwrap();
            m.iter().copied().find(|(base, len)| p >= *base && p + w.len() <= *base + *len)
        };
        if let Some((base, len)) = registered {
            {
                let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
                let page_base = p - (p % page);
                let span = ((p - page_base) as u64 + w.len() as u64 + page as u64 - 1)
                    & !(page as u64 - 1);
                // Never run past the mapping, which a round-up at the very end
                // of the file otherwise would.
                let span = span.min((base + len - page_base) as u64);
                let key = (page_base, span);
                let mut cache = self.windows.lock().unwrap();
                if !cache.contains_key(&key) {
                    // A window is built ONCE per weight and then reused for the run, so the
                    // pages behind it are faulted exactly once -- by the GPU, during command
                    // buffer execution, where the wait lands in `drain` rather than anywhere
                    // that looks like IO. Measured on a purged page cache: 2629 ms of a
                    // 3295 ms first token, for 1.88 GiB of windows, which is 0.78 GB/s. The
                    // same file read with `pread` runs at 7.3-7.9 GB/s on this box. So read
                    // the pages here instead of letting the GPU fault them.
                    //
                    // Off unless DS4_V41_PREFAULT is set, so the A/B is one binary and the
                    // default path is exactly what it was.
                    if std::env::var("DS4_V41_PREFAULT").as_deref() == Ok("1") {
                        self.prefault_window(page_base, span as usize);
                    }
                    let win = self.device.new_buffer_with_bytes_no_copy(
                        page_base as *const _,
                        span,
                        shared,
                        None,
                    );
                    if std::env::var("DS4_V41_PIN_WINDOWS").as_deref() == Ok("1") {
                        self.pin_resident(&win);
                    }
                    cache.insert(key, win);
                }
                let buf = &cache[&key];
                return (buf.clone(), (p - page_base) as u64);
            }
        }
        // A widened weight is a vector the bridge itself owns for its lifetime (the
        // `widened` map holds an Arc), so its device copy can be made once and kept.
        // Matched on the exact (address, length) of a live map entry, so no other
        // slice can hit it while that vector is alive.
        if widened_buf_on() {
            let key = (p, w.len());
            if let Some(b) = self.widened_bufs.lock().unwrap().get(&key) {
                return (b.clone(), 0);
            }
            let owned = self
                .widened
                .lock()
                .unwrap()
                .values()
                .any(|v| v.as_ptr() as usize == p && v.len() == w.len());
            if owned {
                let b = self.counted_buffer_kept_with_data(w);
                self.widened_bufs.lock().unwrap().insert(key, b.clone());
                return (b, 0);
            }
        }
        (self.counted_buffer_with_data(w.as_ptr() as *const _, w.len() as u64, shared), 0)
    }

    /// A kept (never pooled, never recycled) buffer holding a copy of `w`.
    fn counted_buffer_kept_with_data(&self, w: &[u8]) -> metal::Buffer {
        let b = self.out_buffer_kept(w.len() as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(w.as_ptr(), b.contents() as *mut u8, w.len());
        }
        let mut c = self.cost.lock().unwrap();
        c.bytes_up += w.len() as u64;
        c.uploads += 1;
        b
    }

    /// Add `buf` to the bridge's residency set (created and attached to the
    /// queue on first use), then commit and request residency, so its pages are
    /// wired before the GPU reads them. A no-op where MTLResidencySet does not
    /// exist (macOS < 15). Counts pinned bytes into `BridgeCost` via the log.
    fn pin_resident(&self, buf: &metal::Buffer) {
        use metal::foreign_types::ForeignType;
        use objc::runtime::Object;
        use objc::{msg_send, sel, sel_impl};
        let mut guard = self.residency.lock().unwrap();
        unsafe {
            if *guard == 0 {
                let Some(desc_class) = objc::runtime::Class::get("MTLResidencySetDescriptor") else {
                    eprintln!("ds4_metal: V4.1 DS4_V41_PIN_WINDOWS: no MTLResidencySet on this OS; not pinning");
                    *guard = usize::MAX;
                    return;
                };
                let desc: *mut Object = msg_send![desc_class, alloc];
                let desc: *mut Object = msg_send![desc, init];
                let device_ptr: *mut Object = std::mem::transmute(self.device.as_ptr());
                let mut error: *mut Object = std::ptr::null_mut();
                let set: *mut Object =
                    msg_send![device_ptr, newResidencySetWithDescriptor: desc error: &mut error];
                let _: () = msg_send![desc, release];
                if set.is_null() {
                    eprintln!("ds4_metal: V4.1 DS4_V41_PIN_WINDOWS: newResidencySetWithDescriptor failed; not pinning");
                    *guard = usize::MAX;
                    return;
                }
                let q: *mut Object = std::mem::transmute(self.queue.as_ptr());
                let _: () = msg_send![q, addResidencySet: set];
                *guard = set as usize;
            }
            if *guard == usize::MAX {
                return;
            }
            let set = *guard as *mut Object;
            let b: *mut Object = std::mem::transmute(buf.as_ptr());
            let _: () = msg_send![set, addAllocation: b];
            let _: () = msg_send![set, commit];
            let _: () = msg_send![set, requestResidency];
        }
        static PINNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let total = PINNED.fetch_add(buf.length(), std::sync::atomic::Ordering::Relaxed) + buf.length();
        if total >> 30 != (total - buf.length()) >> 30 {
            eprintln!("ds4_metal: V4.1 pinned {:.1} GiB of weight windows resident", total as f64 / (1u64 << 30) as f64);
        }
    }

    /// `new_buffer_with_data`, counted.
    fn counted_buffer_with_data(
        &self,
        ptr: *const std::ffi::c_void,
        len: u64,
        options: MTLResourceOptions,
    ) -> metal::Buffer {
        let started = std::time::Instant::now();
        // DS4_V41_UPLOAD_POOL=0 allocates afresh every time, so the pool can be
        // A/B'd from one binary.
        let pooled = len > 0
            && options == MTLResourceOptions::StorageModeShared
            && std::env::var("DS4_V41_UPLOAD_POOL").as_deref() != Ok("0");
        let buf = if pooled {
            let mut cursors = self.upload_cursor.lock().unwrap();
            let slot = cursors.entry(len).or_insert(0);
            let idx = *slot;
            *slot += 1;
            drop(cursors);
            let mut pool = self.upload_pool.lock().unwrap();
            let entry = pool.entry(len).or_default();
            if idx >= entry.len() {
                entry.push(self.out_buffer_kept(len, options));
            }
            let b = entry[idx].clone();
            drop(pool);
            // SAFETY: `ptr` holds `len` readable bytes -- every caller passes a
            // slice's pointer with its own byte length -- and `b` is a Shared
            // buffer of exactly `len` bytes whose previous reader has drained.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr as *const u8, b.contents() as *mut u8, len as usize);
            }
            b
        } else {
            self.device.new_buffer_with_data(ptr, len, options)
        };
        let ns = started.elapsed().as_nanos() as u64;
        if upload_hist_on() {
            let site = self.live_site.load(std::sync::atomic::Ordering::Relaxed);
            let label = if site < BridgeCost::SITES { BridgeCost::LABELS[site] } else { "-" };
            let mut h = UPLOAD_HIST.lock().unwrap();
            let e = h.entry((len, label)).or_insert((0, 0));
            if e.0 == 0 && len >= 1 << 20 {
                let bt = std::backtrace::Backtrace::force_capture().to_string();
                let frames: Vec<&str> = bt
                    .lines()
                    .filter(|l| l.contains("v41_") && !l.contains("counted_buffer_with_data"))
                    .take(6)
                    .map(|l| l.trim())
                    .collect();
                eprintln!("ds4-upload-site: len={len} site={label} :: {}", frames.join(" <- "));
            }
            e.0 += 1;
            e.1 += ns;
        }
        {
            let mut c = self.cost.lock().unwrap();
            c.bytes_up += len;
            c.upload_ns += ns;
            c.uploads += 1;
        }
        buf
    }

    /// An output buffer, counted and timed.
    ///
    /// Every `device.new_buffer` in this host goes through here, so the count
    /// cannot drift from the code. MEASURED FIRST: 1648 allocations a token for
    /// 11 ms, which is 6 ms a thousand and 6% of a 184 ms step.
    ///
    /// `DS4_V41_OUT_POOL=1` recycles them at the token boundary instead. The
    /// hazard is real and is the reason this was left undone: a recycled buffer
    /// arrives holding the PREVIOUS token's bytes, so a kernel that writes only
    /// part of its output returns stale bytes where a fresh buffer returns
    /// zeros. Metal does not promise zeroed memory either, so this is a change
    /// of what the engine RELIES on rather than of what it is given.
    ///
    /// `DS4_V41_OUT_POOL_POISON=1` is the positive control for that hazard: it
    /// fills every recycled buffer with 0xA5 before handing it over, so a kernel
    /// depending on a zero background cannot pass quietly. A bit-identity gate
    /// run WITHOUT the poison cannot distinguish "nothing relies on zeros" from
    /// "the previous token's bytes happened to be the same" -- which for a
    /// stable token sequence they often are.
    /// An output buffer that the CALLER keeps past this token: counted and
    /// timed like any other, and never registered for recycling.
    ///
    /// The distinction is not cosmetic. The upload pool, the expert slab and the
    /// expert-id pool all allocate through here and hold what they get across
    /// positions, so reclaiming their buffers at the token boundary handed the
    /// same memory out as a fresh scratch output while another cache still owned
    /// it -- one buffer serving as an input and an output at once. The poison
    /// mode found it as a wrong token at every odd position, from EVERY site,
    /// which is the signature of a lifetime bug rather than of a kernel that
    /// leaves part of its output unwritten.
    fn out_buffer_kept(&self, len: u64, options: MTLResourceOptions) -> metal::Buffer {
        let started = std::time::Instant::now();
        let b = self.device.new_buffer(len, options);
        let ns = started.elapsed().as_nanos() as u64;
        let mut c = self.cost.lock().unwrap();
        c.out_alloc_ns += ns;
        c.out_allocs += 1;
        c.out_alloc_bytes += len;
        b
    }

    pub(crate) fn out_buffer(&self, len: u64, options: MTLResourceOptions) -> metal::Buffer {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let mut recycled = false;
        let b = if self.out_pool_on.load(Relaxed) {
            let tok = self.out_pool_token.load(Relaxed);
            let got = self
                .out_pool
                .lock()
                .unwrap()
                .get_mut(&(len, options.bits()))
                .and_then(|e| {
                    e.0 = tok;
                    e.1.pop()
                });
            match got {
                Some(b) => {
                    recycled = true;
                    let poison = self.out_pool_poison.load(Relaxed)
                        && match &*self.out_poison_site.lock().unwrap() {
                            None => true,
                            Some(only) => {
                                let site = self.live_site.load(Relaxed);
                                site < BridgeCost::SITES
                                    && BridgeCost::LABELS[site] == only.as_str()
                            }
                        };
                    if poison && len > 0 {
                        // Every option in this host is a shared mode, so
                        // `contents()` is a live host pointer; a private buffer
                        // would return null and must never be written here.
                        let p = b.contents();
                        if !p.is_null() {
                            unsafe { std::ptr::write_bytes(p as *mut u8, 0xA5, len as usize) };
                        }
                    }
                    b
                }
                None => self.device.new_buffer(len, options),
            }
        } else {
            self.device.new_buffer(len, options)
        };
        if self.out_pool_on.load(Relaxed) {
            self.out_live.lock().unwrap().push(((len, options.bits()), b.clone()));
        }
        let ns = started.elapsed().as_nanos() as u64;
        let mut c = self.cost.lock().unwrap();
        c.out_alloc_ns += ns;
        c.out_allocs += 1;
        c.out_alloc_bytes += len;
        if recycled {
            c.out_recycled += 1;
        }
        b
    }

    /// Dispatch, counted against the site whose command buffer is open.
    ///
    /// Every dispatch in this host goes through here, so the per-site count
    /// cannot drift from the code -- the same property `command_buffer_at`
    /// gives the submission count. Lock order is cost then `open_site`,
    /// matching every other charge.
    /// Set a pipeline on an encoder, and publish the slot every dispatch after
    /// it is charged to.
    ///
    /// THE ATTRIBUTION POINT IS THE SET, NOT THE FETCH. Keying on "the pipeline
    /// most recently fetched" produced a ranking that credited
    /// `kernel_argsort_f32_i32_desc` with 488 dispatches a token where
    /// `router_select` issues one a layer: that function fetches nine pipelines
    /// before its first dispatch, and `unary_pipeline`/`bin_pipeline`/
    /// `specialised_shorts` published nothing at all. Setting is the last thing
    /// that happens before a dispatch, so a loop that sets once and dispatches
    /// many times attributes every one of them correctly.
    ///
    /// The slot is found by REVERSE-SCANNING `self.pipelines`, once per distinct
    /// pipeline, rather than by hooking the six `cache.insert` sites -- so a
    /// seventh insert site cannot slip past this, which is the failure this
    /// whole census exists to have caught.
    fn set_pipeline(
        &self,
        encoder: &metal::ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
    ) {
        use metal::foreign_types::ForeignType;
        use std::sync::atomic::Ordering::Relaxed;
        let key = pso.as_ptr() as usize;
        let slot = {
            let mut map = self.pso_slot.lock().unwrap();
            match map.get(&key) {
                Some(s) => *s,
                None => {
                    let name = self
                        .pipelines
                        .lock()
                        .unwrap()
                        .iter()
                        .find(|(_, p)| p.as_ptr() as usize == key)
                        .map(|(n, _)| n.clone());
                    let slot = match name {
                        Some(n) => {
                            let mut slots = self.kernel_slots.lock().unwrap();
                            match slots.iter().position(|s| *s == n) {
                                Some(i) => i,
                                None if slots.len() < Self::KERNEL_SLOTS => {
                                    slots.push(n);
                                    slots.len() - 1
                                }
                                None => usize::MAX,
                            }
                        }
                        None => usize::MAX,
                    };
                    // Resolve the double-dispatch pattern the one time this
                    // pipeline's name is looked up.
                    if slot < Self::KERNEL_SLOTS {
                        let want = self.double_pattern.lock().unwrap().clone();
                        if let Some(w) = want {
                            let hit = self
                                .kernel_slots
                                .lock()
                                .unwrap()
                                .get(slot)
                                .map(|n| n.contains(&w))
                                .unwrap_or(false);
                            if hit {
                                self.double_slot.store(slot, Relaxed);
                            }
                        }
                    }
                    map.insert(key, slot);
                    slot
                }
            }
        };
        // A set that replaces a slot which never dispatched. Under set-time
        // attribution this should be ZERO; it is kept because it was nonzero
        // (200 a token) under fetch-time attribution and the sum check could
        // not see it.
        if !self.live_kernel_used.load(Relaxed)
            && self.live_kernel.load(Relaxed) != usize::MAX
        {
            self.live_kernel_conflicts.fetch_add(1, Relaxed);
        }
        self.live_kernel.store(slot, Relaxed);
        self.live_kernel_used.store(false, Relaxed);
        encoder.set_compute_pipeline_state(pso);
    }

    fn counted_dispatch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        grid: metal::MTLSize,
        tg: metal::MTLSize,
    ) {
        self.note_dispatch_geometry(grid, tg);
        enc.dispatch_thread_groups(grid, tg);
        if self.doubling() {
            // Counted, so the dispatch total is this arm's proof that it fired.
            self.note_dispatch_geometry(grid, tg);
            enc.dispatch_thread_groups(grid, tg);
        }
    }

    /// The non-uniform-threadgroup form, counted the same way.
    fn counted_dispatch_threads(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        grid: metal::MTLSize,
        tg: metal::MTLSize,
    ) {
        // `dispatch_threads` takes a THREAD grid, so the threadgroup count is
        // the ceiling of the division rather than the grid itself.
        self.note_dispatch_geometry(
            metal::MTLSize::new(
                grid.width.div_ceil(tg.width.max(1)),
                grid.height.div_ceil(tg.height.max(1)),
                grid.depth.div_ceil(tg.depth.max(1)),
            ),
            tg,
        );
        enc.dispatch_threads(grid, tg);
        if self.doubling() {
            self.note_dispatch_geometry(
                metal::MTLSize::new(
                    grid.width.div_ceil(tg.width.max(1)),
                    grid.height.div_ceil(tg.height.max(1)),
                    grid.depth.div_ceil(tg.depth.max(1)),
                ),
                tg,
            );
            enc.dispatch_threads(grid, tg);
        }
    }

    /// TWO RELAXED ATOMICS, not the cost mutex.
    ///
    /// The first version of this counter took `cost` AND `open_site` per
    /// dispatch. A counter on an encode path cannot share the lock that every
    /// charge, every allocation and every submission also takes -- and the
    /// site index is published as an atomic for the same reason.
    /// Whether the kernel now set is the one being priced. One atomic load on
    /// the encode path, and `usize::MAX` when no pattern matched anything --
    /// which is also how an arm that names a kernel that never ran reports
    /// itself, as a dispatch total identical to the control's.
    fn doubling(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let want = self.double_slot.load(Relaxed);
        want != usize::MAX && self.live_kernel.load(Relaxed) == want
    }

    fn note_dispatch_geometry(&self, grid: metal::MTLSize, tg: metal::MTLSize) {
        use std::sync::atomic::Ordering::Relaxed;
        let groups = grid.width * grid.height * grid.depth;
        let per = tg.width * tg.height * tg.depth;
        let k = self.live_kernel.load(Relaxed);
        if k < Self::KERNEL_SLOTS {
            self.live_kernel_tg[k].fetch_add(groups, Relaxed);
            self.live_kernel_threads[k].fetch_add(groups * per, Relaxed);
        }
        self.note_dispatch();
    }

    fn note_dispatch(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let site = self.live_site.load(Relaxed);
        if site < BridgeCost::SITES {
            self.live_dispatch[site].fetch_add(1, Relaxed);
        }
        let k = self.live_kernel.load(Relaxed);
        if k < Self::KERNEL_SLOTS {
            self.live_kernel_dispatch[k].fetch_add(1, Relaxed);
            // `live_site` starts at usize::MAX and is only a valid index once a
            // command buffer has been opened; the same guard the dispatch
            // counter above uses. Without it this indexes out of bounds on a
            // dispatch that lands before any site is open.
            if site < BridgeCost::SITES {
                self.live_site_kernel[site][k].fetch_add(1, Relaxed);
            }
            self.live_kernel_used.store(true, Relaxed);
        }
    }

    /// Dispatches per kernel for this token, with the total so the two can be
    /// checked against `by_site_dispatch`.
    ///
    /// Attribution is by "the pipeline fetched most recently", which is right
    /// whenever a caller fetches then dispatches and wrong when a caller
    /// fetches several pipelines up front. The third return value counts those
    /// conflicts, and a ranking is only usable when it is ZERO -- the sum
    /// cannot tell, because a misattributed dispatch is still counted once.
    pub fn kernel_dispatches(&self) -> (Vec<(String, u64)>, u64, u64) {
        let (v, total, conflicts) = self.kernel_geometry();
        (v.into_iter().map(|(n, d, _, _)| (n, d)).collect(), total, conflicts)
    }

    /// Which kernels a given SITE was charged, biggest first.
    ///
    /// The per-site dispatch total says how many and the global histogram says
    /// which kernels ran, but neither says which kernels ran AT THAT SITE --
    /// and a site that fuses several stages into one command buffer (as the
    /// routed MoE's tail does by design) is exactly the case where the two
    /// readings disagree. Row 146 left that open; this closes it with a count.
    pub fn site_kernel_dispatches(&self, site_label: &str) -> Vec<(String, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let site = BridgeCost::slot(site_label);
        let slots = self.kernel_slots.lock().unwrap();
        let mut v: Vec<(String, u64)> = slots
            .iter()
            .enumerate()
            .map(|(k, n)| (n.clone(), self.live_site_kernel[site][k].load(Relaxed)))
            .filter(|(_, d)| *d > 0)
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    /// Per kernel: dispatches, threadgroups and threads, all summed over the
    /// token. `threads / threadgroups` is the width of a threadgroup and
    /// `threadgroups / dispatches` is how much of the machine one dispatch
    /// asks for -- the quantity a count cannot express.
    pub fn kernel_geometry(&self) -> (Vec<(String, u64, u64, u64)>, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let slots = self.kernel_slots.lock().unwrap();
        let mut v: Vec<(String, u64, u64, u64)> = slots
            .iter()
            .enumerate()
            .map(|(i, n)| {
                (
                    n.clone(),
                    self.live_kernel_dispatch[i].load(Relaxed),
                    self.live_kernel_tg[i].load(Relaxed),
                    self.live_kernel_threads[i].load(Relaxed),
                )
            })
            .filter(|(_, n, _, _)| *n > 0)
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let total = v.iter().map(|(_, n, _, _)| *n).sum();
        (v, total, self.live_kernel_conflicts.load(Relaxed))
    }

    /// Fold the atomic encode-path counters into the census and zero them, so
    /// the two cannot disagree about which token they describe.
    fn drain_live_counters(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut c = self.cost.lock().unwrap();
        for i in 0..BridgeCost::SITES {
            c.by_site_dispatch[i] += self.live_dispatch[i].swap(0, Relaxed);
        }
        for i in 0..BridgeCost::SITES {
            c.by_site_read_bytes[i] += self.live_read_bytes[i].swap(0, Relaxed);
        }
        c.expert_misses += self.live_expert[0].swap(0, Relaxed);
        c.expert_hits += self.live_expert[1].swap(0, Relaxed);
        // Per-layer routed bytes, for the read-column gate. Summed into a
        // single tuple of totals then written under the cost lock, so a probe
        // reads one consistent snapshot rather than four racing arrays.
        for k in 0..crate::v41_step::N_LAYER as usize {
            // `+=`, not `=`: `cost()` is not idempotent-free -- the census
            // prints it and a probe reads it again -- and an assignment here
            // means the SECOND drain stamps zeros over the first. That is
            // exactly what the probe's gate caught: `routed_moe` read 2063 MB
            // while every layer said 0.
            c.layer_read[k] += self.live_lread[k].swap(0, Relaxed);
            c.layer_copy[k] += self.live_lcopy[k].swap(0, Relaxed);
            c.layer_ids[k] += self.live_lids[k].swap(0, Relaxed);
            c.layer_miss[k] += self.live_lmiss[k].swap(0, Relaxed);
        }
    }

    /// A command buffer, counted and ATTRIBUTED. Every call site goes through
    /// this so neither the count nor the attribution can drift from the code.
    /// `command_buffer_at`, owned, for a walk that fills one buffer with
    /// several passenger stages and commits it itself.
    pub fn open_command_buffer(&self, label: &'static str) -> metal::CommandBuffer {
        self.command_buffer_at(label).to_owned()
    }

    pub(crate) fn command_buffer_at(&self, label: &'static str) -> &metal::CommandBufferRef {
        {
            let now = std::time::Instant::now();
            let i = BridgeCost::slot(label);
            let mut c = self.cost.lock().unwrap();
            c.command_buffers += 1;
            c.by_site[i].1 += 1;
            // Close the previous interval against ITS site, then open this one.
            let mut open = self.open_site.lock().unwrap();
            if let Some((prev, started)) = *open {
                // Less the host work already charged to its own site inside it.
                let host = std::mem::take(&mut *self.open_host_ns.lock().unwrap());
                c.by_site_ns[prev] += (now.duration_since(started).as_nanos() as u64)
                    .saturating_sub(host);
            }
            *open = Some((i, now));
            self.live_site.store(i, std::sync::atomic::Ordering::Relaxed);
            *self.cb_opened.lock().unwrap() = Some(now);
        }
        self.queue.new_command_buffer()
    }

    /// Wait for `cb` and charge the GPU-busy time it reports.
    ///
    /// Replaces a bare `cb.wait_until_completed()` at every site, so the
    /// GPU-busy total cannot drift from the command-buffer count: the same call
    /// that blocks is the one that accounts. `GPUStartTime`/`GPUEndTime` are
    /// only valid once the buffer has completed, which is why this reads them
    /// after the wait and not in a completion handler.
    ///
    /// The clocks are in seconds as `f64`, mach-absolute based and already in
    /// the same timebase as each other; a buffer that reports either as zero
    /// (nothing was encoded, or the driver declined to time it) contributes
    /// nothing rather than a bogus epoch-sized interval.
    /// Wait on every buffer whose wait was deferred, charging each to the site
    /// that opened it.
    ///
    /// The readers call this before copying a result to the host. That is what
    /// makes selective deferral correct where `no_wait` is not: the copy happens
    /// after the work that fills it, on the same buffer, with the same bits.
    ///
    /// GPU time is charged here rather than at commit, to the recorded site, so
    /// the per-site GPU column still sums to the same total it does on the
    /// waiting arm. **Drain is deliberately NOT charged**: on this arm the host
    /// never sat through it, and inventing a value would let a deferred step
    /// report the same drain as a waiting one. The absence IS the measurement.
    pub fn wait_deferred(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let items: Vec<(usize, metal::CommandBuffer)> =
            std::mem::take(&mut *self.deferred_cbs.lock().unwrap());
        if items.is_empty() {
            return;
        }
        let mut c = self.cost.lock().unwrap();
        for (site, cb) in items.iter() {
            cb.wait_until_completed();
            // `metal::CommandBuffer` is an owned WRAPPER; the ObjC object is
            // behind it. `wait_and_charge_gpu` can transmute its argument
            // directly because that is already a `&CommandBufferRef` -- doing
            // the same here aborted with "Attempt to use unknown class" and
            // killed the process. Deref first, then take the object pointer.
            let r: &metal::CommandBufferRef = &**cb;
            let (s, e) = unsafe {
                use objc::{msg_send, sel, sel_impl};
                let p: *mut objc::runtime::Object = std::mem::transmute(r);
                let s: f64 = msg_send![p, GPUStartTime];
                let e: f64 = msg_send![p, GPUEndTime];
                (s, e)
            };
            let gpu = if e > s && s > 0.0 { ((e - s) * 1e9) as u64 } else { 0 };
            c.gpu_ns += gpu;
            if *site < BridgeCost::SITES {
                c.by_site_gpu_ns[*site] += gpu;
            }
        }
        drop(c);
        // Every deferred buffer is now complete, so the pool's cursors can go
        // back to zero -- the same safety argument `wait_and_charge_gpu` makes,
        // made at the point where it is true rather than at every commit.
        self.upload_cursor.lock().unwrap().clear();
    }

    /// Turn SELECTIVE WAIT-DEFERRAL on or off at runtime.
    ///
    /// Off by default and off in the shipped path until a probe shows it is both
    /// bit-identical and faster. The arms must be interleaved in one process for
    /// the comparison to mean anything on this host.
    pub fn set_defer_waits(&self, on: bool) {
        self.defer_waits
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Limit deferral to the named sites. Empty means every site.
    pub fn set_defer_sites(&self, labels: &[&str]) {
        let mut mask = 0u64;
        for l in labels {
            let i = BridgeCost::slot(l);
            if i < BridgeCost::SITES {
                mask |= 1 << i;
            }
        }
        self.defer_mask
            .store(mask, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn wait_and_charge_gpu(&self, cb: &metal::CommandBufferRef) {
        // Entering here, the buffer has been encoded and committed, so the gap
        // since it was opened is the encode.
        let entered = std::time::Instant::now();
        // Bracket the wait in the GPU's own timebase. Only when the split is
        // gated on, because the reading is two syscalls and this is the hot
        // path; `pre`/`post` are the whole point of the gate anyway.
        let split_on = self.drain_split.load(std::sync::atomic::Ordering::Relaxed);
        let host_pre_commit = if split_on {
            crate::single_buffer_encoder::mach_now_secs()
        } else {
            0.0
        };
        let encode = self
            .cb_opened
            .lock()
            .unwrap()
            .take()
            .map(|t| entered.duration_since(t).as_nanos() as u64)
            .unwrap_or(0);
        let site_now = self
            .open_site
            .lock()
            .unwrap()
            .map(|(s, _)| s)
            .unwrap_or(usize::MAX);
        if self.no_wait.load(std::sync::atomic::Ordering::Relaxed) {
            // The ceiling arm: retain and move on. `close_cost` drains these.
            self.deferred_cbs.lock().unwrap().push((usize::MAX, cb.to_owned()));
        } else if self.defer_waits.load(std::sync::atomic::Ordering::Relaxed)
            && {
                let mask = self.defer_mask.load(std::sync::atomic::Ordering::Relaxed);
                mask == 0
                    || (site_now < BridgeCost::SITES && mask & (1 << site_now) != 0)
            }
        {
            // SELECTIVE DEFERRAL. Hand the buffer to whoever reads first, and
            // charge only the encode now -- the GPU window and the drain are
            // charged when it is finally waited, by `wait_deferred`. Returning
            // here is the whole saving: everything below this point is host
            // blocking.
            self.deferred_cbs.lock().unwrap().push((site_now, cb.to_owned()));
            self.cost.lock().unwrap().encode_ns += encode;
            return;
        } else {
            cb.wait_until_completed();
        }
        let blocked = entered.elapsed().as_nanos() as u64;
        let host_post_wait = if split_on {
            crate::single_buffer_encoder::mach_now_secs()
        } else {
            0.0
        };
        let (s, e) = unsafe {
            use objc::{msg_send, sel, sel_impl};
            let p: *mut objc::runtime::Object = std::mem::transmute(cb);
            let s: f64 = msg_send![p, GPUStartTime];
            let e: f64 = msg_send![p, GPUEndTime];
            (s, e)
        };
        // Every input buffer this command buffer read is now free, so the
        // pool's cursors go back to zero. This is the whole safety argument for
        // reusing them, and it lives next to the wait that makes it true.
        //
        // BUT ONLY WHEN NOTHING IS STILL OUTSTANDING. Under selective deferral
        // another command buffer may be in flight reading buffers from this very
        // pool; clearing the cursors here would hand those buffers to the next
        // caller and let it overwrite them mid-read. That is not a theory: the
        // per-site probe deferred ONE site at a time and every one of the ten
        // produced all 129,280 logits different, while a null arm with both
        // sides waiting agreed bit-for-bit. The pool, not the deferral, was the
        // defect.
        if self.deferred_cbs.lock().unwrap().is_empty() {
            self.upload_cursor.lock().unwrap().clear();
        }
        let gpu = if e > s && s > 0.0 { ((e - s) * 1e9) as u64 } else { 0 };
        let mut c = self.cost.lock().unwrap();
        c.gpu_ns += gpu;
        c.encode_ns += encode;
        // Same site the buffer was opened against, so the per-site GPU column
        // cannot drift from the per-site wall column. Lock order is cost then
        // open_site, matching `command_buffer_at`.
        if let Some((site, _)) = *self.open_site.lock().unwrap() {
            c.by_site_gpu_ns[site] += gpu;
        }
        // The GPU's busy window sits inside the block, so what is left is the
        // submit latency plus the completion delivery. Saturating because the
        // two clocks are different sources and a tiny negative is possible on a
        // buffer that reports almost no work.
        let drain = blocked.saturating_sub(gpu);
        c.drain_ns += drain;
        // Same site as the GPU column, charged at the same point, so a site's
        // drain cannot land on a different site than its GPU time did. This is
        // the column row 142 asked for: without it the router's 40 dependent
        // waits are folded into one total and cannot be priced.
        if let Some((site, _)) = *self.open_site.lock().unwrap() {
            c.by_site_drain_ns[site] += drain;
        }
        // Only meaningful where the GPU actually reported a timed window
        // (`gpu > 0`), matching the guard that produced it. Without that, a
        // buffer with `s == 0.0` would charge the whole mach epoch to `pre`.
        if split_on && gpu > 0 {
            let pre = ((s - host_pre_commit) * 1.0e9).max(0.0) as u64;
            let post = ((host_post_wait - e) * 1.0e9).max(0.0) as u64;
            c.drain_pre_ns += pre;
            c.drain_post_ns += post;
        }
    }

    /// (kernels taken from ours, kernels taken from his) since `open`.
    pub fn sources_taken(&self) -> (Vec<String>, Vec<String>) {
        let t = self.taken.lock().unwrap();
        (t.0.clone(), t.1.clone())
    }

    /// Host names we have an emitted counterpart AND a binding shim for.
    ///
    /// The emitted library carries more than this — `candidate_blocks`,
    /// `candidate_filter`, `indexer_pack`, `carry_copy`,
    /// `moe_packed_offsets` and the vision pair — but those have no reference
    /// row at any size this suite runs, or need hardware this box lacks, so
    /// driving them would compare nothing.
    pub fn swappable_kernels() -> &'static [&'static str] {
        &[
            "kernel_dsv41_engram_add",
            "kernel_dsv41_pool2",
            "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32",
            "kernel_mul_mv_id_q2_K_sum6_f32",
        ]
    }

    /// A pipeline for one of the reference's `host_name`s.
    ///
    /// A name that is in the source but behind `#ifdef DS4_METAL_HAS_TENSOR`
    /// resolves to no function on pre-M5 hardware (see
    /// `v41_pipelines::hardware_gated_kernel_is_absent_for_the_stated_reason`),
    /// which is why this reports the name rather than unwrapping.
    /// Does the reference's library define this kernel at all?
    ///
    /// `source_for` resolves a *preference*, and the preference defaults to his.
    /// That is right for the kernels this port exists to compare against, and
    /// wrong for the ones only we have: his library has no IQ1_S expert matvec.
    /// Asking the preference for those produced "Function
    /// kernel_mul_mv_id_iq1_s_pair_swiglu_f32 was not found in the library" from
    /// three layers down, which reads as a build problem rather than as what it is.
    pub fn antirez_has(&self, host_name: &str) -> bool {
        self.lib.get_function(host_name, None).is_ok()
    }

    /// The source to use, with "he does not have it" resolved to ours.
    ///
    /// An EXPLICIT choice of his for a kernel he lacks is an error rather than a
    /// quiet switch to ours. A gate that asked for his kernels and silently got
    /// ours would report a comparison it never made -- and the override exists
    /// precisely so a divergence bisects to one named kernel.
    pub fn source_for_available(&self, host_name: &str) -> Result<KernelSource> {
        if self.antirez_has(host_name) {
            return Ok(self.source_for(host_name));
        }
        if self.forced_one.lock().unwrap().get(host_name) == Some(&KernelSource::Antirez)
            || *self.forced.lock().unwrap() == Some(KernelSource::Antirez)
        {
            bail!(
                "{host_name} was forced to the reference's kernels and his library does \
                 not define it; ours is the only implementation"
            );
        }
        Ok(KernelSource::Ours)
    }

    /// `specialised_shorts`, choosing the LIBRARY by the same switch `pipeline`
    /// uses.
    ///
    /// `specialised_shorts` searches only `self.lib`, so a kernel that exists
    /// solely in the emitted library -- as the `ds4_` slots6 pair does -- was
    /// unreachable no matter what `DS4_V41_KERNEL_<name>` said. That is why the
    /// handoff recorded the slots6 pair as having no implementation to compare
    /// against: the implementation question and the SELECTION question were
    /// conflated, and only the selection one was blocking.
    fn specialised_shorts_src(
        &self,
        host_name: &str,
        shorts: &[(u64, i16)],
        bools: &[(u64, bool)],
    ) -> Result<ComputePipelineState> {
        if self.source_for_available(host_name)? == KernelSource::Ours {
            return self.ours_specialised(host_name, shorts, bools);
        }
        self.specialised_shorts(host_name, shorts, bools)
    }

    /// OUR library, specialised by function constants, without consulting the
    /// source switch. Split out of `specialised_shorts_src` so a probe can ask
    /// whether OUR kernel exists and builds. `ours_pipeline` cannot answer that
    /// for a kernel that declares a function constant (it supplies none and
    /// `get_function` therefore refuses), which is exactly the slots6 pair now.
    fn ours_specialised(
        &self,
        host_name: &str,
        shorts: &[(u64, i16)],
        bools: &[(u64, bool)],
    ) -> Result<ComputePipelineState> {
        let name = ours_name(host_name);
        let mut key = format!("ours:{name}");
        for (i, v) in shorts { key.push_str(&format!("_s{i}={v}")); }
        for (i, v) in bools { key.push_str(&format!("_b{i}={}", *v as u8)); }
        let mut cache = self.pipelines.lock().unwrap();
        if let Some(p) = cache.get(&key) { return Ok(p.clone()); }
        let constants = metal::FunctionConstantValues::new();
        for (idx, v) in shorts {
            let n = *v;
            constants.set_constant_value_at_index(
                &n as *const i16 as *const _, metal::MTLDataType::Short, *idx);
        }
        for (idx, v) in bools {
            let b = *v;
            constants.set_constant_value_at_index(
                &b as *const bool as *const _, metal::MTLDataType::Bool, *idx);
        }
        let lib = self.ours.as_ref().ok_or_else(|| {
            anyhow!("no emitted V4.1 library is baked, so {name} cannot run")
        })?;
        let f = lib.get_function(&name, Some(constants))
            .map_err(|e| anyhow!("{key}: no such specialised function: {e}"))?;
        let pso = self.device.new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{key}: makes no pipeline: {e}"))?;
        cache.insert(key, pso.clone());
        Ok(pso)
    }

    /// Public seam for probes: specialise OUR library directly, whatever the
    /// source switch says. Only kernels that DECLARE the supplied constants can
    /// be fetched this way.
    pub fn ours_specialised_for_test(
        &self,
        host_name: &str,
        shorts: &[(u64, i16)],
    ) -> Result<ComputePipelineState> {
        self.ours_specialised(host_name, shorts, &[])
    }

    /// The specialised pipeline's threadgroup ceiling, for probes.
    pub fn specialised_shorts_for_test(
        &self,
        host_name: &str,
        index: u64,
        value: i16,
    ) -> Result<u64> {
        let p = self.specialised_shorts(host_name, &[(index, value)], &[])?;
        Ok(p.max_total_threads_per_threadgroup() as u64)
    }

    pub fn pipeline(&self, host_name: &str) -> Result<ComputePipelineState> {
        *self
            .pipe_hits
            .lock()
            .unwrap()
            .entry(host_name.to_string())
            .or_insert(0) += 1;
        let mut cache = self.pipelines.lock().unwrap();
        if let Some(p) = cache.get(host_name) {
            return Ok(p.clone());
        }
        let f = self
            .lib
            .get_function(host_name, None)
            .map_err(|e| anyhow!("{host_name} resolves to no function in the bridge: {e}"))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{host_name} makes no pipeline: {e}"))?;
        // The Qwen3.8 trap: a dispatch wider than the pipeline's maximum does
        // not error, it does not run, and the output buffer keeps whatever was
        // in it. Refuse here instead.
        cache.insert(host_name.to_string(), pso.clone());
        Ok(pso)
    }

    /// `ds4_gpu_rms_norm_plain_rows_tensor`, driven from here: the plain RMS
    /// norm `ds41_hc_mix` applies to the flattened HC residual.
    ///
    /// `x` is `rows` rows of `n` floats. The result is the reference's own bits,
    /// so a port's CPU or GPU form can be compared against it directly.
    pub fn rms_norm_plain(&self, x: &[f32], n: u32, rows: u32, eps: f32) -> Result<Vec<f32>> {
        let want = n as usize * rows as usize;
        if x.len() != want {
            bail!("rms norm: {} floats for {rows} rows of {n}", x.len());
        }
        let args = NormArgs::rows(n, rows, eps)?;
        let pso = self.pipeline("kernel_rms_norm_f32_4")?;
        let width = rms_norm_threads(n);
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!(
                "kernel_rms_norm_f32_4 caps at {max} threads and his host sends {width} for \
                 n={n}; a wider dispatch does not error, it silently does not run"
            );
        }

        let bytes = (want * 4) as u64;
        let xbuf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            bytes,
            MTLResourceOptions::StorageModeShared,
        );
        let out = self.out_buffer(bytes, MTLResourceOptions::StorageModeShared);

        let cb = self.command_buffer_at("rms_norm");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<NormArgs>() as u64,
            &args as *const NormArgs as *const _,
        );
        // Buffers 1, 2 and 3 are all `x` in his host: the plain form reads no
        // fused operand but the kernel still forms both pointers.
        for i in 1..=3 {
            enc.set_buffer(i, Some(&xbuf), 0);
        }
        enc.set_buffer(4, Some(&out), 0);
        enc.set_threadgroup_memory_length(0, 32 * 4);
        self.counted_dispatch(enc, MTLSize::new(rows as u64, 1, 1), MTLSize::new(width, 1, 1));
        enc.end_encoding();
        cb.commit();
        // Never return while command buffers are in flight: a Metal process cut
        // off mid-buffer has left this GPU degraded until reboot.
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the plain RMS norm command buffer failed");
        }

        let mut got = vec![0.0f32; want];
        unsafe {
            std::ptr::copy_nonoverlapping(out.contents() as *const f32, got.as_mut_ptr(), want);
        }
        Ok(got)
    }
}

/// `ds4_gpu_q8_0_matvec_args`, which `ds4_gpu_f16_matvec_args` is a typedef of.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MatvecArgs {
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne10: i32,
    pub ne11: i32,
    pub ne12: i32,
    pub nb10: u64,
    pub nb11: u64,
    pub nb12: u64,
    pub nb13: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub nr0: i32,
    pub r2: i16,
    pub r3: i16,
}

impl MatvecArgs {
    /// `ds4_gpu_make_f16_mv_args(in_dim, out_dim)`, then the single-token
    /// overrides `ds4_gpu_matmul_f16_tensor_impl` applies for `n_tok == 1`.
    pub fn f16(in_dim: u32, out_dim: u32, nr0: i32) -> Self {
        let row_bytes = in_dim as u64 * 2;
        Self {
            ne00: in_dim as i32,
            ne01: out_dim as i32,
            ne02: 1,
            nb00: 2,
            nb01: row_bytes,
            nb02: row_bytes * out_dim as u64,
            nb03: row_bytes * out_dim as u64,
            ne10: in_dim as i32,
            ne11: 1,
            ne12: 1,
            nb10: 4,
            nb11: in_dim as u64 * 4,
            nb12: in_dim as u64 * 4,
            nb13: in_dim as u64 * 4,
            ne0: out_dim as i32,
            ne1: 1,
            nr0,
            r2: 1,
            r3: 1,
        }
    }
}

/// `ds4_gpu_make_plain_mv_dispatch(in_dim, f32_weights = 0)` for a single token,
/// with the `n_tok == 1` adjustments from `ds4_gpu_matmul_f16_tensor_impl`.
///
/// Returns (function name, nsg, nr0, threadgroup bytes). The `out_dim == 512 ||
/// 1024` NR0=4 branch and `ds4_gpu_plain_mv_single_row` are both reproduced:
/// the first is a quality-mode exception, the second fires only on M5-class
/// hardware, so neither applies to the 24-wide HC mix on an M1. The override
/// env var is honoured so a run that sets it is not silently ignored.
pub fn plain_mv_dispatch_f16(in_dim: u32, out_dim: u32) -> (&'static str, i16, i32, u64) {
    if in_dim < 32 {
        return ("kernel_mul_mv_f16_f32_short", 1, 32, 0);
    }
    let nsg = (((in_dim as u64 + 127) / 128).min(8)) as i16;
    let use_4 = in_dim % 4 == 0;
    let name = if use_4 { "kernel_mul_mv_f16_f32_4" } else { "kernel_mul_mv_f16_f32" };
    let mut nr0: i32 = 2;
    let mut smem: u64 = 32 * 2 * 4;
    if (out_dim == 512 || out_dim == 1024) && in_dim >= 4096 {
        nr0 = 4;
        smem = 32 * 4 * 4;
    }
    // `DS4_METAL_PLAIN_MV_NR0` forces 1 or 2 on any device; otherwise one row
    // per simdgroup is an M5-only choice, which this box is not.
    if let Ok(v) = std::env::var("DS4_METAL_PLAIN_MV_NR0") {
        if v.trim() == "1" {
            nr0 = 1;
            smem = 32 * 4;
        }
    }
    (name, nsg, nr0, smem)
}

impl V41Bridge {
    /// A pipeline with the `nsg` function constant his `ds4_gpu_get_mul_mv_pipeline`
    /// sets: a `short` at index 600. Without it the kernel compiles against
    /// whatever default the constant declares and the reduction tree differs.
    fn mv_pipeline(&self, name: &str, nsg: i16) -> Result<ComputePipelineState> {
        let key = format!("{name}_nsg={nsg}");
        let mut cache = self.pipelines.lock().unwrap();
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let constants = metal::FunctionConstantValues::new();
        constants.set_constant_value_at_index(
            &nsg as *const i16 as *const _,
            metal::MTLDataType::Short,
            600,
        );
        let f = self
            .lib
            .get_function(name, Some(constants))
            .map_err(|e| anyhow!("{name} with nsg={nsg} resolves to no function: {e}"))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{name} with nsg={nsg} makes no pipeline: {e}"))?;
        cache.insert(key, pso.clone());
        Ok(pso)
    }

    /// `mv_pipeline` for gates that need to inspect one.
    ///
    /// This exists because the obvious alternative is a process abort: a
    /// function specialised on a constant cannot build a pipeline without it,
    /// and Metal raises an Objective-C assertion rather than returning an error,
    /// taking the whole test binary with it.
    /// Encode ONE plain matvec into an OPEN command buffer and return nothing.
    ///
    /// `matmul_plain` is allocate-commit-WAIT-copy on every call, so a test that
    /// compares two kernels through it measures two readbacks: round 14's q5_K
    /// against f32 came out 28.9 against 30.4 GB/s for exactly that reason. This
    /// is the same encode with the wait hoisted to the caller, so an arm can hold
    /// its own pipeline for a whole run.
    ///
    /// The caller owns the buffers and the command buffer; this returns the grid
    /// it used so the caller can assert the geometry it thinks it measured.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_plain_matvec_for_test(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        prebuilt_weight: Option<(&metal::Buffer, u64)>,
    ) -> Result<(u64, i16, i32)> {
        // A PREBUILT weight buffer skips `weight_buffer`, which COPIES the whole
        // slice for an unregistered one -- 46 MB a call in a test, which measured
        // 8x SLOWER than the waiting arm and nearly hid the effect under test.
        let (wbuf, w_off) = match prebuilt_weight {
            Some((b, o)) => (b.clone(), o),
            None => self.weight_buffer(weight),
        };
        // The two arms take DIFFERENT signatures -- the K-quant matvecs are
        // `(char*, float*, float*, uint, uint, uint, ulong[, uint])` and use
        // `NSG*NR0` rows a group, where the f32 one takes a `MatvecArgs` struct
        // and its own dispatch constants. Encoding one as the other is the
        // failure this seam exists to avoid, so each is written out.
        match kind {
            PlainWeight::Q5_K => {
                // The same constants `encode_matmul_qk` uses: NSG 2, NR0 2, and the
                // pipeline fetched from OUR library, which is where the fast algebra
                // lives. Copied rather than shared so this test seam cannot drift
                // from the served dispatch without the numbers moving visibly.
                const QK_NSG: u64 = 2;
                const QK_NR0: u64 = 2;
                let row_bytes = MoeExpertQuant::row_bytes(GgmlType::Q5_K, in_dim)?;
                let name = "laguna_q5_K_matvec_fast_f32";
                let width = 32 * QK_NSG;
                let pso = self.ours_pipeline(name)?;
                let enc = cb.new_compute_command_encoder();
                self.set_pipeline(enc, &pso);
                enc.set_buffer(0, Some(&wbuf), w_off);
                enc.set_buffer(1, Some(xbuf), 0);
                enc.set_buffer(2, Some(obuf), 0);
                for (i, v) in [in_dim, out_dim, 1u32].iter().enumerate() {
                    enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
                }
                enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
                enc.set_bytes(7, 4, &out_dim as *const u32 as *const _);
                let groups = (out_dim as u64 + QK_NSG * QK_NR0 - 1) / (QK_NSG * QK_NR0);
                self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(width, 1, 1));
                enc.end_encoding();
                Ok((groups, QK_NSG as i16, QK_NR0 as i32))
            }
            PlainWeight::F32 => {
                let (name, nsg, nr0, smem) = plain_mv_dispatch_f32(in_dim);
                let pso = self.mv_pipeline(name, nsg)?;
                let args = MatvecArgs::f32(in_dim, out_dim, nr0);
                let enc = cb.new_compute_command_encoder();
                self.set_pipeline(enc, &pso);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<MatvecArgs>() as u64,
                    &args as *const MatvecArgs as *const _,
                );
                enc.set_buffer(1, Some(&wbuf), w_off);
                enc.set_buffer(2, Some(xbuf), 0);
                enc.set_buffer(3, Some(obuf), 0);
                if smem > 0 {
                    enc.set_threadgroup_memory_length(0, smem);
                }
                let groups = (out_dim as u64 + nr0 as u64 - 1) / nr0 as u64;
                self.counted_dispatch(
                    enc,
                    MTLSize::new(groups, 1, 1),
                    MTLSize::new(32, nsg as u64, 1),
                );
                enc.end_encoding();
                Ok((groups, nsg, nr0))
            }
            other => bail!("encode_plain_matvec_for_test: {other:?} is not wired"),
        }
    }

    pub fn mv_pipeline_for_test(&self, name: &str, nsg: i16) -> Result<ComputePipelineState> {
        self.mv_pipeline(name, nsg)
    }

    /// `metal_graph_matmul_plain_tensor` for an F16 weight at `n_tok == 1`:
    /// `out[j] = sum_i w[j][i] * x[i]`, the form `ds41_matmul` takes for
    /// `hc_attn_fn` and every other F16 projection in the V4.1 graph.
    ///
    /// `weight_f16` is the tensor's raw little-endian F16 bytes, `out_dim` rows
    /// of `in_dim`, exactly as they sit in the file. His host wraps the mmap
    /// instead of copying, which changes nothing the kernel can see: it gets a
    /// buffer and an offset either way.
    /// `metal_graph_matmul_plain_tensor` for this weight type.
    pub fn matmul_f16(&self, weight_f16: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_f16_opt(weight_f16, in_dim, out_dim, x, false)
    }

    /// The same with `ds41_matmul`'s `round = true`: the BF16 round rides in
    /// the SAME command buffer instead of costing its own.
    pub fn matmul_f16_round(&self, weight_f16: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_f16_opt(weight_f16, in_dim, out_dim, x, true)
    }

    fn matmul_f16_opt(
        &self,
        weight_f16: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
        round: bool,
    ) -> Result<Vec<f32>> {
        if x.len() != in_dim as usize {
            bail!("f16 matvec: {} inputs for in_dim {in_dim}", x.len());
        }
        let want_bytes = in_dim as usize * out_dim as usize * 2;
        if weight_f16.len() != want_bytes {
            bail!(
                "f16 matvec: {} weight bytes for {out_dim} rows of {in_dim} (want {want_bytes})",
                weight_f16.len()
            );
        }
        let (name, nsg, nr0, smem) = plain_mv_dispatch_f16(in_dim, out_dim);
        let args = MatvecArgs::f16(in_dim, out_dim, nr0);
        let pso = self.mv_pipeline(name, nsg)?;
        let width = 32 * nsg as u64;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!(
                "{name} caps at {max} threads and his host sends {width} (32 x nsg {nsg}); \
                 a wider dispatch does not error, it does not run"
            );
        }

        let xbuf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_len = out_dim as usize;
        let obuf = self
            .device
            .new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);

        let cb = self.command_buffer_at("matvec_f16");
        self.encode_matvec_args(
            cb, &args, name, nsg, nr0, smem, weight_f16, out_dim, &xbuf, &obuf, round,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the F16 matvec command buffer failed");
        }

        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }
}

impl MatvecArgs {
    /// `ds4_gpu_make_q8_0_mv_args(in_dim, out_dim)`: the same struct with the
    /// Q8_0 block strides — 34 bytes a block of 32 (an f16 scale plus 32 i8).
    pub fn q8_0(in_dim: u32, out_dim: u32, nr0: i32) -> Result<Self> {
        if in_dim % 32 != 0 {
            // His host refuses this outright; the kernel walks whole blocks.
            bail!("q8_0 matvec: in_dim={in_dim} is not a multiple of 32");
        }
        let row_bytes = (in_dim as u64 / 32) * 34;
        Ok(Self {
            ne00: in_dim as i32,
            ne01: out_dim as i32,
            ne02: 1,
            nb00: 34,
            nb01: row_bytes,
            nb02: row_bytes * out_dim as u64,
            nb03: row_bytes * out_dim as u64,
            ne10: in_dim as i32,
            ne11: 1,
            ne12: 1,
            nb10: 4,
            nb11: in_dim as u64 * 4,
            nb12: in_dim as u64 * 4,
            nb13: in_dim as u64 * 4,
            ne0: out_dim as i32,
            ne1: 1,
            nr0,
            r2: 1,
            r3: 1,
        })
    }

    /// Bytes a Q8_0 weight of this shape occupies in the file.
    pub fn q8_0_bytes(in_dim: u32, out_dim: u32) -> u64 {
        (in_dim as u64 / 32) * 34 * out_dim as u64
    }
}

/// `ds4_gpu_make_q8_0_mv_dispatch()`, plus the one override
/// `ds4_gpu_matmul_q8_0_legacy_tensor` applies at `n_tok == 1`.
///
/// Returns (function name, nsg, nr0, threadgroup bytes). `DS4_METAL_Q8_MV_NSG`
/// is honoured because his host reads it; the default is 4 at `tp_world == 1`.
///
/// His decode path has an earlier branch on `kernel_mul_mm_q8_0_f32_nax_direct_rhs`,
/// gated on `ds4_gpu_mpp_available()`, which is `g_metal4_tensor_api_enabled &&
/// !g_quality_mode`. The tensor API is off pre-M5, so on this hardware that
/// branch cannot be taken and this is the path. On an M5 it WOULD be taken and
/// this would be the wrong dispatch — `q8_0_decode_takes_the_matvec_path` is
/// where that is recorded.
pub fn q8_0_mv_dispatch(out_dim: u32) -> (&'static str, i16, i32, u64) {
    let mut nsg: i16 = 4;
    if let Ok(v) = std::env::var("DS4_METAL_Q8_MV_NSG") {
        if let Ok(n) = v.trim().parse::<i16>() {
            if (1..=8).contains(&n) {
                nsg = n;
            }
        }
    }
    if out_dim > 65536 {
        nsg = 8;
    }
    ("kernel_mul_mv_q8_0_f32", nsg, 2, 32 * 2 * 4)
}

impl V41Bridge {

    /// `ffn_*_shexp`, `engram_kv`, the attention projections of 27 layers and
    /// the LM head, all Q6_K in V4.1-1017-UD-IQ1_S.
    pub fn matmul_q6_k(&self, w: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_qk_opt(w, in_dim, out_dim, x, GgmlType::Q6_K, false)
    }

    /// The same with the BF16 round in the same command buffer.
    pub fn matmul_q6_k_round(
        &self,
        w: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        self.matmul_qk_opt(w, in_dim, out_dim, x, GgmlType::Q6_K, true)
    }

    /// The attention projections of the other 13 layers, which UD-IQ1_S keeps at Q5_K.
    pub fn matmul_q5_k(&self, w: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_qk_opt(w, in_dim, out_dim, x, GgmlType::Q5_K, false)
    }

    /// The same with the BF16 round in the same command buffer.
    pub fn matmul_q5_k_round(
        &self,
        w: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        self.matmul_qk_opt(w, in_dim, out_dim, x, GgmlType::Q5_K, true)
    }

    /// The Laguna Q5_K/Q6_K dense matvecs, which V4.1 reuses unchanged.
    ///
    /// These take a different contract from the Q8_0 path above: three buffers
    /// and four loose scalars, rather than one `MatvecArgs` struct, because they
    /// are our own lifts and not ports of the reference's host. There is no
    /// `KernelSource` choice for them either -- the reference's library has no
    /// Q5_K or Q6_K matvec at all, so `ours` is the only source and asking would
    /// be theatre.
    ///
    /// Geometry is the arms' own: NSG=2 simdgroups of 32, nr0=2 rows each, so
    /// four rows per threadgroup of 64 threads.
    /// A block-diagonal K-quant projection in ONE command buffer.
    ///
    /// The K-quant stand-in for `attention_output_low_q8`: `groups` independent
    /// matvecs, group `g` mapping `x[g*group_dim..]` to `rank` outputs with the
    /// weight at `g * rank * row_bytes`. Encoding them separately was the single
    /// largest site in the per-token command-buffer census -- 320 a token, 17%,
    /// eight a layer where the fused path is one -- and the cost is the HOST
    /// BLOCK rather than the dispatch, so batching the eight into one command
    /// buffer buys what a fused kernel would without a new kernel or a new
    /// numeric risk. The arithmetic per group is unchanged, so the result is
    /// bit-identical to the loop it replaces, which the gate asserts.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_qk_grouped(
        &self,
        weight: &[u8],
        ty: GgmlType,
        groups: u32,
        group_dim: u32,
        rank: u32,
        x: &[f32],
        round: bool,
    ) -> Result<Vec<f32>> {
        let host_name = match ty {
            GgmlType::Q6_K => "laguna_q6_K_matmul_f32",
            GgmlType::Q5_K => "laguna_q5_K_matvec_f32",
            other => bail!("matmul_qk_grouped: {other:?} is not a K-quant matvec"),
        };
        if groups == 0 || rank == 0 {
            bail!("matmul_qk_grouped: groups={groups} rank={rank}");
        }
        if x.len() != (groups * group_dim) as usize {
            bail!(
                "matmul_qk_grouped: {} inputs for {groups} groups of {group_dim}",
                x.len()
            );
        }
        let row_bytes = MoeExpertQuant::row_bytes(ty, group_dim)?;
        let stride = rank as u64 * row_bytes;
        if (weight.len() as u64) < groups as u64 * stride {
            bail!(
                "matmul_qk_grouped: {} weight bytes, {groups} x {rank} x {row_bytes} needs {}",
                weight.len(),
                groups as u64 * stride
            );
        }

        let _ = host_name;
        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf =
            self.counted_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, shared);
        let out_len = (groups * rank) as usize;
        let obuf = self.out_buffer((out_len * 4) as u64, shared);

        let cb = self.command_buffer_at("attn_out_low");
        self.encode_matmul_qk_grouped(
            cb, weight, ty, groups, group_dim, rank, &xbuf, &obuf, round,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the grouped K-quant command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    fn matmul_qk_opt(
        &self,
        weight: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
        ty: GgmlType,
        round: bool,
    ) -> Result<Vec<f32>> {
        let mut label = match ty {
            GgmlType::Q6_K => "matvec_q6_K",
            GgmlType::Q5_K => "matvec_q5_K",
            other => bail!("matmul_qk: {other:?} is not one of the K-quant matvecs"),
        };
        if let Some(l) = self.site_override.lock().unwrap().as_ref() {
            label = l;
        }
        if x.len() != in_dim as usize {
            bail!("{label}: {} inputs for in_dim {in_dim}", x.len());
        }
        let row_bytes = MoeExpertQuant::row_bytes(ty, in_dim)?;
        let want = row_bytes * out_dim as u64;
        if weight.len() as u64 != want {
            bail!("{label}: {} weight bytes, want {want}", weight.len());
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf =
            self.counted_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, shared);
        let out_len = out_dim as usize;
        let obuf = self.out_buffer((out_len * 4) as u64, shared);

        let cb = self.command_buffer_at(label);
        self.encode_matmul_qk(cb, weight, in_dim, out_dim, ty, &xbuf, &obuf, round)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the {label} command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// The DISPATCH of a `MatvecArgs`-shaped matvec, with no command buffer of
    /// its own.
    ///
    /// F16, F32 and Q8_0 differ only in the dispatch tuple, the argument
    /// constructor and whether the threadgroup allocation is conditional, so
    /// they share one encoder. Their wrappers are its only one-dispatch callers,
    /// which is what keeps a chained caller from drifting away from them.
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec_args(
        &self,
        cb: &metal::CommandBufferRef,
        args: &MatvecArgs,
        name: &str,
        nsg: i16,
        nr0: i32,
        smem: u64,
        weight: &[u8],
        out_dim: u32,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
    ) -> Result<()> {
        self.encode_matvec_args_n(
            cb, args, name, nsg, nr0, smem, weight, out_dim, xbuf, obuf, round, 1,
        )
    }

    /// The same dispatch for N vectors, where the kernel has a token axis.
    ///
    /// `args` must already carry `ne11 = ne1 = N`; this only moves the grid's
    /// `y` and the trailing BF16 round's length. The two are separate on
    /// purpose: a caller that moved the grid without the args would compute
    /// token 0 N times, and one that moved the args without the grid would
    /// compute one token and leave the rest of the buffer untouched. Both are
    /// silent, so the pair is set together here and the caller passes N once.
    ///
    /// Gated for the F32 arm (which is also the BF16 arm, since BF16 widens on
    /// the host and dispatches F32) in `tests/v41_f32_matvec_token_axis.rs`.
    /// The F16 and Q8_0 arms share this entry point and are NOT gated for N > 1;
    /// `encode_matmul_plain_n` refuses them.
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec_args_n(
        &self,
        cb: &metal::CommandBufferRef,
        args: &MatvecArgs,
        name: &str,
        nsg: i16,
        nr0: i32,
        smem: u64,
        weight: &[u8],
        out_dim: u32,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
        n_tokens: u32,
    ) -> Result<()> {
        let pso = self.mv_pipeline(name, nsg)?;
        let width = 32 * nsg as u64;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("{name} caps at {max} threads and his host sends {width} (32 x nsg {nsg})");
        }
        let (wbuf, w_off) = self.weight_buffer(weight);
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<MatvecArgs>() as u64,
            args as *const MatvecArgs as *const _,
        );
        enc.set_buffer(1, Some(&wbuf), w_off);
        enc.set_buffer(2, Some(xbuf), 0);
        enc.set_buffer(3, Some(obuf), 0);
        if smem > 0 {
            enc.set_threadgroup_memory_length(0, smem);
        }
        let groups = (out_dim as u64 + nr0 as u64 - 1) / nr0 as u64;
        self.counted_dispatch(
            enc,
            MTLSize::new(groups, n_tokens as u64, 1),
            MTLSize::new(32, nsg as u64, 1),
        );
        enc.end_encoding();
        if round {
            self.encode_bf16(cb, obuf, out_dim as u64 * n_tokens as u64)?;
        }
        Ok(())
    }

    /// `ds41_matmul` for any plain weight type, encoded into an OPEN command
    /// buffer. The BF16 arm widens on the host first, which `bf16_widened`
    /// caches, so it costs no dispatch of its own.
    #[allow(clippy::too_many_arguments)]
    /// How many bytes a `kind` weight of this shape must be.
    ///
    /// One table rather than one expression per arm, so a chained caller and a
    /// single-dispatch caller cannot disagree about what a valid weight is.
    fn plain_weight_bytes(kind: PlainWeight, in_dim: u32, out_dim: u32) -> Result<u64> {
        let n = in_dim as u64 * out_dim as u64;
        Ok(match kind {
            // BF16 is widened to F32 on the host before the dispatch, but the
            // weight handed in is still two bytes a value.
            PlainWeight::F16 | PlainWeight::BF16 => n * 2,
            PlainWeight::F32 => n * 4,
            PlainWeight::Q8_0 => MatvecArgs::q8_0_bytes(in_dim, out_dim),
            PlainWeight::Q5_K => {
                MoeExpertQuant::row_bytes(GgmlType::Q5_K, in_dim)? * out_dim as u64
            }
            PlainWeight::Q6_K => {
                MoeExpertQuant::row_bytes(GgmlType::Q6_K, in_dim)? * out_dim as u64
            }
        })
    }

    fn encode_matmul_plain(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
    ) -> Result<()> {
        // The single-dispatch wrappers each check this before they encode, and
        // when the encoders were split out the check stayed behind with them --
        // which left every chained caller able to hand an undersized weight
        // straight to the GPU, where it is an out-of-bounds read rather than an
        // error. The check belongs with the dispatch, so it lives here and the
        // wrappers' own copies are now redundant rather than load-bearing.
        let want = Self::plain_weight_bytes(kind, in_dim, out_dim)?;
        if weight.len() as u64 != want {
            bail!(
                "{kind:?} matvec: {} weight bytes for {in_dim} x {out_dim}, want {want}",
                weight.len()
            );
        }
        match kind {
            PlainWeight::F16 => {
                let (name, nsg, nr0, smem) = plain_mv_dispatch_f16(in_dim, out_dim);
                let args = MatvecArgs::f16(in_dim, out_dim, nr0);
                self.encode_matvec_args(
                    cb, &args, name, nsg, nr0, smem, weight, out_dim, xbuf, obuf, round,
                )
            }
            PlainWeight::F32 => {
                let (name, nsg, nr0, smem) = plain_mv_dispatch_f32(in_dim);
                let args = MatvecArgs::f32(in_dim, out_dim, nr0);
                self.encode_matvec_args(
                    cb, &args, name, nsg, nr0, smem, weight, out_dim, xbuf, obuf, round,
                )
            }
            PlainWeight::Q8_0 => {
                let (name, nsg, nr0, smem) = q8_0_mv_dispatch(out_dim);
                let args = MatvecArgs::q8_0(in_dim, out_dim, nr0)?;
                self.encode_matvec_args(
                    cb, &args, name, nsg, nr0, smem, weight, out_dim, xbuf, obuf, round,
                )
            }
            PlainWeight::Q5_K => self
                .encode_matmul_qk(cb, weight, in_dim, out_dim, GgmlType::Q5_K, xbuf, obuf, round),
            PlainWeight::Q6_K => self
                .encode_matmul_qk(cb, weight, in_dim, out_dim, GgmlType::Q6_K, xbuf, obuf, round),
            PlainWeight::BF16 => {
                let widened = self.bf16_widened(weight, in_dim, out_dim)?;
                let (name, nsg, nr0, smem) = plain_mv_dispatch_f32(in_dim);
                let args = MatvecArgs::f32(in_dim, out_dim, nr0);
                self.encode_matvec_args(
                    cb, &args, name, nsg, nr0, smem, &widened, out_dim, xbuf, obuf, round,
                )
            }
        }
    }

    /// `encode_matmul_plain` for N token rows, where the arm supports it.
    ///
    /// Only the K-quant arms have a token axis (`encode_matmul_qk_n`); every
    /// other arm goes through `encode_matvec_args`, which launches `y = 1` and
    /// would silently compute token 0 N times. So N > 1 on those arms is
    /// REFUSED here rather than approximated -- a wrong-row result is far more
    /// expensive to notice than a bail.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_matmul_plain_n(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
        n_tokens: u32,
    ) -> Result<()> {
        let want = Self::plain_weight_bytes(kind, in_dim, out_dim)?;
        if weight.len() as u64 != want {
            bail!(
                "{kind:?} matvec: {} weight bytes for {in_dim} x {out_dim}, want {want}",
                weight.len()
            );
        }
        match kind {
            PlainWeight::Q5_K => self.encode_matmul_qk_n(
                cb, weight, in_dim, out_dim, GgmlType::Q5_K, xbuf, obuf, round, n_tokens,
            ),
            PlainWeight::Q6_K => self.encode_matmul_qk_n(
                cb, weight, in_dim, out_dim, GgmlType::Q6_K, xbuf, obuf, round, n_tokens,
            ),
            // F32 and BF16 share one kernel: BF16 widens on the host and then
            // dispatches the F32 matvec. Both are gated for N > 1 in
            // `tests/v41_f32_matvec_token_axis.rs`.
            PlainWeight::F32 | PlainWeight::BF16 => {
                let (name, nsg, nr0, smem) = plain_mv_dispatch_f32(in_dim);
                let mut args = MatvecArgs::f32(in_dim, out_dim, nr0);
                args.ne11 = n_tokens as i32;
                args.ne1 = n_tokens as i32;
                let widened;
                let w: &[u8] = if kind == PlainWeight::BF16 {
                    widened = self.bf16_widened(weight, in_dim, out_dim)?;
                    &widened
                } else {
                    weight
                };
                self.encode_matvec_args_n(
                    cb, &args, name, nsg, nr0, smem, w, out_dim, xbuf, obuf, round, n_tokens,
                )
            }
            // Q8_0: llama.cpp's mul_mv takes src1 columns on grid y (ne11/ne1),
            // the same launch the F32 arm widens. Gated for N > 1 in
            // `tests/v41_project_token_axis.rs` (the Coder export's attn_kv).
            PlainWeight::Q8_0 if n_tokens > 1 => {
                let (name, nsg, nr0, smem) = q8_0_mv_dispatch(out_dim);
                let mut args = MatvecArgs::q8_0(in_dim, out_dim, nr0)?;
                args.ne11 = n_tokens as i32;
                args.ne1 = n_tokens as i32;
                self.encode_matvec_args_n(
                    cb, &args, name, nsg, nr0, smem, weight, out_dim, xbuf, obuf, round, n_tokens,
                )
            }
            other if n_tokens == 1 => {
                self.encode_matmul_plain(cb, weight, other, in_dim, out_dim, xbuf, obuf, round)
            }
            other => bail!(
                "{other:?} matvec: {n_tokens} token rows requested, but only the K-quant, F32 \
                 and BF16 arms have a gated token axis; this arm still launches one vector"
            ),
        }
    }

    /// `ds41_bf16` on the MoE block and the HC expand after it, in ONE command
    /// buffer.
    ///
    /// The block itself is a host add -- `routed.out + shared` -- and the two
    /// GPU stages that follow it are adjacent with nothing but a tap between.
    /// Both outputs come back because the walk taps `moe_block` and carries
    /// `residual` into the next layer.
    ///
    /// DS4_V41_FUSED_MOE_TAIL=0 runs the two separately.
    #[allow(clippy::too_many_arguments)]
    pub fn round_then_expand(
        &self,
        block: &[f32],
        residual_hc: &[f32],
        split: &[f32],
        n_embd: u32,
        n_hc: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.round_then_expand_n(block, residual_hc, split, n_embd, n_hc, 1)
    }

    /// The MoE tail for N tokens in ONE submission.
    ///
    /// The four-slot batched walk currently calls the one-token form once per
    /// slot per layer, which is four command buffers a layer where four serial
    /// steps pay none (they take the chained arm). Measured, that is the whole
    /// of the batched walk's +320 buffers: `shexp` and `moe_tail` at 0 -> 160
    /// each, 160 = 4 slots x 40 layers.
    ///
    /// The inputs are token-major and CONTIGUOUS: `block` is `N * n_embd`,
    /// `residual_hc` is `N * n_hc * n_embd`, and `split` is `N * mix_hc` rows
    /// laid out end to end behind the fixed row-0 offsets the expand binding
    /// uses. That contiguity is what the per-token strides require and what no
    /// length check can verify -- see `encode_hc_expand_n`.
    ///
    /// `DS4_V41_FUSED_MOE_TAIL=0` still falls back to the split path, which is
    /// per token by construction and therefore not widened here.
    #[allow(clippy::too_many_arguments)]
    pub fn round_then_expand_n(
        &self,
        block: &[f32],
        residual_hc: &[f32],
        split: &[f32],
        n_embd: u32,
        n_hc: u32,
        n_tokens: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if n_tokens == 0 {
            bail!("moe tail: zero tokens");
        }
        let n_tok = n_tokens as usize;
        if std::env::var("DS4_V41_FUSED_MOE_TAIL").as_deref() == Ok("0") {
            if n_tokens != 1 {
                bail!(
                    "moe tail: DS4_V41_FUSED_MOE_TAIL=0 is the one-token split arm and cannot \
                     take {n_tokens} tokens; the split path is per token by construction"
                );
            }
            let mut b = block.to_vec();
            self.bf16_round(&mut b)?;
            let residual = self.hc_expand_split(&b, residual_hc, split, n_embd, n_hc, true)?;
            return Ok((b, residual));
        }
        let hc_values = (n_embd * n_hc) as usize;
        if block.len() != n_embd as usize * n_tok {
            bail!(
                "moe tail: {} block floats for {n_tokens} tokens of n_embd {n_embd}",
                block.len()
            );
        }
        if residual_hc.len() != hc_values * n_tok {
            bail!(
                "moe tail: {} residual floats for {n_tokens} tokens of {n_hc} x {n_embd}",
                residual_hc.len()
            );
        }
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        if split.len() != mix_hc * n_tok {
            bail!(
                "moe tail: {} split floats for {n_tokens} rows of {mix_hc}",
                split.len()
            );
        }
        if n_hc != 4 {
            bail!("moe tail: only the n_hc == 4 expand kernel is ported, not {n_hc}");
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let bbuf = mk(block);
        let rbuf = mk(residual_hc);
        let sbuf = mk(split);
        // `n_hc * n_embd * N` floats, NOT one token's worth. Left at `hc_values`
        // when the caller was widened, and the gate caught it: the block came
        // back bit-identical (20480 floats, 0 differ) while 61440 of 81920
        // residual floats differed, because the expand wrote N tokens' output
        // into a buffer sized for one and the readback ran off the end. A length
        // assert on the INPUTS could not see this -- the inputs were the right
        // size; the DESTINATION was not.
        let obuf = self.out_buffer(((hc_values * 4) as u64) * n_tokens as u64, shared);

        let cb = self.command_buffer_at("moe_tail");
        // The round is in place on the block, and the expand reads it after.
        self.encode_bf16(cb, &bbuf, (n_embd as u64) * n_tokens as u64)?;
        self.encode_hc_expand_n(cb, &bbuf, 0, &rbuf, &sbuf, &obuf, n_embd, n_hc, true, n_tokens)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused MoE tail command buffer failed");
        }
        let mut rounded = vec![0.0f32; n_embd as usize * n_tok];
        let mut residual = vec![0.0f32; hc_values * n_tok];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bbuf.contents() as *const f32,
                rounded.as_mut_ptr(),
                rounded.len(),
            );
            std::ptr::copy_nonoverlapping(
                obuf.contents() as *const f32,
                residual.as_mut_ptr(),
                residual.len(),
            );
        }
        Ok((rounded, residual))
    }

    /// The HC expand's DISPATCH, with no command buffer of its own.
    #[allow(clippy::too_many_arguments)]
    /// Encode `kernel_add2_f32`: `out[i] = a[i] + b[i]` over `n` floats.
    ///
    /// The reference's library has carried this since the start and nothing
    /// here used it, because every add this walk needed happened to have both
    /// summands on the host already. The after-MoE add did not need to: it was
    /// a host loop only because the routed and shared outputs had each just
    /// been read back, and once the MoE's own command buffer can hold the tail
    /// the add belongs in it.
    fn encode_add2(
        &self,
        cb: &metal::CommandBufferRef,
        a: &metal::Buffer,
        b: &metal::Buffer,
        out: &metal::Buffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            bail!("add2: zero-length add");
        }
        let pso = self.pipeline("kernel_add2_f32")?;
        let args: u32 = n;
        let width = pso.max_total_threads_per_threadgroup().min(256);
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(0, 4, &args as *const u32 as *const _);
        enc.set_buffer(1, Some(a), 0);
        enc.set_buffer(2, Some(b), 0);
        enc.set_buffer(3, Some(out), 0);
        // One thread a float, as the kernel's `i >= args.n` guard expects: it is
        // indexed by thread_position_in_grid, so the grid is rounded UP to whole
        // threadgroups and the guard drops the remainder. Rounding DOWN would
        // silently leave the tail of the vector unwritten.
        let groups = (n as u64 + width - 1) / width;
        self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(width, 1, 1));
        enc.end_encoding();
        Ok(())
    }

    fn encode_hc_expand(
        &self,
        cb: &metal::CommandBufferRef,
        bbuf: &metal::Buffer,
        rbuf: &metal::Buffer,
        sbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        n_embd: u32,
        n_hc: u32,
        round: bool,
    ) -> Result<()> {
        self.encode_hc_expand_n(cb, bbuf, 0, rbuf, sbuf, obuf, n_embd, n_hc, round, 1)
    }

    /// The same dispatch for N tokens.
    ///
    /// The kernel has always taken a token axis -- it computes
    /// `n_elem = n_embd * n_tokens` and indexes every input through
    /// `nb_*1`/`nb_*2` per-token strides (`dsv4_hc.metal:665-690`) -- and the
    /// host was only ever feeding it one row. Widening is THREE scalars and no
    /// stride change, because every stride in the table is already a row pitch:
    /// `n_tokens`, the element count that drives the grid, and the length of the
    /// trailing BF16 round.
    ///
    /// What the caller must guarantee, and what no length assert can check: the
    /// `sbuf` rows must be laid out CONTIGUOUSLY per token behind the fixed
    /// row-0 offsets this binding uses (`n_hc*4` for `post`, `2*n_hc*4` for
    /// `comb`). The row-0 pointer plus a per-token stride only spans if rows
    /// 0..N sit end to end. A wrongly ordered buffer runs happily and writes
    /// plausible floats, which is why
    /// `tests/v41_hc_expand_token_axis.rs` compares bits rather than lengths.
    #[allow(clippy::too_many_arguments)]
    fn encode_hc_expand_n(
        &self,
        cb: &metal::CommandBufferRef,
        bbuf: &metal::Buffer,
        bbuf_offset: u64,
        rbuf: &metal::Buffer,
        sbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        n_embd: u32,
        n_hc: u32,
        round: bool,
        n_tokens: u32,
    ) -> Result<()> {
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        let args = HcExpandArgs {
            n_embd: n_embd as i64,
            n_hc: n_hc as i64,
            n_tokens: n_tokens as i64,
            nb_block0: 4,
            nb_block1: n_embd as u64 * 4,
            nb_add0: 4,
            nb_add1: n_embd as u64 * 4,
            nb_res0: 4,
            nb_res1: n_embd as u64 * 4,
            nb_res2: n_hc as u64 * n_embd as u64 * 4,
            nb_post0: 4,
            nb_post1: mix_hc as u64 * 4,
            nb_comb0: 4,
            nb_comb1: n_hc as u64 * 4,
            nb_comb2: mix_hc as u64 * 4,
            nb0: 4,
            nb1: n_embd as u64 * 4,
            nb2: n_hc as u64 * n_embd as u64 * 4,
            has_add: 0,
            round_bf16: round as i32,
            round_block_in: 0,
        };
        let pso = self.pipeline("kernel_dsv4_hc_expand4")?;
        // n_hc == 4 reduces the element count to one lane's worth, per token.
        let n_elem = n_embd as u64 * n_tokens as u64;
        let nth = n_elem.min(256).max(1);
        let n_tg = (n_elem + nth - 1) / nth;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if nth > max {
            bail!("kernel_dsv4_hc_expand4 caps at {max} threads and his host sends {nth}");
        }
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<HcExpandArgs>() as u64,
            &args as *const HcExpandArgs as *const _,
        );
        enc.set_buffer(1, Some(bbuf), bbuf_offset);
        enc.set_buffer(2, Some(rbuf), 0);
        enc.set_buffer(3, Some(sbuf), n_hc as u64 * 4);
        enc.set_buffer(4, Some(sbuf), 2 * n_hc as u64 * 4);
        // Buffer 5 is the "add" operand, aliased to the block when
        // `has_add == 0` -- his host binds it rather than leaving it nil.
        enc.set_buffer(5, Some(bbuf), bbuf_offset);
        enc.set_buffer(6, Some(obuf), 0);
        self.counted_dispatch(enc, MTLSize::new(n_tg, 1, 1), MTLSize::new(nth, 1, 1));
        enc.end_encoding();
        Ok(())
    }

    /// `ds41_attention_project` and the ropes after it, in ONE command buffer.
    ///
    /// His own phase is five stages -- the `attn_q_a` matvec, its norm, the
    /// `attn_q_b` matvec, the `attn_kv` matvec, its norm -- and the walk then
    /// ropes `q` and `kv` and quantizes `kv`. Ours spent four command buffers on
    /// that; this is one, with eight dispatches:
    ///
    /// ```text
    ///   norm ──> q_a ──> qr_raw ──> norm ──> qr ──> q_b ──> q ──> rope
    ///        └─> kv  ──> kv_raw ──> norm ──> kv ──> rope ──> quantize
    /// ```
    ///
    /// The two branches read the same `norm` and nothing else in common, so they
    /// encode without a barrier between them; within each branch every stage
    /// depends on the one before, so each gets its own encoder.
    ///
    /// All three of `qr`, `q` and `kv` come back: `qr` is tapped and the indexer
    /// reads it, `q` feeds the attention, `kv` goes into the window. What stops
    /// round-tripping is `qr_raw` and `kv_raw`, and `qr` and `kv` no longer make
    /// two trips each.
    ///
    /// DS4_V41_FUSED_PROJECT=0 runs the four separately.
    #[allow(clippy::too_many_arguments)]
    /// The pre-attention `ds41_hc_mix` chain and `ds41_attention_project`, in
    /// ONE command buffer.
    ///
    /// `ds41_graph_before_attention` ends with the attention norm and
    /// `ds41_attention_project` begins by reading it, so the norm never needs
    /// to be on the host between them. It is still read back, because the
    /// compressor at the kv-source layers reads it too, but the submission in
    /// the middle goes away.
    ///
    /// `DS4_V41_PHASE_PROJECT=0` runs the two separately from the same binary.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_norm_then_project(
        &self,
        residual_hc: &[f32],
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        gates: &[f32],
        norm_weight: &[f32],
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
        window: Option<(&metal::Buffer, usize)>,
        capture: bool,
        // A command buffer the caller already has open, to encode the mix, the
        // projection and the window blit into instead of opening one here.
        // `Buffers::Passenger` costs no open; `Buffers::None` opens
        // `"attn_project"` as before. The buffer is NOT committed either way --
        // the caller chains the attention and the output behind it.
        cb_in: carry::Buffers<'_>,
    ) -> Result<HcProject> {
        if !phase_on(PHASE_PROJECT) || mix_kind != PlainWeight::F32 {
            // LOUD rather than silent. This arm produces no buffer for the
            // caller's chain, so the `window` copy a caller asked for is one it
            // never makes, and the batched entry does not ask for one unless this
            // arm provably cannot be taken. A carrier is different: this arm
            // encodes NOTHING, so the carrier is not touched, and handing it back
            // open is what lets the layer keep one submission for the stages that
            // do encode. Dropping it here would leak it, and committing it here
            // would commit a buffer this arm never wrote.
            if window.is_some() {
                bail!(
                    "mix+project: a kv window was handed in, but the project is \
                     unchained (PHASE_PROJECT off, or a {mix_kind:?} mix weight), and \
                     that arm encodes no window"
                );
            }
            let hand_back = match cb_in {
                carry::Buffers::Passenger(c) => Some(c.to_owned()),
                carry::Buffers::None => None,
            };
            let (split, norm) = self.hc_mix_then_norm(
                residual_hc,
                mix_weight,
                mix_kind,
                scale,
                base,
                gates,
                norm_weight,
                n_embd,
                n_hc,
                sinkhorn_iters,
                hc_eps,
                eps,
                false,
            )?;
            let (qr, q, kv) = self.attention_project_chain(
                &norm, q_a, q_a_kind, q_a_norm, q_b, q_b_kind, kv_w, kv_kind, kv_a_norm,
                n_embd, n_lora_q, n_head, head_dim, pos, compressed, eps, kv_format,
            )?;
            let shared = MTLResourceOptions::StorageModeShared;
            let qbuf = self.counted_buffer_with_data(
                q.as_ptr() as *const _, (q.len() * 4) as u64, shared,
            );
            let kvbuf = self.counted_buffer_with_data(
                kv.as_ptr() as *const _, (kv.len() * 4) as u64, shared,
            );
            let split_dev = self.counted_buffer_with_data(
                split.as_ptr() as *const _,
                (split.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            return Ok(HcProject {
                split,
                norm,
                qr,
                q: qbuf,
                kv: kvbuf,
                split_dev,
                cb: None,
                cb_open: hand_back,
            });
        }

        let hc_values = (n_hc * n_embd) as usize;
        if residual_hc.len() != hc_values {
            bail!("mix+project: {} residual floats for {n_hc} x {n_embd}", residual_hc.len());
        }
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        let q_dim = (n_head * head_dim) as usize;

        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf = self.counted_buffer_with_data(
            residual_hc.as_ptr() as *const _,
            (residual_hc.len() * 4) as u64,
            shared,
        );

        // The caller's buffer when it has one open, so the whole layer rides one
        // submission; `to_owned` retains the same underlying buffer the borrow
        // points at, so the copy handed back below is one object with it.
        let owned_cb = match cb_in {
            carry::Buffers::Passenger(c) => c.to_owned(),
            carry::Buffers::None => self.command_buffer_at("attn_project").to_owned(),
        };
        let cb: &metal::CommandBufferRef = &owned_cb;
        // `obuf` is the attention norm, and the projection reads it in place.
        let (splitbuf, obuf) = self.encode_hc_mix_norm(
            cb,
            &xbuf,
            residual_hc.len(),
            mix_weight,
            scale,
            base,
            gates,
            norm_weight,
            n_embd,
            n_hc,
            sinkhorn_iters,
            hc_eps,
            eps,
            false,
            None,
        )?;
        let (qrbuf, qbuf, kvbuf) = self.encode_attention_project(
            cb,
            &obuf,
            n_embd as usize,
            q_a,
            q_a_kind,
            q_a_norm,
            q_b,
            q_b_kind,
            kv_w,
            kv_kind,
            kv_a_norm,
            n_embd,
            n_lora_q,
            n_head,
            head_dim,
            pos,
            compressed,
            eps,
            kv_format,
        )?;
        if let Some((w, slot)) = window {
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(
                &kvbuf,
                0,
                w,
                (slot * head_dim as usize * 4) as u64,
                (head_dim as usize * 4) as u64,
            );
            blit.end_encoding();
        }
        if !capture {
            // NOT committed: the caller chains the attention and output chain
            // into this buffer and commits once.
            return Ok(HcProject {
                split: Vec::new(),
                norm: Vec::new(),
                qr: Vec::new(),
                q: qbuf,
                kv: kvbuf,
                split_dev: splitbuf.clone(),
                cb: Some(owned_cb),
                cb_open: None,
            });
        }
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the HC mix + attention-project command buffer failed");
        }
        let read = |buf: &metal::Buffer, n: usize| {
            let mut v = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(buf.contents() as *const f32, v.as_mut_ptr(), n);
            }
            v
        };
        Ok(HcProject {
            split: read(&splitbuf, mix_hc),
            norm: read(&obuf, n_embd as usize),
            qr: read(&qrbuf, n_lora_q as usize),
            q: qbuf,
            kv: kvbuf,
            split_dev: splitbuf.clone(),
            cb: None,
            cb_open: None,
        })
    }

    /// The mix+norm+project of N slots at ONE position, in ONE command buffer,
    /// with the three attention projections streamed once for all N rows
    /// (CRSI round 6, step 3). The capture form only: everything is committed,
    /// waited and read back, exactly as `hc_mix_norm_then_project` does with
    /// `capture = true` and no carrier, so each returned `HcProject` is what
    /// that call would have returned for its slot.
    ///
    /// Per slot the mix+norm is the same `encode_hc_mix_norm` dispatch; the N
    /// norms are blitted into one stacked buffer, `encode_attention_project_n`
    /// runs once, and each slot's `q` and `kv` rows are blitted out into
    /// buffers of their own (so every consumer downstream is unchanged), with
    /// the slot's `kv` row also blitted into its window.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_norm_then_project_batch(
        &self,
        residuals_hc: &[&[f32]],
        gates: &[&[f32]],
        windows: &[(&metal::Buffer, usize)],
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        norm_weight: &[f32],
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<Vec<HcProject>> {
        let n = residuals_hc.len();
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        let cb_owned = self.command_buffer_at("attn_project").to_owned();
        let cb: &metal::CommandBufferRef = &cb_owned;
        let (splits, norms, qrbuf, qs, kvs) = self.encode_hc_mix_norm_then_project_batch(
            cb, residuals_hc, gates, windows, mix_weight, mix_kind, scale, base, norm_weight, n_hc,
            sinkhorn_iters, hc_eps, q_a, q_a_kind, q_a_norm, q_b, q_b_kind, kv_w, kv_kind, kv_a_norm,
            n_embd, n_lora_q, n_head, head_dim, pos, compressed, eps, kv_format,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the batched HC mix + attention-project command buffer failed");
        }
        let read = |buf: &metal::Buffer, off: usize, len: usize| {
            let mut v = vec![0.0f32; len];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (buf.contents() as *const f32).add(off),
                    v.as_mut_ptr(),
                    len,
                );
            }
            v
        };
        let mut out = Vec::with_capacity(n);
        for (i, (q, kv)) in qs.into_iter().zip(kvs).enumerate() {
            out.push(HcProject {
                split: read(&splits[i], 0, mix_hc),
                norm: read(&norms[i], 0, n_embd as usize),
                qr: read(&qrbuf, i * n_lora_q as usize, n_lora_q as usize),
                q,
                kv,
                split_dev: splits[i].clone(),
                cb: None,
                cb_open: None,
            });
        }
        Ok(out)
    }

    /// The CHAINED form of [`Self::hc_mix_norm_then_project_batch`]
    /// (`DS4_V41_BATCH_PROJ=1`): the same encode, but the command buffer is
    /// handed back OPEN and nothing is read back, exactly as
    /// `hc_mix_norm_then_project` returns with `capture = false` and no
    /// carrier. Each returned `HcProject` has empty host vectors (the chained
    /// arm's contract) and `cb: None`; the caller gives the open buffer to the
    /// slot that would have opened `"attn_project"` itself.
    ///
    /// The projection weights are streamed ONCE for all N rows
    /// (`encode_attention_project_n`), on the grid-y token axis, whose per-row
    /// arithmetic is the single-row kernel's (gated 0 differ in
    /// `tests/v41_project_token_axis.rs` and on the model in round 6c).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_norm_then_project_batch_open(
        &self,
        residuals_hc: &[&[f32]],
        gates: &[&[f32]],
        windows: &[(&metal::Buffer, usize)],
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        norm_weight: &[f32],
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<(Vec<HcProject>, metal::CommandBuffer)> {
        let cb_owned = self.command_buffer_at("attn_project").to_owned();
        let cb: &metal::CommandBufferRef = &cb_owned;
        let (splits, _norms, _qrbuf, qs, kvs) = self.encode_hc_mix_norm_then_project_batch(
            cb, residuals_hc, gates, windows, mix_weight, mix_kind, scale, base, norm_weight, n_hc,
            sinkhorn_iters, hc_eps, q_a, q_a_kind, q_a_norm, q_b, q_b_kind, kv_w, kv_kind, kv_a_norm,
            n_embd, n_lora_q, n_head, head_dim, pos, compressed, eps, kv_format,
        )?;
        let out = qs
            .into_iter()
            .zip(kvs)
            .zip(splits)
            .map(|((q, kv), split_dev)| HcProject {
                split: Vec::new(),
                norm: Vec::new(),
                qr: Vec::new(),
                q,
                kv,
                split_dev,
                cb: None,
                cb_open: None,
            })
            .collect();
        Ok((out, cb_owned))
    }

    /// The encode both batched mix+project entries share: per slot the
    /// mix+norm, the N norms stacked, ONE `encode_attention_project_n`, and
    /// each slot's `q`/`kv` row blitted into a buffer of its own and its `kv`
    /// row into its window. Returns (splits, norms, stacked qr, qs, kvs).
    #[allow(clippy::too_many_arguments)]
    fn encode_hc_mix_norm_then_project_batch(
        &self,
        cb: &metal::CommandBufferRef,
        residuals_hc: &[&[f32]],
        gates: &[&[f32]],
        windows: &[(&metal::Buffer, usize)],
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        norm_weight: &[f32],
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<(Vec<metal::Buffer>, Vec<metal::Buffer>, metal::Buffer, Vec<metal::Buffer>, Vec<metal::Buffer>)> {
        let n = residuals_hc.len();
        if n == 0 || gates.len() != n || windows.len() != n {
            bail!(
                "mix+project batch: {n} residuals, {} gates, {} windows",
                gates.len(),
                windows.len()
            );
        }
        if !phase_on(PHASE_PROJECT) || mix_kind != PlainWeight::F32 {
            bail!("mix+project batch: the project is unchained here ({mix_kind:?} mix weight or PHASE_PROJECT off)");
        }
        let hc_values = (n_hc * n_embd) as usize;
        let q_dim = (n_head * head_dim) as usize;
        let shared = MTLResourceOptions::StorageModeShared;

        let row = n_embd as u64 * 4;
        let stacked = self.out_buffer(row * n as u64, shared);
        let mut splits = Vec::with_capacity(n);
        let mut norms = Vec::with_capacity(n);
        for i in 0..n {
            if residuals_hc[i].len() != hc_values {
                bail!("mix+project batch: slot {i} has {} residual floats", residuals_hc[i].len());
            }
            let xbuf = self.counted_buffer_with_data(
                residuals_hc[i].as_ptr() as *const _,
                (hc_values * 4) as u64,
                shared,
            );
            let (splitbuf, obuf) = self.encode_hc_mix_norm(
                cb, &xbuf, hc_values, mix_weight, scale, base, gates[i], norm_weight, n_embd,
                n_hc, sinkhorn_iters, hc_eps, eps, false, None,
            )?;
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&obuf, 0, &stacked, i as u64 * row, row);
            blit.end_encoding();
            splits.push(splitbuf);
            norms.push(obuf);
        }
        let (qrbuf, qbuf, kvbuf) = self.encode_attention_project_n(
            cb, &stacked, n as u32, q_a, q_a_kind, q_a_norm, q_b, q_b_kind, kv_w, kv_kind,
            kv_a_norm, n_embd, n_lora_q, n_head, head_dim, pos, compressed, eps, kv_format,
        )?;
        let (q_bytes, kv_bytes) = ((q_dim * 4) as u64, (head_dim as usize * 4) as u64);
        let mut qs = Vec::with_capacity(n);
        let mut kvs = Vec::with_capacity(n);
        let blit = cb.new_blit_command_encoder();
        for i in 0..n {
            let q = self.out_buffer(q_bytes, shared);
            let kv = self.out_buffer(kv_bytes, shared);
            blit.copy_from_buffer(&qbuf, i as u64 * q_bytes, &q, 0, q_bytes);
            blit.copy_from_buffer(&kvbuf, i as u64 * kv_bytes, &kv, 0, kv_bytes);
            let (w, slot) = windows[i];
            blit.copy_from_buffer(&kvbuf, i as u64 * kv_bytes, w, (slot as u64) * kv_bytes, kv_bytes);
            qs.push(q);
            kvs.push(kv);
        }
        blit.end_encoding();
        Ok((splits, norms, qrbuf, qs, kvs))
    }

    /// The attention output, the HC expand + mix + norm after it, and the
    /// router logits, for N slots at ONE position in ONE command buffer (CRSI
    /// round 7). The host-readback arm only, matching what the per-slot walk
    /// does by default (`PHASE_ATTN_OUT` off): per slot it is
    /// `attention_output_chain` then `expand_then_mix_norm` then
    /// `matmul_plain(gate_inp)`, three submissions; here it is one, with
    /// `attn_output_b` and the router matvec on their N-row forms.
    ///
    /// Returns per slot `(low, block, after_attn, ffn_split, ffn_norm, logits)`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_output_mix_batch(
        &self,
        heads: &[Vec<f32>],
        head_dim: u32,
        n_head: u32,
        pos: u32,
        compressed: bool,
        low: AttnOutLow<'_>,
        b_weight: &[u8],
        b_kind: PlainWeight,
        b_in: u32,
        b_out: u32,
        residuals_hc: &[&[f32]],
        attn_splits: &[&[f32]],
        split_devs: &[&metal::Buffer],
        mix_weight: &[u8],
        scale: &[f32],
        base: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        norm_eps: f32,
        gate_inp: &[u8],
        gate_kind: PlainWeight,
        n_expert: u32,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>> {
        let n = heads.len();
        if n == 0 || residuals_hc.len() != n || attn_splits.len() != n || split_devs.len() != n {
            bail!("attn out + mix batch: slot counts disagree ({n} heads)");
        }
        if n_hc != 4 || b_out != n_embd {
            bail!("attn out + mix batch: n_hc={n_hc}, b_out={b_out}, n_embd={n_embd}");
        }
        let hc_values = (n_hc * n_embd) as usize;
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let cb_owned = self.command_buffer_at("attn_out_chain").to_owned();
        let cb: &metal::CommandBufferRef = &cb_owned;

        // Stage one per slot: inverse rope and the low projection, exactly the
        // first two stages of `encode_attention_output`.
        let mut lbufs = Vec::with_capacity(n);
        let mut low_len = 0usize;
        for i in 0..n {
            let heads_len = heads[i].len();
            let args = Self::rope_args(heads_len, head_dim, n_head, pos, compressed, true)?;
            let hbuf = mk(&heads[i]);
            low_len = match low {
                AttnOutLow::FusedQ8 { rank, n_groups, .. } => (n_groups * rank) as usize,
                AttnOutLow::Grouped { groups, rank, .. } => (groups * rank) as usize,
            };
            if low_len != b_in as usize {
                bail!("attn out + mix batch: the low projection makes {low_len}, not {b_in}");
            }
            let lbuf = self.out_buffer((low_len * 4) as u64, shared);
            self.encode_rope(cb, &hbuf, &args, n_head)?;
            match low {
                AttnOutLow::FusedQ8 { weight, group_dim, rank, n_groups } => self
                    .encode_attn_out_low_q8(cb, weight, group_dim, rank, n_groups, &hbuf, &lbuf, true)?,
                AttnOutLow::Grouped { weight, ty, groups, group_dim, rank } => self
                    .encode_matmul_qk_grouped(cb, weight, ty, groups, group_dim, rank, &hbuf, &lbuf, true)?,
            }
            lbufs.push(lbuf);
        }
        // Stage two once: attn_output_b over the N stacked low rows.
        let low_row = (low_len * 4) as u64;
        let stacked_low = self.out_buffer(low_row * n as u64, shared);
        let blit = cb.new_blit_command_encoder();
        for (i, l) in lbufs.iter().enumerate() {
            blit.copy_from_buffer(l, 0, &stacked_low, i as u64 * low_row, low_row);
        }
        blit.end_encoding();
        let blk_row = n_embd as u64 * 4;
        let stacked_block = self.out_buffer(blk_row * n as u64, shared);
        self.encode_matmul_plain_n(
            cb, b_weight, b_kind, b_in, b_out, &stacked_low, &stacked_block, true, n as u32,
        )?;
        // Stage three per slot: the HC expand and mix+norm, as `expand_then_mix_norm`'s
        // fused arm encodes them, reading the slot's block row out of the stack.
        let mut afters = Vec::with_capacity(n);
        let mut splitbufs = Vec::with_capacity(n);
        let stacked_norm = self.out_buffer(blk_row * n as u64, shared);
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            let bblk = self.out_buffer(blk_row, shared);
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&stacked_block, i as u64 * blk_row, &bblk, 0, blk_row);
            blit.end_encoding();
            if residuals_hc[i].len() != hc_values {
                bail!("attn out + mix batch: slot {i} has {} residual floats", residuals_hc[i].len());
            }
            let rbuf = mk(residuals_hc[i]);
            let expanded = self.out_buffer((hc_values * 4) as u64, shared);
            self.encode_hc_expand(cb, &bblk, &rbuf, split_devs[i], &expanded, n_embd, n_hc, true)?;
            let (splitbuf, obuf) = self.encode_hc_mix_norm(
                cb, &expanded, hc_values, mix_weight, scale, base, attn_splits[i], norm_weight,
                n_embd, n_hc, sinkhorn_iters, hc_eps, norm_eps, true, Some(split_devs[i]),
            )?;
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&obuf, 0, &stacked_norm, i as u64 * blk_row, blk_row);
            blit.end_encoding();
            afters.push(expanded);
            splitbufs.push(splitbuf);
            blocks.push(bblk);
        }
        // Stage four once: the router logits over the N ffn_norm rows.
        let logit_row = n_expert as u64 * 4;
        let stacked_logits = self.out_buffer(logit_row * n as u64, shared);
        self.encode_matmul_plain_n(
            cb, gate_inp, gate_kind, n_embd, n_expert, &stacked_norm, &stacked_logits, false,
            n as u32,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the batched attention-output + mix + router command buffer failed");
        }
        let read = |buf: &metal::Buffer, off: usize, len: usize| {
            let mut v = vec![0.0f32; len];
            unsafe {
                std::ptr::copy_nonoverlapping((buf.contents() as *const f32).add(off), v.as_mut_ptr(), len);
            }
            v
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push((
                read(&lbufs[i], 0, low_len),
                read(&blocks[i], 0, n_embd as usize),
                read(&afters[i], 0, hc_values),
                read(&splitbufs[i], 0, mix_hc),
                read(&stacked_norm, i * n_embd as usize, n_embd as usize),
                read(&stacked_logits, i * n_expert as usize, n_expert as usize),
            ));
        }
        Ok(out)
    }

    /// Encode `ds41_attention_project`'s two branches and the ropes after them
    /// into `cb`, reading `nbuf` on the device.
    ///
    /// Extracted so the norm can be the buffer the HC mix just wrote.
    /// `attention_project_chain` is its only single-dispatch caller and
    /// `hc_mix_norm_then_project` chains it behind the mix, so the Q and KV
    /// shape checks exist once.
    ///
    /// The two branches read only `nbuf` and nothing of each other's, so they
    /// encode without a barrier between them; each stage within a branch opens
    /// its own encoder, which is what orders it against the one before.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_project(
        &self,
        cb: &metal::CommandBufferRef,
        nbuf: &metal::Buffer,
        norm_len: usize,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<(metal::Buffer, metal::Buffer, metal::Buffer)> {
        let q_dim = n_head * head_dim;
        if norm_len != n_embd as usize {
            bail!("attention project: {norm_len} inputs for n_embd {n_embd}");
        }
        if q_a_norm.len() != n_lora_q as usize {
            bail!("attention project: {} q_a norm weights for {n_lora_q}", q_a_norm.len());
        }
        if kv_a_norm.len() != head_dim as usize {
            bail!("attention project: {} kv norm weights for {head_dim}", kv_a_norm.len());
        }
        let q_args = Self::rope_args(q_dim as usize, head_dim, n_head, pos, compressed, false)?;
        let kv_args = Self::rope_args(head_dim as usize, head_dim, 1, pos, compressed, false)?;
        Self::check_quantize(head_dim as usize, head_dim, 1, kv_format)?;

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let qanbuf = mk(q_a_norm);
        let kvnbuf = mk(kv_a_norm);
        let alloc = |n: u32| self.out_buffer((n as usize * 4) as u64, shared);
        // The two that stop existing on the host.
        let qr_raw = alloc(n_lora_q);
        let kv_raw = alloc(head_dim);
        let qrbuf = alloc(n_lora_q);
        let qbuf = alloc(q_dim);
        let kvbuf = alloc(head_dim);

        // The Q branch.
        self.encode_matmul_plain(cb, q_a, q_a_kind, n_embd, n_lora_q, nbuf, &qr_raw, true)?;
        self.encode_rms_norm_mul(cb, &qr_raw, &qanbuf, &qrbuf, n_lora_q, eps, true)?;
        self.encode_matmul_plain(cb, q_b, q_b_kind, n_lora_q, q_dim, &qrbuf, &qbuf, true)?;
        self.encode_rope(cb, &qbuf, &q_args, n_head)?;
        // The KV branch, which reads only `norm`.
        self.encode_matmul_plain(cb, kv_w, kv_kind, n_embd, head_dim, nbuf, &kv_raw, true)?;
        self.encode_rms_norm_mul(cb, &kv_raw, &kvnbuf, &kvbuf, head_dim, eps, true)?;
        self.encode_rope(cb, &kvbuf, &kv_args, 1)?;
        self.encode_quantize(cb, &kvbuf, head_dim, 1, kv_format)?;
        Ok((qrbuf, qbuf, kvbuf))
    }

    /// `encode_attention_project` for `n_tokens` rows at ONE position (CRSI
    /// round 6): each weight is streamed once for all rows instead of once a
    /// slot. `nbuf` holds the rows' attention norms contiguously; the three
    /// returned buffers hold `qr`, `q` and `kv` row-major in the same order.
    ///
    /// Every row sits at the same `pos`, so the ropes are the single-row ropes
    /// over `n_tokens` times the heads, and the KV quantize is `n_tokens` rows.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_project_n(
        &self,
        cb: &metal::CommandBufferRef,
        nbuf: &metal::Buffer,
        n_tokens: u32,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<(metal::Buffer, metal::Buffer, metal::Buffer)> {
        if n_tokens == 0 {
            bail!("attention project: zero token rows");
        }
        let n = n_tokens;
        let q_dim = n_head * head_dim;
        if q_a_norm.len() != n_lora_q as usize {
            bail!("attention project: {} q_a norm weights for {n_lora_q}", q_a_norm.len());
        }
        if kv_a_norm.len() != head_dim as usize {
            bail!("attention project: {} kv norm weights for {head_dim}", kv_a_norm.len());
        }
        let q_args =
            Self::rope_args((q_dim * n) as usize, head_dim, n_head * n, pos, compressed, false)?;
        let kv_args = Self::rope_args((head_dim * n) as usize, head_dim, n, pos, compressed, false)?;
        Self::check_quantize((head_dim * n) as usize, head_dim, n, kv_format)?;

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let qanbuf = mk(q_a_norm);
        let kvnbuf = mk(kv_a_norm);
        let alloc = |len: u32| self.out_buffer((len as usize * n as usize * 4) as u64, shared);
        let qr_raw = alloc(n_lora_q);
        let kv_raw = alloc(head_dim);
        let qrbuf = alloc(n_lora_q);
        let qbuf = alloc(q_dim);
        let kvbuf = alloc(head_dim);

        self.encode_matmul_plain_n(cb, q_a, q_a_kind, n_embd, n_lora_q, nbuf, &qr_raw, true, n)?;
        self.encode_rms_norm_mul_rows(cb, &qr_raw, &qanbuf, &qrbuf, n_lora_q, n, eps, true)?;
        self.encode_matmul_plain_n(cb, q_b, q_b_kind, n_lora_q, q_dim, &qrbuf, &qbuf, true, n)?;
        self.encode_rope(cb, &qbuf, &q_args, n_head * n)?;
        self.encode_matmul_plain_n(cb, kv_w, kv_kind, n_embd, head_dim, nbuf, &kv_raw, true, n)?;
        self.encode_rms_norm_mul_rows(cb, &kv_raw, &kvnbuf, &kvbuf, head_dim, n, eps, true)?;
        self.encode_rope(cb, &kvbuf, &kv_args, n)?;
        self.encode_quantize(cb, &kvbuf, head_dim, n, kv_format)?;
        Ok((qrbuf, qbuf, kvbuf))
    }

    /// Host form of [`Self::encode_attention_project_n`]: `norms` is
    /// `n_tokens` rows of `n_embd`; returns `(qr, q, kv)` row-major. One
    /// submission. Exists so the token axis can be gated against
    /// `attention_project_chain` row by row without a model.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_project_n(
        &self,
        norms: &[f32],
        n_tokens: u32,
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if norms.len() != (n_embd * n_tokens) as usize {
            bail!("attention project: {} norm floats for {n_tokens} x {n_embd}", norms.len());
        }
        let nbuf = self.counted_buffer_with_data(
            norms.as_ptr() as *const _,
            (norms.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let cb = self.command_buffer_at("attn_project_n");
        let (qrbuf, qbuf, kvbuf) = self.encode_attention_project_n(
            cb, &nbuf, n_tokens, q_a, q_a_kind, q_a_norm, q_b, q_b_kind, kv_w, kv_kind,
            kv_a_norm, n_embd, n_lora_q, n_head, head_dim, pos, compressed, eps, kv_format,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the N-row attention-project command buffer failed");
        }
        let read = |buf: &metal::Buffer, len: usize| {
            let mut v = vec![0.0f32; len];
            unsafe {
                std::ptr::copy_nonoverlapping(buf.contents() as *const f32, v.as_mut_ptr(), len);
            }
            v
        };
        let n = n_tokens as usize;
        Ok((
            read(&qrbuf, n_lora_q as usize * n),
            read(&qbuf, (n_head * head_dim) as usize * n),
            read(&kvbuf, head_dim as usize * n),
        ))
    }

    pub fn attention_project_chain(
        &self,
        norm: &[f32],
        q_a: &[u8],
        q_a_kind: PlainWeight,
        q_a_norm: &[f32],
        q_b: &[u8],
        q_b_kind: PlainWeight,
        kv_w: &[u8],
        kv_kind: PlainWeight,
        kv_a_norm: &[f32],
        n_embd: u32,
        n_lora_q: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
        compressed: bool,
        eps: f32,
        kv_format: u32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let q_dim = n_head * head_dim;
        if std::env::var("DS4_V41_FUSED_PROJECT").as_deref() == Ok("0") {
            let qr = self.matmul_then_norm(q_a, q_a_kind, n_embd, n_lora_q, norm, q_a_norm, eps)?;
            let mut q = self.matmul_plain_round(q_b, q_b_kind, n_lora_q, q_dim, &qr)?;
            let mut kv =
                self.matmul_then_norm(kv_w, kv_kind, n_embd, head_dim, norm, kv_a_norm, eps)?;
            self.rope_pair_then_quantize(
                &mut q,
                head_dim,
                n_head,
                None,
                &mut kv,
                head_dim,
                1,
                Some(kv_format),
                pos,
                compressed,
                false,
            )?;
            return Ok((qr, q, kv));
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let nbuf = self.counted_buffer_with_data(
            norm.as_ptr() as *const _,
            (norm.len() * 4) as u64,
            shared,
        );
        let cb = self.command_buffer_at("attn_project");
        let (qrbuf, qbuf, kvbuf) = self.encode_attention_project(
            cb, &nbuf, norm.len(), q_a, q_a_kind, q_a_norm, q_b, q_b_kind, kv_w, kv_kind,
            kv_a_norm, n_embd, n_lora_q, n_head, head_dim, pos, compressed, eps, kv_format,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused attention-projection command buffer failed");
        }
        let mut qr = vec![0.0f32; n_lora_q as usize];
        let mut q = vec![0.0f32; q_dim as usize];
        let mut kv = vec![0.0f32; head_dim as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(qrbuf.contents() as *const f32, qr.as_mut_ptr(), qr.len());
            std::ptr::copy_nonoverlapping(qbuf.contents() as *const f32, q.as_mut_ptr(), q.len());
            std::ptr::copy_nonoverlapping(kvbuf.contents() as *const f32, kv.as_mut_ptr(), kv.len());
        }
        Ok((qr, q, kv))
    }

    /// The weighted RMS norm's DISPATCH (`kernel_rms_norm_mul_f32_4`), with no
    /// command buffer of its own.
    ///
    /// This dispatch had been written out four times -- once in
    /// `rms_norm_weight_bf16` and once in each chain that ends with a norm --
    /// and four copies of a dispatch is four places for a threadgroup
    /// allocation or a buffer index to drift apart. One encoder, four callers.
    ///
    /// Buffer 3 is the input again, as in his host: `F == 2` never reads the
    /// second fused operand but the kernel still forms its pointer.
    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_mul(
        &self,
        cb: &metal::CommandBufferRef,
        inbuf: &metal::Buffer,
        wbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        n: u32,
        eps: f32,
        round: bool,
    ) -> Result<()> {
        self.encode_rms_norm_mul_rows(cb, inbuf, wbuf, obuf, n, 1, eps, round)
    }

    /// `encode_rms_norm_mul` over `rows` contiguous rows of `n`, one
    /// threadgroup a row, the weight broadcast to every row (`nef1[1] = 1`).
    /// Gated against `rows` single-row calls in
    /// `tests/v41_project_token_axis.rs`.
    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_mul_rows(
        &self,
        cb: &metal::CommandBufferRef,
        inbuf: &metal::Buffer,
        wbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        n: u32,
        rows: u32,
        eps: f32,
        round: bool,
    ) -> Result<()> {
        let args = NormArgs::rows(n, rows, eps)?;
        let pso = self.pipeline("kernel_rms_norm_mul_f32_4")?;
        let width = rms_norm_threads(n);
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("kernel_rms_norm_mul_f32_4 caps at {max} and his host sends {width}");
        }
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<NormArgs>() as u64,
            &args as *const NormArgs as *const _,
        );
        enc.set_buffer(1, Some(inbuf), 0);
        enc.set_buffer(2, Some(wbuf), 0);
        enc.set_buffer(3, Some(inbuf), 0);
        enc.set_buffer(4, Some(obuf), 0);
        enc.set_threadgroup_memory_length(0, 32 * 4);
        self.counted_dispatch(enc, MTLSize::new(rows as u64, 1, 1), MTLSize::new(width, 1, 1));
        enc.end_encoding();
        if round {
            self.encode_bf16(cb, obuf, n as u64 * rows as u64)?;
        }
        Ok(())
    }

    /// The K-quant matvec's DISPATCH, with no command buffer of its own.
    ///
    /// Extracted from `matmul_qk_opt` so a caller that already has an open
    /// command buffer can chain onto it: at the measured ~0.28 ms floor for a
    /// submit-and-block, the 244 Q5_K and Q6_K matvecs a token carry about 68 ms
    /// of pure round trip, and a chained caller pays it once for the group.
    /// `matmul_qk_opt` is the one-dispatch caller, so the two cannot drift.
    #[allow(clippy::too_many_arguments)]
    fn encode_matmul_qk(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        in_dim: u32,
        out_dim: u32,
        ty: GgmlType,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
    ) -> Result<()> {
        self.encode_matmul_qk_n(cb, weight, in_dim, out_dim, ty, xbuf, obuf, round, 1)
    }

    /// The K-quant matvec for N vectors, in one dispatch.
    ///
    /// Both arms have always had a token axis and neither was ever given more
    /// than one:
    ///
    /// ```text
    ///   ds4_laguna_q5_K_matvec_fast_f32   n_tokens (buf 5); early-outs on
    ///                                     tgpig.y >= n_tokens; reads
    ///                                     p1 + (tgpig.y*(out_dim/rank)+group)*in_dim
    ///   laguna_q6_K_matmul_f32            n_tokens (buf 5); early-outs on
    ///                                     tgpig.y >= n_tokens; reads
    ///                                     p1 + token*in_dim, writes
    ///                                     p2[token*out_dim + row]
    /// ```
    ///
    /// **The two token layouts are NOT the same and that is load-bearing.** Q5_K
    /// offsets its input by `(token * (out_dim/rank) + group) * in_dim`, so with
    /// `rank < out_dim` the rows of one token are interleaved by group and the
    /// token pitch is `out_dim/rank * in_dim`. Q6_K has no group term at all and
    /// cannot express that case. Every caller in this model passes
    /// `rank == out_dim`, where the two coincide on a contiguous token-major
    /// input, and that is the only case this widening is valid for.
    ///
    /// `obuf` must hold `out_dim * n_tokens` floats; the kernels write
    /// `p2[token*out_dim + row]`, so token rows are contiguous.
    ///
    /// Gated bit-for-bit against N single-vector dispatches, with a
    /// vector-0-only control, in `tests/v41_q5k_matvec_token_axis.rs`.
    #[allow(clippy::too_many_arguments)]
    fn encode_matmul_qk_n(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        in_dim: u32,
        out_dim: u32,
        ty: GgmlType,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
        n_tokens: u32,
    ) -> Result<()> {
        // Q5_K uses the fast algebra (hoisted min term, scale after the q*y
        // sum): same layout and same row mapping, 1.5x on the kernel in
        // tests/v41_q5k_microbench.rs, and byte-identical text on the pinned
        // protocol. `rank = out_dim` means one group, so the grouped kernel's
        // group offset is zero.
        // Row 199: the grid-y token axis re-streams the weight once per token.
        // `DS4_V41_Q5K_TOK=1` takes the token-looped twin for N > 1, which loads
        // each block once for up to four tokens (CRSI round 6; opt-in until the
        // served A/B is measured).
        let tok_loop = matches!(ty, GgmlType::Q5_K)
            && n_tokens > 1
            && std::env::var("DS4_V41_Q5K_TOK").as_deref() == Ok("1");
        const Q5K_TOK: u64 = 4;
        let host_name = match ty {
            GgmlType::Q6_K => "laguna_q6_K_matmul_f32",
            GgmlType::Q5_K if tok_loop && round => "laguna_q5_K_matvec_fast_tok_r_f32",
            GgmlType::Q5_K if tok_loop => "laguna_q5_K_matvec_fast_tok_f32",
            GgmlType::Q5_K if round => "laguna_q5_K_matvec_fast_r_f32",
            GgmlType::Q5_K => "laguna_q5_K_matvec_fast_f32",
            other => bail!("encode_matmul_qk: {other:?} is not a K-quant matvec"),
        };
        let row_bytes = MoeExpertQuant::row_bytes(ty, in_dim)?;
        let pso = self.ours_pipeline(host_name)?;
        const NSG: u64 = 2;
        const NR0: u64 = 2;
        let width = 32 * NSG;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("{host_name} caps at {max} threads and this dispatch sends {width}");
        }
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        let (wbuf, w_off) = self.weight_buffer(weight);
        enc.set_buffer(0, Some(&wbuf), w_off);
        enc.set_buffer(1, Some(xbuf), 0);
        enc.set_buffer(2, Some(obuf), 0);
        let n_tokens = n_tokens;
        for (i, v) in [in_dim, out_dim, n_tokens].iter().enumerate() {
            enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
        }
        enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
        if matches!(ty, GgmlType::Q5_K) {
            enc.set_bytes(7, 4, &out_dim as *const u32 as *const _);
        }
        let groups = (out_dim as u64 + NSG * NR0 - 1) / (NSG * NR0);
        let grid_y = if tok_loop { (n_tokens as u64 + Q5K_TOK - 1) / Q5K_TOK } else { n_tokens as u64 };
        self.counted_dispatch(
            enc,
            MTLSize::new(groups, grid_y, 1),
            MTLSize::new(width, 1, 1),
        );
        enc.end_encoding();
        if round && !matches!(ty, GgmlType::Q5_K) {
            self.encode_bf16(cb, obuf, out_dim as u64 * n_tokens as u64)?;
        }
        Ok(())
    }

    /// `metal_graph_matmul_plain_tensor` for a Q8_0 weight at `n_tok == 1`,
    /// which is what every projection in V4.1's attention and MoE is.
    /// `metal_graph_matmul_plain_tensor` for this weight type.
    pub fn matmul_q8_0(&self, weight: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_q8_0_opt(weight, in_dim, out_dim, x, false)
    }

    /// The same with `ds41_matmul`'s `round = true`: the BF16 round rides in
    /// the SAME command buffer instead of costing its own.
    pub fn matmul_q8_0_round(&self, weight: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_q8_0_opt(weight, in_dim, out_dim, x, true)
    }

    fn matmul_q8_0_opt(
        &self,
        weight: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
        round: bool,
    ) -> Result<Vec<f32>> {
        if x.len() != in_dim as usize {
            bail!("q8_0 matvec: {} inputs for in_dim {in_dim}", x.len());
        }
        let want = MatvecArgs::q8_0_bytes(in_dim, out_dim) as usize;
        if weight.len() != want {
            bail!("q8_0 matvec: {} weight bytes, want {want}", weight.len());
        }
        let (name, nsg, nr0, smem) = q8_0_mv_dispatch(out_dim);
        let args = MatvecArgs::q8_0(in_dim, out_dim, nr0)?;
        let pso = self.mv_pipeline(name, nsg)?;
        let width = 32 * nsg as u64;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("{name} caps at {max} threads and his host sends {width} (32 x nsg {nsg})");
        }

        let xbuf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_len = out_dim as usize;
        let obuf = self
            .device
            .new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);

        let cb = self.command_buffer_at("matvec_q8_0");
        self.encode_matvec_args(
            cb, &args, name, nsg, nr0, smem, weight, out_dim, &xbuf, &obuf, round,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the Q8_0 matvec command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// `ds41_matmul(out, w, in, round = true)` for a Q8_0 weight: the matvec
    /// then the BF16 round.
    pub fn matmul_q8_0_bf16(
        &self,
        weight: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        self.matmul_q8_0_round(weight, in_dim, out_dim, x)
    }
}

/// `ds4_gpu_hc_weighted_sum_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HcWeightedSumArgs {
    pub n_embd: i64,
    pub n_hc: i64,
    pub n_tokens: i64,
    pub nb_x0: u64,
    pub nb_x1: u64,
    pub nb_x2: u64,
    pub nb_w0: u64,
    pub nb_w1: u64,
    pub nb0: u64,
    pub nb1: u64,
    pub round_bf16: u64,
}

impl V41Bridge {
    /// `ds4_gpu_hc_weighted_sum_tensor`: collapse the HC lanes of the residual
    /// into one `n_embd` row, weighted by the HC gates.
    ///
    /// This is `x_attn_presum` in the tap. At LAYER 0 the gates are
    /// `{1, 0, 0, 0}` and the result is lane 0 verbatim, which is why a CPU
    /// model matched `x_attn` there — a degenerate case that holds at no other
    /// layer, since `pre` is then the previous layer's `ffn_split`. Running his
    /// kernel makes the match mean something at layers 1-39 too.
    pub fn hc_weighted_sum(
        &self,
        residual_hc: &[f32],
        weights: &[f32],
        n_embd: u32,
        n_hc: u32,
    ) -> Result<Vec<f32>> {
        self.hc_weighted_sum_strided(residual_hc, weights, n_embd, n_hc, n_hc as u64 * 4, false)
    }

    /// The same with `ds41_bf16` riding in the same command buffer.
    /// The HC weighted sum and the weighted RMS norm that always follows it, in
    /// ONE command buffer, with the intermediate never leaving the device.
    ///
    /// The walk does this twice a layer -- `hc_weighted_sum_round` then
    /// `rms_norm_weight_bf16` for the attention norm, and
    /// `hc_weighted_sum_split_round` then the same for the FFN norm -- and the
    /// intermediate `x` is 5120 floats that were being read back to the host and
    /// uploaded again for no reason: nothing between the two stages looks at it.
    ///
    /// At the measured 0.30 ms a host round trip, the two fusions remove 80
    /// command buffers a token. `split` selects which weighted sum: `true` reads
    /// a 24-wide split row (stride `mix_hc * 4`), `false` a bare `n_hc` gate
    /// vector, which is the only difference between his two host entry points.
    ///
    /// DS4_V41_FUSED_SUM_NORM=0 runs the two separately, so the two can be A/B'd
    /// from one binary.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_sum_then_norm(
        &self,
        residual_hc: &[f32],
        weights: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        eps: f32,
        split: bool,
    ) -> Result<Vec<f32>> {
        if std::env::var("DS4_V41_FUSED_SUM_NORM").as_deref() == Ok("0") {
            let x = if split {
                self.hc_weighted_sum_split_round(residual_hc, weights, n_embd, n_hc)?
            } else {
                self.hc_weighted_sum_round(residual_hc, weights, n_embd, n_hc)?
            };
            return self.rms_norm_weight_bf16(&x, norm_weight, eps);
        }
        if residual_hc.len() != (n_embd * n_hc) as usize {
            bail!("hc sum+norm: {} floats for {n_hc} x {n_embd}", residual_hc.len());
        }
        if weights.len() < n_hc as usize {
            bail!("hc sum+norm: {} weights for n_hc={n_hc}", weights.len());
        }
        if norm_weight.len() != n_embd as usize {
            bail!("hc sum+norm: {} norm weights for {n_embd}", norm_weight.len());
        }
        let mix_hc = 2 * n_hc as u64 + n_hc as u64 * n_hc as u64;
        if split && weights.len() as u64 != mix_hc {
            bail!("hc sum+norm: {} floats for a {mix_hc}-wide split row", weights.len());
        }
        let weight_row_stride = if split { mix_hc * 4 } else { n_hc as u64 * 4 };

        let sum_args = HcWeightedSumArgs {
            n_embd: n_embd as i64,
            n_hc: n_hc as i64,
            n_tokens: 1,
            nb_x0: 4,
            nb_x1: n_embd as u64 * 4,
            nb_x2: n_hc as u64 * n_embd as u64 * 4,
            nb_w0: 4,
            nb_w1: weight_row_stride,
            nb0: 4,
            nb1: n_embd as u64 * 4,
            round_bf16: 1,
        };
        let sum_pso = self.pipeline("kernel_dsv4_hc_weighted_sum")?;

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let xbuf = mk(residual_hc);
        let wbuf = mk(weights);
        let nwbuf = mk(norm_weight);
        let out_len = n_embd as usize;
        // The intermediate. Allocated, never read by the host, and the only
        // reason this method exists.
        let mid = self.out_buffer((out_len * 4) as u64, shared);
        let obuf = self.out_buffer((out_len * 4) as u64, shared);

        let cb = self.command_buffer_at("hc_sum_norm");
        {
            let n_elem = n_embd as u64;
            let nth = n_elem.clamp(1, 256);
            let n_tg = (n_elem + nth - 1) / nth;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &sum_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<HcWeightedSumArgs>() as u64,
                &sum_args as *const HcWeightedSumArgs as *const _,
            );
            enc.set_buffer(1, Some(&xbuf), 0);
            enc.set_buffer(2, Some(&wbuf), 0);
            enc.set_buffer(3, Some(&mid), 0);
            self.counted_dispatch(enc, MTLSize::new(n_tg, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }
        self.encode_rms_norm_mul(cb, &mid, &nwbuf, &obuf, n_embd, eps, true)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused HC sum + norm command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// `ds41_hc_mix` AND the weighted sum and norm that follow it, in ONE
    /// command buffer.
    ///
    /// The walk's attention side runs four stages here -- `rms_norm_plain` over
    /// the flattened residual, the `hc_*_fn` matvec, the sinkhorn split, and
    /// `hc_sum_then_norm` -- and its FFN side runs the same four. His own host
    /// does all of it inside one `ds4_gpu_begin_commands` block
    /// (`ds41_graph_before_attention` and `ds41_graph_after_attention`), which
    /// is how a token costs him 41 command buffers and us 1451.
    ///
    /// The two halves turn out to be INDEPENDENT. The split this computes is
    /// not what the weighted sum is weighted by: the attention side weights by
    /// `pre`, the PREVIOUS layer's `ffn_split`, and the FFN side weights by
    /// `attn_split`, computed earlier in the same layer. So there is no edge
    /// between them, both read `residual`, and they encode as two chains in one
    /// buffer with no barrier between them:
    ///
    /// ```text
    ///   residual --> rms_norm --> flat --> mix matvec --> mix --> sinkhorn --> split
    ///           \--> weighted sum (gates) --> x --> bf16 --> norm --> bf16 --> out
    /// ```
    ///
    /// `flat` (20480 floats), `mix` (24) and `x` (5120) never leave the device.
    /// Four command buffers become one, twice a layer: 240 of the token's 1451.
    ///
    /// Only an F32 `hc_*_fn` is fused, which is what every export we have
    /// carries (20480x24 F32); `rms_norm_plain` has no `F16`/`Q8_0` encode arm
    /// yet, so those fall back to the four separate stages rather than be
    /// silently wrong.
    ///
    /// DS4_V41_FUSED_HC_MIX=0 runs the four separately, so the two can be A/B'd
    /// from one binary.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_then_norm(
        &self,
        residual_hc: &[f32],
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        gates: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        norm_eps: f32,
        split_gates: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hc_values = n_hc * n_embd;
        let mix_hc = 2 * n_hc + n_hc * n_hc;
        let off = std::env::var("DS4_V41_FUSED_HC_MIX").as_deref() == Ok("0");
        if off || mix_kind != PlainWeight::F32 {
            let flat = self.rms_norm_plain(residual_hc, hc_values, 1, norm_eps)?;
            let mix =
                self.matmul_plain(mix_weight, mix_kind, hc_values, mix_hc, &flat)?;
            let split =
                self.hc_split_sinkhorn(&mix, scale, base, n_hc, sinkhorn_iters, hc_eps)?;
            let norm = self.hc_sum_then_norm(
                residual_hc,
                gates,
                norm_weight,
                n_embd,
                n_hc,
                norm_eps,
                split_gates,
            )?;
            return Ok((split, norm));
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf = self.counted_buffer_with_data(
            residual_hc.as_ptr() as *const _,
            (residual_hc.len() * 4) as u64,
            shared,
        );
        let cb = self.command_buffer_at("hc_mix_norm");
        let (splitbuf, obuf) = self.encode_hc_mix_norm(
            cb,
            &xbuf,
            residual_hc.len(),
            mix_weight,
            scale,
            base,
            gates,
            norm_weight,
            n_embd,
            n_hc,
            sinkhorn_iters,
            hc_eps,
            norm_eps,
            split_gates,
            None,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused HC mix + norm command buffer failed");
        }
        let mut split = vec![0.0f32; mix_hc as usize];
        let mut norm = vec![0.0f32; n_embd as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                splitbuf.contents() as *const f32,
                split.as_mut_ptr(),
                split.len(),
            );
            std::ptr::copy_nonoverlapping(
                obuf.contents() as *const f32,
                norm.as_mut_ptr(),
                norm.len(),
            );
        }
        Ok((split, norm))
    }

    /// The HC expand and the `ds41_hc_mix` chain after it, in ONE command buffer.
    ///
    /// These two run back to back in every layer, and the expand's output --
    /// `after_attn`, 20480 floats -- was being read back to the host only to be
    /// uploaded again as the mix's input. Here it is allocated once on the
    /// device and the second stage reads the buffer the first one wrote, which
    /// is the first activation in this walk to survive a stage boundary without
    /// a round trip.
    ///
    /// It is still read back, because `round_then_expand` needs it on the host
    /// after the router returns. The saving is the command buffer and the
    /// re-upload, not the readback.
    ///
    /// `DS4_V41_PHASE_AFTER_ATTN=0` runs the two separately from the same
    /// binary, so the pair can be A/B'd without a second build.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_then_mix_norm(
        &self,
        block: &[f32],
        residual_hc: &[f32],
        split: &[f32],
        // The same row as `split`, when the caller has it on the device already.
        // A chained caller (`need_host == false`) leaves `split` EMPTY on purpose,
        // so reading it there would size the gates from nothing; the device buffer
        // is read instead and the host slice is not validated.
        split_dev: Option<&metal::Buffer>,
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        gates: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        norm_eps: f32,
        split_gates: bool,
        round: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        // Unfused, and also the only path when the mix weight is not F32 --
        // `encode_hc_mix_norm` is the F32 chain, exactly as `hc_mix_then_norm`
        // falls back for the same reason.
        if !phase_on(PHASE_AFTER_ATTN)
            || mix_kind != PlainWeight::F32
        {
            // With the gates on the device this cannot use the host `hc_expand_split`
            // / `hc_mix_then_norm` pair: both read `split`/`gates` on the HOST, and a
            // chained caller leaves that slice empty. The device-drop-in siblings are
            // `encode_hc_expand` and `encode_hc_mix_norm(gates_dev)`, which is what
            // the fused arm above already does for exactly this reason. The block is
            // uploaded once (in the unfused arm it is a host Vec from
            // `attention_output_chain`); the split does NOT cross the host, which is
            // the whole point of taking a device buffer.
            if let Some(sd) = split_dev {
                if n_hc != 4 {
                    bail!("expand+mix: only the n_hc == 4 expand kernel is ported, not {n_hc}");
                }
                let hc_values = (n_hc * n_embd) as usize;
                let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
                if block.len() != n_embd as usize {
                    bail!("expand+mix: {} block floats for n_embd {n_embd}", block.len());
                }
                if residual_hc.len() != hc_values {
                    bail!("expand+mix: {} residual floats for {n_hc} x {n_embd}", residual_hc.len());
                }
                let shared = MTLResourceOptions::StorageModeShared;
                let mk = |v: &[f32]| {
                    self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
                };
                let bbuf = mk(block);
                let rbuf = mk(residual_hc);
                let expanded_buf = self.out_buffer((hc_values * 4) as u64, shared);
                let cb = self.command_buffer_at("expand_mix_norm");
                self.encode_hc_expand(cb, &bbuf, &rbuf, sd, &expanded_buf, n_embd, n_hc, round)?;
                let (splitbuf, obuf) = self.encode_hc_mix_norm(
                    cb,
                    &expanded_buf,
                    hc_values,
                    mix_weight,
                    scale,
                    base,
                    gates,
                    norm_weight,
                    n_embd,
                    n_hc,
                    sinkhorn_iters,
                    hc_eps,
                    norm_eps,
                    split_gates,
                    Some(sd),
                )?;
                cb.commit();
                self.wait_and_charge_gpu(&cb);
                if cb.status() == metal::MTLCommandBufferStatus::Error {
                    bail!("the HC expand + mix + norm command buffer failed");
                }
                let mut expanded = vec![0.0f32; hc_values];
                let mut sp = vec![0.0f32; mix_hc];
                let mut nm = vec![0.0f32; n_embd as usize];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        expanded_buf.contents() as *const f32,
                        expanded.as_mut_ptr(),
                        expanded.len(),
                    );
                    std::ptr::copy_nonoverlapping(
                        splitbuf.contents() as *const f32,
                        sp.as_mut_ptr(),
                        sp.len(),
                    );
                    std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, nm.as_mut_ptr(), nm.len());
                }
                return Ok((expanded, sp, nm));
            }
            let expanded = self.hc_expand_split(block, residual_hc, split, n_embd, n_hc, round)?;
            let (sp, nm) = self.hc_mix_then_norm(
                &expanded,
                mix_weight,
                mix_kind,
                scale,
                base,
                gates,
                norm_weight,
                n_embd,
                n_hc,
                sinkhorn_iters,
                hc_eps,
                norm_eps,
                split_gates,
            )?;
            return Ok((expanded, sp, nm));
        }

        let hc_values = (n_hc * n_embd) as usize;
        if block.len() != n_embd as usize {
            bail!("expand+mix: {} block floats for n_embd {n_embd}", block.len());
        }
        if residual_hc.len() != hc_values {
            bail!("expand+mix: {} residual floats for {n_hc} x {n_embd}", residual_hc.len());
        }
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        // Validated only when the host slice is the thing the gates come from.
        if split_dev.is_none() && split.len() != mix_hc {
            bail!("expand+mix: {} split floats for a {mix_hc}-wide row", split.len());
        }
        if n_hc != 4 {
            bail!("expand+mix: only the n_hc == 4 expand kernel is ported, not {n_hc}");
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let bbuf = mk(block);
        let rbuf = mk(residual_hc);
        // The gates are the caller's device buffer when it has one, and the host
        // slice otherwise. This is the same choice `attention_output_then_after_attention`
        // makes for the same reason: a chained caller has no host row to upload.
        let sbuf = match split_dev {
            Some(b) => b.clone(),
            None => mk(split),
        };
        // The activation that stays on the device: written by the expand,
        // read by the mix, never uploaded.
        let expanded = self.out_buffer((hc_values * 4) as u64, shared);

        let cb = self.command_buffer_at("hc_mix_norm");
        self.encode_hc_expand(cb, &bbuf, &rbuf, &sbuf, &expanded, n_embd, n_hc, round)?;
        let (splitbuf, obuf) = self.encode_hc_mix_norm(
            cb,
            &expanded,
            hc_values,
            mix_weight,
            scale,
            base,
            gates,
            norm_weight,
            n_embd,
            n_hc,
            sinkhorn_iters,
            hc_eps,
            norm_eps,
            split_gates,
            split_dev,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused HC expand + mix + norm command buffer failed");
        }
        let mut after = vec![0.0f32; hc_values];
        let mut sp = vec![0.0f32; mix_hc];
        let mut nm = vec![0.0f32; n_embd as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                expanded.contents() as *const f32,
                after.as_mut_ptr(),
                after.len(),
            );
            std::ptr::copy_nonoverlapping(
                splitbuf.contents() as *const f32,
                sp.as_mut_ptr(),
                sp.len(),
            );
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, nm.as_mut_ptr(), nm.len());
        }
        Ok((after, sp, nm))
    }

    /// Encode `ds41_hc_mix`'s four stages into `cb`, reading `xbuf` on the device.
    ///
    /// Extracted so the input can be a buffer another stage just wrote instead
    /// of a host upload. `hc_mix_then_norm` is its only single-dispatch caller
    /// and `expand_then_mix_norm` chains it behind the HC expand, so the two
    /// cannot drift: there is one copy of the validation and one of the encodes.
    ///
    /// Returns the split and the normed output buffers, both written by the GPU
    /// once `cb` completes.
    #[allow(clippy::too_many_arguments)]
    fn encode_hc_mix_norm(
        &self,
        cb: &metal::CommandBufferRef,
        xbuf: &metal::Buffer,
        x_len: usize,
        mix_weight: &[u8],
        scale: &[f32],
        base: &[f32],
        gates: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        norm_eps: f32,
        split_gates: bool,
        gates_dev: Option<&metal::Buffer>,
    ) -> Result<(metal::Buffer, metal::Buffer)> {
        let hc_values = n_hc * n_embd;
        let mix_hc = 2 * n_hc + n_hc * n_hc;
        // Every check the four methods make, up front: a fused path that skips
        // one of them would be a quieter way to be wrong.
        if x_len != hc_values as usize {
            bail!("hc mix: {x_len} floats for {n_hc} x {n_embd}");
        }
        if n_hc == 0 || n_hc > 16 {
            bail!("hc mix: n_hc={n_hc} is outside the 1..=16 his host accepts");
        }
        let want_w = hc_values as usize * mix_hc as usize * 4;
        if mix_weight.len() != want_w {
            bail!("hc mix: {} weight bytes, want {want_w}", mix_weight.len());
        }
        if scale.len() != 3 {
            bail!("hc mix: {} scales, his host maps exactly 3", scale.len());
        }
        if base.len() != mix_hc as usize {
            bail!("hc mix: {} base values (want {mix_hc})", base.len());
        }
        if norm_weight.len() != n_embd as usize {
            bail!("hc mix: {} norm weights for {n_embd}", norm_weight.len());
        }
        let want_gates = if split_gates { mix_hc } else { n_hc } as usize;
        // A chained caller passes the gates as a device buffer and may hand an
        // empty host slice; validating the slice would reject the very case the
        // device split exists for.
        if gates_dev.is_none() && gates.len() != want_gates {
            bail!("hc mix: {} gates, want {want_gates}", gates.len());
        }

        // Chain A: the split.
        let flat_args = NormArgs::rows(hc_values, 1, norm_eps)?;
        let flat_pso = self.pipeline("kernel_rms_norm_f32_4")?;
        let flat_width = rms_norm_threads(hc_values);
        let flat_max = flat_pso.max_total_threads_per_threadgroup() as u64;
        if flat_width > flat_max {
            bail!("kernel_rms_norm_f32_4 caps at {flat_max} and his host sends {flat_width}");
        }
        let (mv_name, nsg, nr0, smem) = plain_mv_dispatch_f32(hc_values);
        let mv_args = MatvecArgs::f32(hc_values, mix_hc, nr0);
        let mv_pso = self.mv_pipeline(mv_name, nsg)?;
        let mv_width = 32 * nsg as u64;
        let mv_max = mv_pso.max_total_threads_per_threadgroup() as u64;
        if mv_width > mv_max {
            bail!("{mv_name} caps at {mv_max} threads and his host sends {mv_width}");
        }
        let mix_bytes = (mix_hc as usize * 4) as u64;
        let hc_args = HcSplitArgs {
            n_hc: n_hc as i32,
            sinkhorn_iters: sinkhorn_iters as i32,
            n_rows: 1,
            mix_hc: mix_hc as i64,
            nb01: mix_bytes,
            nb1: mix_bytes,
            eps: hc_eps,
        };
        let hc_pso = self.pipeline("kernel_dsv4_hc_split_sinkhorn")?;

        // Chain B: the weighted sum and the norm.
        let weight_row_stride = if split_gates { mix_hc as u64 * 4 } else { n_hc as u64 * 4 };
        let sum_args = HcWeightedSumArgs {
            n_embd: n_embd as i64,
            n_hc: n_hc as i64,
            n_tokens: 1,
            nb_x0: 4,
            nb_x1: n_embd as u64 * 4,
            nb_x2: n_hc as u64 * n_embd as u64 * 4,
            nb_w0: 4,
            nb_w1: weight_row_stride,
            nb0: 4,
            nb1: n_embd as u64 * 4,
            round_bf16: 1,
        };
        let sum_pso = self.pipeline("kernel_dsv4_hc_weighted_sum")?;

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let (wbuf, w_off) = self.weight_buffer(mix_weight);
        let scalebuf = mk(scale);
        let basebuf = mk(base);
        // The gates are already a device buffer when the caller chained the
        // split forward; uploading the host copy again would be the very round
        // trip the device split exists to remove.
        let gatebuf = match gates_dev {
            Some(b) => b.clone(),
            None => mk(gates),
        };
        let nwbuf = mk(norm_weight);
        let hc_bytes = (hc_values as usize * 4) as u64;
        let embd_bytes = (n_embd as usize * 4) as u64;
        // The three intermediates, allocated and never read by the host.
        let flat = self.out_buffer(hc_bytes, shared);
        let mix = self.out_buffer(mix_bytes, shared);
        let mid = self.out_buffer(embd_bytes, shared);
        let splitbuf = self.out_buffer(mix_bytes, shared);
        let obuf = self.out_buffer(embd_bytes, shared);

        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &flat_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<NormArgs>() as u64,
                &flat_args as *const NormArgs as *const _,
            );
            // Buffers 1, 2 and 3 are all `x` in his host.
            for i in 1..=3 {
                enc.set_buffer(i, Some(xbuf), 0);
            }
            enc.set_buffer(4, Some(&flat), 0);
            enc.set_threadgroup_memory_length(0, 32 * 4);
            self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(flat_width, 1, 1));
            enc.end_encoding();
        }
        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &mv_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<MatvecArgs>() as u64,
                &mv_args as *const MatvecArgs as *const _,
            );
            enc.set_buffer(1, Some(&wbuf), w_off);
            enc.set_buffer(2, Some(&flat), 0);
            enc.set_buffer(3, Some(&mix), 0);
            if smem > 0 {
                enc.set_threadgroup_memory_length(0, smem);
            }
            let groups = (mix_hc as u64 + nr0 as u64 - 1) / nr0 as u64;
            self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(32, nsg as u64, 1));
            enc.end_encoding();
        }
        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &hc_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<HcSplitArgs>() as u64,
                &hc_args as *const HcSplitArgs as *const _,
            );
            enc.set_buffer(1, Some(&mix), 0);
            enc.set_buffer(2, Some(&scalebuf), 0);
            enc.set_buffer(3, Some(&basebuf), 0);
            enc.set_buffer(4, Some(&splitbuf), 0);
            self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
            enc.end_encoding();
        }
        {
            let n_elem = n_embd as u64;
            let nth = n_elem.clamp(1, 256);
            let n_tg = (n_elem + nth - 1) / nth;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &sum_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<HcWeightedSumArgs>() as u64,
                &sum_args as *const HcWeightedSumArgs as *const _,
            );
            enc.set_buffer(1, Some(xbuf), 0);
            enc.set_buffer(2, Some(&gatebuf), 0);
            enc.set_buffer(3, Some(&mid), 0);
            self.counted_dispatch(enc, MTLSize::new(n_tg, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }
        self.encode_rms_norm_mul(cb, &mid, &nwbuf, &obuf, n_embd, norm_eps, true)?;
        Ok((splitbuf, obuf))
    }



    pub fn hc_weighted_sum_round(
        &self,
        residual_hc: &[f32],
        weights: &[f32],
        n_embd: u32,
        n_hc: u32,
    ) -> Result<Vec<f32>> {
        self.hc_weighted_sum_strided(residual_hc, weights, n_embd, n_hc, n_hc as u64 * 4, true)
    }

    /// `ds4_gpu_hc_weighted_sum_split_tensor`: the SAME kernel, reading the
    /// first `n_hc` floats of a 24-wide split row rather than a bare gate
    /// vector.
    ///
    /// `ds4_gpu_hc_weighted_sum_strided` is where both go: the only difference
    /// is `nb_w1`, the weight ROW stride, which is `n_hc * 4` for the gate
    /// vector and `mix_hc * 4` = 96 for a split row (`mix_hc = 2*n_hc +
    /// n_hc*n_hc` = 24). At one token the stride is never applied, so this
    /// distinction is invisible in decode and would bite a batched port.
    pub fn hc_weighted_sum_split(
        &self,
        residual_hc: &[f32],
        split: &[f32],
        n_embd: u32,
        n_hc: u32,
    ) -> Result<Vec<f32>> {
        let mix_hc = 2 * n_hc as u64 + n_hc as u64 * n_hc as u64;
        if split.len() as u64 != mix_hc {
            bail!("hc weighted sum split: {} floats for a {mix_hc}-wide split row", split.len());
        }
        self.hc_weighted_sum_strided(residual_hc, split, n_embd, n_hc, mix_hc * 4, false)
    }

    /// The same with `ds41_bf16` riding in the same command buffer.
    pub fn hc_weighted_sum_split_round(
        &self,
        residual_hc: &[f32],
        split: &[f32],
        n_embd: u32,
        n_hc: u32,
    ) -> Result<Vec<f32>> {
        let mix_hc = 2 * n_hc as u64 + n_hc as u64 * n_hc as u64;
        if split.len() as u64 != mix_hc {
            bail!("hc weighted sum split: {} floats for a {mix_hc}-wide split row", split.len());
        }
        self.hc_weighted_sum_strided(residual_hc, split, n_embd, n_hc, mix_hc * 4, true)
    }

    fn hc_weighted_sum_strided(
        &self,
        residual_hc: &[f32],
        weights: &[f32],
        n_embd: u32,
        n_hc: u32,
        weight_row_stride: u64,
            round: bool,
    ) -> Result<Vec<f32>> {
        if residual_hc.len() != (n_embd * n_hc) as usize {
            bail!("hc weighted sum: {} floats for {n_hc} x {n_embd}", residual_hc.len());
        }
        if weights.len() < n_hc as usize {
            bail!("hc weighted sum: {} weights for n_hc={n_hc}", weights.len());
        }
        let args = HcWeightedSumArgs {
            n_embd: n_embd as i64,
            n_hc: n_hc as i64,
            // His host derives this from the output buffer, which decode sizes
            // to exactly one token row.
            n_tokens: 1,
            nb_x0: 4,
            nb_x1: n_embd as u64 * 4,
            nb_x2: n_hc as u64 * n_embd as u64 * 4,
            nb_w0: 4,
            nb_w1: weight_row_stride,
            nb0: 4,
            nb1: n_embd as u64 * 4,
            round_bf16: round as u64,
        };
        let pso = self.pipeline("kernel_dsv4_hc_weighted_sum")?;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(
                v.as_ptr() as *const _,
                (v.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let xbuf = mk(residual_hc);
        let wbuf = mk(weights);
        let out_len = n_embd as usize;
        let obuf = self
            .device
            .new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);

        let n_elem = n_embd as u64;
        let nth = n_elem.clamp(1, 256);
        let n_tg = (n_elem + nth - 1) / nth;

        let cb = self.command_buffer_at("hc");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<HcWeightedSumArgs>() as u64,
            &args as *const HcWeightedSumArgs as *const _,
        );
        enc.set_buffer(1, Some(&xbuf), 0);
        enc.set_buffer(2, Some(&wbuf), 0);
        enc.set_buffer(3, Some(&obuf), 0);
        self.counted_dispatch(enc, MTLSize::new(n_tg, 1, 1), MTLSize::new(nth, 1, 1));
        enc.end_encoding();
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the HC weighted sum command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// `ds4_gpu_dsv41_quantize(x, width, 1, DS4_V41_BF16)`, which `ds41_bf16`
    /// applies in place after a norm or a rounded matmul.
    ///
    /// His host picks `kernel_dsv41_bf16_linear` over `kernel_dsv41_quantize`
    /// when the format is BF16, the count fits a u32 and the tensor offset is
    /// 16-byte aligned, unless `DS4_METAL_DISABLE_V41_LINEAR_BF16` is set. Our
    /// buffers start at offset 0, so the linear path is the one taken; the
    /// env var is honoured, and both paths must give the same bits because the
    /// rounding is the same.
    /// Encode the BF16 round over `buf` into an ALREADY OPEN command buffer.
    ///
    /// His graph punctuates almost every stage with `ds41_bf16`, and in his
    /// engine that dispatch rides in the same command buffer as the stage
    /// before it. Driven as its own call it is the single biggest plumbing
    /// cost in this host — measured at 778 of 2089 command buffers a token,
    /// 37%, nineteen a layer, for the cheapest kernel in the graph. Encoding
    /// it here lets a stage round its own output for free.
    fn encode_bf16(&self, cb: &metal::CommandBufferRef, buf: &metal::Buffer, count: u64) -> Result<()> {
        // The ceiling arm. Wrong bits by construction -- see `bf16_skip`.
        if self.bf16_skip.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        let linear = std::env::var("DS4_METAL_DISABLE_V41_LINEAR_BF16").is_err();
        let name = if linear { "kernel_dsv41_bf16_linear" } else { "kernel_dsv41_quantize" };
        let pso = self.pipeline(name)?;
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        if linear {
            enc.set_bytes(0, 8, &count as *const u64 as *const _);
        } else {
            let args: [u32; 3] = [count as u32, 1, 0];
            enc.set_bytes(0, 12, args.as_ptr() as *const _);
        }
        enc.set_buffer(1, Some(buf), 0);
        if linear {
            self.counted_dispatch(enc, 
                MTLSize::new((count + 1023) / 1024, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            self.counted_dispatch(enc, 
                MTLSize::new((count + 31) / 32, 1, 1),
                MTLSize::new(32, 1, 1),
            );
        }
        enc.end_encoding();
        Ok(())
    }

    pub fn bf16_round(&self, x: &mut [f32]) -> Result<()> {
        let count = x.len() as u64;
        if count == 0 || count > u32::MAX as u64 {
            bail!("bf16 round: {count} values");
        }
        let linear = std::env::var("DS4_METAL_DISABLE_V41_LINEAR_BF16").is_err();
        let name = if linear { "kernel_dsv41_bf16_linear" } else { "kernel_dsv41_quantize" };
        let pso = self.pipeline(name)?;
        let buf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            count * 4,
            MTLResourceOptions::StorageModeShared,
        );
        let cb = self.command_buffer_at("bf16_round");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        if linear {
            enc.set_bytes(0, 8, &count as *const u64 as *const _);
        } else {
            // width, rows, format; DS4_V41_BF16 is the first of the enum.
            let args: [u32; 3] = [count as u32, 1, 0];
            enc.set_bytes(0, 12, args.as_ptr() as *const _);
        }
        enc.set_buffer(1, Some(&buf), 0);
        if linear {
            self.counted_dispatch(enc, 
                MTLSize::new((count + 1023) / 1024, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        } else {
            self.counted_dispatch(enc, 
                MTLSize::new((count + 31) / 32, 1, 1),
                MTLSize::new(32, 1, 1),
            );
        }
        enc.end_encoding();
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the BF16 round command buffer failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, x.as_mut_ptr(), x.len());
        }
        Ok(())
    }

    /// `ds41_norm`: `ds4_gpu_rms_norm_weight_tensor` then `ds41_bf16`.
    ///
    /// The same kernel family as the plain norm but the `F == 2` instantiation
    /// (`kernel_rms_norm_mul_f32_4`), with the per-channel weight on buffer 2
    /// and `x` repeated on buffer 3.
    pub fn rms_norm_weight_bf16(&self, x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
        let n = x.len() as u32;
        if weight.len() != x.len() {
            bail!("weighted norm: {} values against {} weights", x.len(), weight.len());
        }
        let args = NormArgs::rows(n, 1, eps)?;
        let pso = self.pipeline("kernel_rms_norm_mul_f32_4")?;
        let width = rms_norm_threads(n);
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("kernel_rms_norm_mul_f32_4 caps at {max} and his host sends {width}");
        }
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(
                v.as_ptr() as *const _,
                (v.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let xbuf = mk(x);
        let wbuf = mk(weight);
        let obuf = self
            .device
            .new_buffer((x.len() * 4) as u64, MTLResourceOptions::StorageModeShared);

        let cb = self.command_buffer_at("rms_norm");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<NormArgs>() as u64,
            &args as *const NormArgs as *const _,
        );
        enc.set_buffer(1, Some(&xbuf), 0);
        enc.set_buffer(2, Some(&wbuf), 0);
        // Buffer 3 is `x` again in his host: `F == 2` never reads the second
        // fused operand but the kernel still forms its pointer.
        enc.set_buffer(3, Some(&xbuf), 0);
        enc.set_buffer(4, Some(&obuf), 0);
        enc.set_threadgroup_memory_length(0, 32 * 4);
        self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(width, 1, 1));
        enc.end_encoding();
        // The BF16 round rides in THIS command buffer rather than its own.
        //
        // It used to call `bf16_round`, which commits a second command buffer,
        // uploads the result that was just read back, rounds it, waits again and
        // reads it back again. Two host round trips, two readbacks and an upload
        // for one stage -- and this method runs about four times a layer, which
        // made it 159 of the 232 `bf16_round` command buffers a token. The
        // machinery to avoid that (`encode_bf16`) already existed and is what
        // `matmul_*_round` has always used.
        //
        // DS4_V41_FUSED_NORM_ROUND=0 restores the two-buffer path so the two can
        // be A/B'd from one binary.
        let fused = std::env::var("DS4_V41_FUSED_NORM_ROUND").as_deref() != Ok("0");
        if fused {
            self.encode_bf16(cb, &obuf, x.len() as u64)?;
        }
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the weighted RMS norm command buffer failed");
        }
        let mut got = vec![0.0f32; x.len()];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), x.len());
        }
        if !fused {
            self.bf16_round(&mut got)?;
        }
        Ok(got)
    }
}

/// The argument block `ds4_gpu_dsv41_rope_stride` builds, declared inline in his
/// host as an anonymous struct.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RopeArgs {
    pub width: u32,
    pub heads: u32,
    pub rows: u32,
    pub start: u32,
    pub inverse: u32,
    pub stride: u32,
    pub frequencies: [f32; 32],
    pub round_all: u32,
}

/// His rope frequency table, computed the way `ds4_gpu_dsv41_rope_stride`
/// computes it once into a static.
///
/// Two kinds, selected by whether the layer publishes compressed KV
/// (`ds4_layer_compress_ratio(il) != 0`): kind 0 is plain base 10000, kind 1 is
/// base 160000 with a YaRN-style ramp between a low and a high cut. So layers 0
/// and 1 use one table and layers 2-39 the other, and a port that used one
/// everywhere would be right for the first two layers and wrong for 38.
///
/// The mixed precision is his and is preserved deliberately: `base` is a float,
/// `low`/`high` come from double `log`/`floor`/`ceil` and are then held as
/// floats, and the per-index work is all f32 including `powf`.
pub fn rope_frequencies(compressed: bool) -> [f32; 32] {
    let base: f32 = if compressed { 160000.0 } else { 10000.0 };
    let bl = 2.0 * (base as f64).ln();
    let low = (64.0 * (65536.0 / (32.0 * 2.0 * std::f64::consts::PI)).ln() / bl).floor() as f32;
    let high = (64.0 * (65536.0 / (2.0 * std::f64::consts::PI)).ln() / bl).ceil() as f32;
    let mut out = [0.0f32; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let denominator = base.powf(i as f32 / 32.0);
        let mut f = 1.0f32 / denominator;
        if compressed {
            let ramp = ((i as f32 - low) / (high - low)).max(0.0).min(1.0);
            let smooth = 1.0 - ramp;
            let interpolate = (f / 16.0) * (1.0 - smooth);
            let extrapolate = f * smooth;
            f = interpolate + extrapolate;
        }
        *slot = f;
    }
    out
}

impl V41Bridge {
    /// `ds4_gpu_dsv41_rope`: rotary position embedding, in place.
    ///
    /// `inverse` is his flag for the un-rotation applied to the attention heads
    /// on the way out. `compressed` picks the frequency table, and is the
    /// layer's compress ratio being non-zero — not a property of the tensor.
    pub fn rope(
        &self,
        x: &mut [f32],
        width: u32,
        heads: u32,
        pos: u32,
        compressed: bool,
        inverse: bool,
    ) -> Result<()> {
        if width < 64 {
            bail!("rope: width={width}; his host refuses anything under 64");
        }
        if heads == 0 || x.len() != (width * heads) as usize {
            bail!("rope: {} floats for {heads} heads of {width}", x.len());
        }
        let args = RopeArgs {
            width,
            heads,
            rows: 1,
            start: pos,
            inverse: inverse as u32,
            stride: 1,
            frequencies: rope_frequencies(compressed),
            round_all: 0,
        };
        let buf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let cb = self.command_buffer_at("rope");
        self.encode_rope(cb, &buf, &args, heads)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the rope command buffer failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, x.as_mut_ptr(), x.len());
        }
        Ok(())
    }

    /// `ds4_gpu_dsv41_quantize` for the non-BF16 formats, in place: FP8 E8M0 for
    /// the KV latent, FP4 for the index key and the cached latent.
    ///
    /// These are lossy in-place requantizations, so the result is still f32 but
    /// carries only the quantized values.
    pub fn quantize(&self, x: &mut [f32], width: u32, rows: u32, format: u32) -> Result<()> {
        // DS4_V41_BF16 = 0, then FP8_E8M0, FP4_E8M0, FP4_E4M3 in his enum.
        let block: u32 = if format == 3 { 16 } else { 32 };
        if format == 0 {
            bail!("use bf16_round for the BF16 format; it takes a different kernel");
        }
        if width == 0 || rows == 0 || format > 3 || width % block != 0 {
            bail!("quantize: width={width} rows={rows} format={format}");
        }
        if x.len() != (width * rows) as usize {
            bail!("quantize: {} floats for {rows} x {width}", x.len());
        }
        let buf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let cb = self.command_buffer_at("quantize");
        self.encode_quantize(cb, &buf, width, rows, format)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the quantize command buffer failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, x.as_mut_ptr(), x.len());
        }
        Ok(())
    }

    /// The rope DISPATCH, with no command buffer of its own.
    fn encode_rope(
        &self,
        cb: &metal::CommandBufferRef,
        buf: &metal::Buffer,
        args: &RopeArgs,
        heads: u32,
    ) -> Result<()> {
        let pso = self.pipeline("kernel_dsv41_rope")?;
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<RopeArgs>() as u64,
            args as *const RopeArgs as *const _,
        );
        enc.set_buffer(1, Some(buf), 0);
        self.counted_dispatch(enc, MTLSize::new(heads as u64, 1, 1), MTLSize::new(32, 1, 1));
        enc.end_encoding();
        Ok(())
    }

    /// The quantize DISPATCH, with no command buffer of its own.
    fn encode_quantize(
        &self,
        cb: &metal::CommandBufferRef,
        buf: &metal::Buffer,
        width: u32,
        rows: u32,
        format: u32,
    ) -> Result<()> {
        let block: u32 = if format == 3 { 16 } else { 32 };
        let pso = self.pipeline("kernel_dsv41_quantize")?;
        let args: [u32; 3] = [width, rows, format];
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(0, 12, args.as_ptr() as *const _);
        enc.set_buffer(1, Some(buf), 0);
        self.counted_dispatch(enc, 
            MTLSize::new(((width + block - 1) / block) as u64, rows as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.end_encoding();
        Ok(())
    }

    /// Every check `rope` makes, so a chained caller cannot skip one.
    fn rope_args(
        x_len: usize,
        width: u32,
        heads: u32,
        pos: u32,
        compressed: bool,
        inverse: bool,
    ) -> Result<RopeArgs> {
        if width < 64 {
            bail!("rope: width={width}; his host refuses anything under 64");
        }
        if heads == 0 || x_len != (width * heads) as usize {
            bail!("rope: {x_len} floats for {heads} heads of {width}");
        }
        Ok(RopeArgs {
            width,
            heads,
            rows: 1,
            start: pos,
            inverse: inverse as u32,
            stride: 1,
            frequencies: rope_frequencies(compressed),
            round_all: 0,
        })
    }

    /// Every check `quantize` makes.
    fn check_quantize(x_len: usize, width: u32, rows: u32, format: u32) -> Result<()> {
        let block: u32 = if format == 3 { 16 } else { 32 };
        if format == 0 {
            bail!("use bf16_round for the BF16 format; it takes a different kernel");
        }
        if width == 0 || rows == 0 || format > 3 || width % block != 0 {
            bail!("quantize: width={width} rows={rows} format={format}");
        }
        if x_len != (width * rows) as usize {
            bail!("quantize: {x_len} floats for {rows} x {width}");
        }
        Ok(())
    }

    /// A rope and the quantize that follows it, in ONE command buffer.
    ///
    /// Both work in place on the same buffer, and the walk never looks at the
    /// value between them: the indexer's query and key and the compressor's
    /// latent are roped and then immediately quantized into their cache. At the
    /// measured 0.26-0.29 ms a buffer -- which for a 512-float rope is almost
    /// entirely submit-and-block -- each of the 56 quantizes a token was paying
    /// a round trip to do work that fits in the rope's own buffer.
    ///
    /// DS4_V41_FUSED_ROPE=0 runs the two separately.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_then_quantize(
        &self,
        x: &mut [f32],
        width: u32,
        heads: u32,
        pos: u32,
        compressed: bool,
        inverse: bool,
        format: u32,
    ) -> Result<()> {
        if std::env::var("DS4_V41_FUSED_ROPE").as_deref() == Ok("0") {
            self.rope(x, width, heads, pos, compressed, inverse)?;
            return self.quantize(x, width, heads, format);
        }
        let args = Self::rope_args(x.len(), width, heads, pos, compressed, inverse)?;
        Self::check_quantize(x.len(), width, heads, format)?;
        let buf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let cb = self.command_buffer_at("rope_quant");
        self.encode_rope(cb, &buf, &args, heads)?;
        self.encode_quantize(cb, &buf, width, heads, format)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused rope + quantize command buffer failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, x.as_mut_ptr(), x.len());
        }
        Ok(())
    }

    /// Two ropes, each with an optional quantize after it, in ONE command
    /// buffer.
    ///
    /// Two places in the walk rope a pair of tensors at the same position and
    /// then quantize one or both: the attention's `q` and `kv` (only `kv` is
    /// quantized), and the indexer's `attn_k` and the compressor's `latent`
    /// (both are). The two tensors are different buffers and neither reads the
    /// other, so all four dispatches go in one buffer with no barrier -- three
    /// command buffers become one at the attention site, four become one at the
    /// indexer's.
    ///
    /// DS4_V41_FUSED_ROPE=0 runs them separately, in the order the walk had
    /// them, which is the order this encodes.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_pair_then_quantize(
        &self,
        a: &mut [f32],
        a_width: u32,
        a_heads: u32,
        a_format: Option<u32>,
        b: &mut [f32],
        b_width: u32,
        b_heads: u32,
        b_format: Option<u32>,
        pos: u32,
        compressed: bool,
        inverse: bool,
    ) -> Result<()> {
        if std::env::var("DS4_V41_FUSED_ROPE").as_deref() == Ok("0") {
            self.rope(a, a_width, a_heads, pos, compressed, inverse)?;
            if let Some(f) = a_format {
                self.quantize(a, a_width, a_heads, f)?;
            }
            self.rope(b, b_width, b_heads, pos, compressed, inverse)?;
            if let Some(f) = b_format {
                self.quantize(b, b_width, b_heads, f)?;
            }
            return Ok(());
        }
        let a_args = Self::rope_args(a.len(), a_width, a_heads, pos, compressed, inverse)?;
        let b_args = Self::rope_args(b.len(), b_width, b_heads, pos, compressed, inverse)?;
        if let Some(f) = a_format {
            Self::check_quantize(a.len(), a_width, a_heads, f)?;
        }
        if let Some(f) = b_format {
            Self::check_quantize(b.len(), b_width, b_heads, f)?;
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let abuf =
            self.counted_buffer_with_data(a.as_ptr() as *const _, (a.len() * 4) as u64, shared);
        let bbuf =
            self.counted_buffer_with_data(b.as_ptr() as *const _, (b.len() * 4) as u64, shared);
        let cb = self.command_buffer_at("rope_quant");
        self.encode_rope(cb, &abuf, &a_args, a_heads)?;
        if let Some(f) = a_format {
            self.encode_quantize(cb, &abuf, a_width, a_heads, f)?;
        }
        self.encode_rope(cb, &bbuf, &b_args, b_heads)?;
        if let Some(f) = b_format {
            self.encode_quantize(cb, &bbuf, b_width, b_heads, f)?;
        }
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused rope pair command buffer failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(abuf.contents() as *const f32, a.as_mut_ptr(), a.len());
            std::ptr::copy_nonoverlapping(bbuf.contents() as *const f32, b.as_mut_ptr(), b.len());
        }
        Ok(())
    }
}

/// `ds4_gpu_flash_attn_vec_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlashVecArgs {
    pub ne01: i32,
    pub ne02: i32,
    pub ne03: i32,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne11: i32,
    pub ne_12_2: i32,
    pub ne_12_3: i32,
    pub ns10: i32,
    pub nb11: u64,
    pub nb12: u64,
    pub nb13: u64,
    pub ns20: i32,
    pub nb21: u64,
    pub nb22: u64,
    pub nb23: u64,
    pub ne31: i32,
    pub ne32: i32,
    pub ne33: i32,
    pub nb31: u64,
    pub nb32: u64,
    pub nb33: u64,
    pub ne1: i32,
    pub ne2: i32,
    pub ne3: i32,
    pub scale: f32,
    pub max_bias: f32,
    pub m0: f32,
    pub m1: f32,
    pub n_head_log2: i32,
    pub logit_softcap: f32,
}

/// `ds4_gpu_flash_attn_pad_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlashPadArgs {
    pub ne11: i32,
    pub ne_12_2: i32,
    pub ne_12_3: i32,
    pub nb11: u64,
    pub nb12: u64,
    pub nb13: u64,
    pub nb21: u64,
    pub nb22: u64,
    pub nb23: u64,
    pub ne31: i32,
    pub ne32: i32,
    pub ne33: i32,
    pub nb31: u64,
    pub nb32: u64,
    pub nb33: u64,
}

/// `ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, ncpsg)`.
pub fn flash_attn_vec_nsg(n_keys: u32, nwg: u32, ncpsg: u32) -> u32 {
    let mut nsg = 1u32;
    while 2 * nwg * nsg * ncpsg < n_keys && nsg < 4 {
        nsg *= 2;
    }
    nsg
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

impl V41Bridge {
    /// A pipeline specialised on an arbitrary list of function constants, which
    /// is how every flash-attention kernel is reached.
    fn specialised(
        &self,
        name: &str,
        bools: &[(u64, bool)],
        ints: &[(u64, i32)],
    ) -> Result<ComputePipelineState> {
        let mut key = format!("{name}");
        for (i, v) in bools {
            key.push_str(&format!("_b{i}={}", *v as u8));
        }
        for (i, v) in ints {
            key.push_str(&format!("_i{i}={v}"));
        }
        let mut cache = self.pipelines.lock().unwrap();
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let constants = metal::FunctionConstantValues::new();
        for (idx, v) in bools {
            let b = *v;
            constants.set_constant_value_at_index(
                &b as *const bool as *const _,
                metal::MTLDataType::Bool,
                *idx,
            );
        }
        for (idx, v) in ints {
            let n = *v;
            constants.set_constant_value_at_index(
                &n as *const i32 as *const _,
                metal::MTLDataType::Int,
                *idx,
            );
        }
        let f = self
            .lib
            .get_function(name, Some(constants))
            .map_err(|e| anyhow!("{key}: no such specialised function: {e}"))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{key}: makes no pipeline: {e}"))?;
        cache.insert(key, pso.clone());
        Ok(pso)
    }

    /// `ds4_gpu_encode_flash_attention_raw_heads`: decode attention over the
    /// RAW KV ring only, the `n_comp == 0` path.
    ///
    /// That path is what layers 0 and 1 always take — their compress ratio is 0,
    /// so they publish no compressed KV and there is nothing to gather — and it
    /// is also what every layer takes before enough positions exist to fill a
    /// compressed slot. Four dispatches: the f32 ring to f16, an optional pad
    /// when `n_raw` is not a multiple of 32, the vec kernel into a per-workgroup
    /// partial buffer, and the reduce that folds the partials into `heads`.
    ///
    /// `raw_kv` is the whole ring, `raw_cap` rows of `head_dim`, of which `n_raw`
    /// starting at `raw_start` are live. The ring is read in two pieces when it
    /// wraps, which is his ordering and is why the copy is split rather than one
    /// range.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_raw_heads(
        &self,
        q: &[f32],
        raw_kv: &[f32],
        n_raw: u32,
        raw_cap: u32,
        raw_start: u32,
        sinks: &[f32],
        n_head: u32,
        head_dim: u32,
    ) -> Result<Vec<f32>> {
        self.attention_decode_heads(
            q, raw_kv, n_raw, raw_cap, raw_start, &[], sinks, n_head, head_dim, false,
            None,
        )
    }

    /// `ds4_gpu_attention_decode_heads_tensor` with `n_comp > 0`: the MIXED
    /// path, attending over the raw ring AND the gathered compressed rows.
    ///
    /// `ds41_attention` calls it with `comp_kv_f16 = 0`, so the gathered rows
    /// are f32 and get converted on the way into the staged buffer, exactly
    /// like the ring. The two sources land back to back — raw first, then
    /// compressed — and from there everything downstream sees one key count,
    /// `n_raw + n_comp`.
    ///
    /// His fused staging kernel (`g_flash_kv_stage_f16_pipeline`) is gated on
    /// `ds4_gpu_device_name_contains("M3") || ("M5")` AND on the compressed
    /// rows already being f16, so on an M1 with f32 rows neither condition
    /// holds and the staging is the two component copies this reproduces.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_heads(
        &self,
        q: &[f32],
        raw_kv: &[f32],
        n_raw: u32,
        raw_cap: u32,
        raw_start: u32,
        comp_kv: &[f32],
        sinks: &[f32],
        n_head: u32,
        head_dim: u32,
            round: bool,
        gather: Option<GatherKv<'_>>,
    ) -> Result<Vec<f32>> {
        let cb = self.command_buffer_at("attention");
        let (obuf, out_len) = self.encode_attention_decode_heads(
            cb,
            q,
            None,
            raw_kv,
            None,
            n_raw,
            raw_cap,
            raw_start,
            comp_kv,
            sinks,
            n_head,
            head_dim,
            round,
            gather,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the raw-heads attention command buffer failed: {}", cb_error_text(cb));
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// `attention_decode_heads` with the raw-KV ring already on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_heads_dev(
        &self,
        q: &[f32],
        q_dev: Option<&metal::Buffer>,
        raw_kv: &[f32],
        raw_kv_dev: &metal::Buffer,
        n_raw: u32,
        raw_cap: u32,
        raw_start: u32,
        comp_kv: &[f32],
        sinks: &[f32],
        n_head: u32,
        head_dim: u32,
        round: bool,
        gather: Option<GatherKv<'_>>,
    ) -> Result<Vec<f32>> {
        let cb = self.command_buffer_at("attention");
        let (obuf, out_len) = self.encode_attention_decode_heads(
            cb, q, q_dev, raw_kv, Some(raw_kv_dev), n_raw, raw_cap, raw_start, comp_kv, sinks,
            n_head, head_dim, round, gather,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the raw-heads attention command buffer failed: {}", cb_error_text(cb));
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// Encode the decode attention into a command buffer the CALLER owns, and hand
    /// back the head rows as a device buffer rather than a host vector.
    ///
    /// The pair this exists for is `attention_output_then_after_attention`, which
    /// already encodes its three stages into one buffer. Unlike the router and the
    /// routed MoE -- whose expert slab has to read the selection on the host, so they
    /// can never share a submission -- there is no host work between these two: the
    /// 32768 floats of `heads` are produced here and consumed there, and the only
    /// thing the host did with them was copy them out and hand them straight back.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_decode_heads(
        &self,
        cb: &metal::CommandBufferRef,
        q: &[f32],
        q_dev: Option<&metal::Buffer>,
        raw_kv: &[f32],
        raw_kv_dev: Option<&metal::Buffer>,
        n_raw: u32,
        raw_cap: u32,
        raw_start: u32,
        comp_kv: &[f32],
        sinks: &[f32],
        n_head: u32,
        head_dim: u32,
            round: bool,
        gather: Option<GatherKv<'_>>,
    ) -> Result<(metal::Buffer, usize)> {
        // With `gather`, `comp_kv` is IGNORED ENTIRELY -- not for its contents
        // and not for its length, which comes from `ids.len()`. The chained
        // caller passes an empty slice, so nothing below may size a buffer or
        // a key count from it. (The router conversion got this wrong the other
        // way round and asked Metal for a zero-length buffer.)
        if gather.is_none() && comp_kv.len() % head_dim as usize != 0 {
            bail!("mixed heads: {} compressed floats is not whole rows", comp_kv.len());
        }
        let n_comp = match &gather {
            Some(g) => g.ids.len() as u32,
            None => (comp_kv.len() / head_dim as usize) as u32,
        };
        let comp_floats = n_comp as usize * head_dim as usize;
        let n_keys = n_raw + n_comp;
        if head_dim != 512 {
            bail!("his raw-heads encoder refuses head_dim {head_dim}; it is 512-only");
        }
        if n_head == 0 || n_raw == 0 || raw_cap < n_raw || raw_start >= raw_cap {
            bail!("raw heads: n_head={n_head} n_raw={n_raw} raw_cap={raw_cap} raw_start={raw_start}");
        }
        if q_dev.is_none() && q.len() != (n_head * head_dim) as usize {
            bail!("raw heads: {} q floats for {n_head} x {head_dim}", q.len());
        }
        if raw_kv_dev.is_none() && raw_kv.len() != (raw_cap * head_dim) as usize {
            bail!("raw heads: {} ring floats for {raw_cap} x {head_dim}", raw_kv.len());
        }
        if sinks.len() != n_head as usize {
            bail!("raw heads: {} sinks for {n_head} heads", sinks.len());
        }

        const NCPSG: u32 = 32;
        const NWG: u32 = 32;
        let nsg = flash_attn_vec_nsg(n_keys, NWG, NCPSG);
        let row_bytes = head_dim as u64 * 4;
        let row_bytes_f16 = head_dim as u64 * 2;
        let mask_bytes = n_keys as u64 * 2;
        let kv_bytes = n_keys as u64 * row_bytes_f16;
        let pad_bytes = 2 * NCPSG as u64 * row_bytes_f16 + NCPSG as u64 * 2;
        let nrows = n_head as u64;
        let tmp_bytes = nrows * head_dim as u64 * NWG as u64 * 4 + nrows * (2 * NWG as u64) * 4;

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let qbuf = match q_dev {
            Some(b) => b.clone(),
            None => mk(q),
        };
        let rawbuf = match raw_kv_dev {
            Some(b) => b.clone(),
            None => mk(raw_kv),
        };
        let sinkbuf = mk(sinks);
        // The mask is all zeros: decode attends every live key, and the causal
        // and window structure is already in which rows the ring holds.
        let maskbuf = self.out_buffer(mask_bytes.max(4), shared);
        unsafe { std::ptr::write_bytes(maskbuf.contents() as *mut u8, 0, mask_bytes as usize) };
        let kvbuf = self.out_buffer(kv_bytes, shared);
        let padbuf = self.out_buffer(pad_bytes, shared);
        let tmpbuf = self.out_buffer(tmp_bytes, shared);
        let out_len = (n_head * head_dim) as usize;
        let obuf = self.out_buffer((out_len * 4) as u64, shared);


        // 1. the ring's live rows, f32 to f16, tail then head so a wrap lands
        //    in position order.
        let tail_rows = (raw_cap - raw_start).min(n_raw);
        let head_rows = n_raw - tail_rows;
        let cpy = self.pipeline("kernel_cpy_contig_f32_f16_4")?;
        let cpy_max = cpy.max_total_threads_per_threadgroup() as u64;
        let mut encode_cpy = |src_off: u64, dst_off: u64, n: u32| {
            let work = ((n as u64) + 3) / 4;
            let mut nth = 32u64;
            while nth < work && nth < cpy_max {
                nth *= 2;
            }
            nth = nth.min(cpy_max).min(work).max(1);
            let groups = (work + nth - 1) / nth;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &cpy);
            enc.set_bytes(0, 4, &n as *const u32 as *const _);
            enc.set_buffer(1, Some(&rawbuf), src_off);
            enc.set_buffer(2, Some(&kvbuf), dst_off);
            self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        };
        if tail_rows > 0 {
            encode_cpy(raw_start as u64 * row_bytes, 0, tail_rows * head_dim);
        }
        if head_rows > 0 {
            encode_cpy(0, tail_rows as u64 * row_bytes_f16, head_rows * head_dim);
        }

        // 1b. the gathered compressed rows, f32 to f16, straight after the
        // raw ones. His `ds4_gpu_encode_copy_to_f16_1d` with `src_is_f16`
        // false is the same `kernel_cpy_contig_f32_f16_4` the ring takes, over
        // `n_comp * head_dim` elements in one go rather than row by row.
        if n_comp != 0 {
            // Either the gather's own output buffer, encoded above in THIS
            // command buffer, or a host upload when no gather was handed in.
            let compbuf = match &gather {
                Some(g) => self.encode_gather_kv(cb, g.source, g.ids, g.source_rows)?,
                None => mk(comp_kv),
            };
            let work = (comp_floats as u64 + 3) / 4;
            let mut nth = 32u64;
            while nth < work && nth < cpy_max.min(256) {
                nth *= 2;
            }
            let groups = (work + nth - 1) / nth;
            let n = comp_floats as u32;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &cpy);
            enc.set_bytes(0, 4, &n as *const u32 as *const _);
            enc.set_buffer(1, Some(&compbuf), 0);
            enc.set_buffer(2, Some(&kvbuf), n_raw as u64 * row_bytes_f16);
            self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }

        // 2. the pad, only when the KEY COUNT does not fill whole 32-key
        // chunks -- raw plus compressed, not raw alone.
        let needs_pad = n_keys % NCPSG != 0;
        if needs_pad {
            let pad_args = FlashPadArgs {
                ne11: n_keys as i32,
                ne_12_2: 1,
                ne_12_3: 1,
                nb11: row_bytes_f16,
                nb12: n_keys as u64 * row_bytes_f16,
                nb13: n_keys as u64 * row_bytes_f16,
                nb21: row_bytes_f16,
                nb22: n_keys as u64 * row_bytes_f16,
                nb23: n_keys as u64 * row_bytes_f16,
                ne31: 1,
                ne32: 1,
                ne33: 1,
                nb31: mask_bytes,
                nb32: mask_bytes,
                nb33: mask_bytes,
            };
            let pso = self.specialised(
                "kernel_flash_attn_ext_pad",
                &[(100, true)],
                &[(125, NCPSG as i32)],
            )?;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<FlashPadArgs>() as u64,
                &pad_args as *const FlashPadArgs as *const _,
            );
            enc.set_buffer(1, Some(&kvbuf), 0);
            enc.set_buffer(2, Some(&kvbuf), 0);
            enc.set_buffer(3, Some(&maskbuf), 0);
            enc.set_buffer(4, Some(&padbuf), 0);
            self.counted_dispatch(enc, 
                MTLSize::new(NCPSG as u64, 1, 1),
                MTLSize::new(32, 1, 1),
            );
            enc.end_encoding();
        }

        // 3. the vec kernel, one workgroup slice per z.
        let vec_args = FlashVecArgs {
            ne01: 1,
            ne02: n_head as i32,
            ne03: 1,
            nb01: n_head as u64 * row_bytes,
            nb02: row_bytes,
            nb03: n_head as u64 * row_bytes,
            ne11: n_keys as i32,
            ne_12_2: 1,
            ne_12_3: 1,
            ns10: head_dim as i32,
            nb11: row_bytes_f16,
            nb12: n_keys as u64 * row_bytes_f16,
            nb13: n_keys as u64 * row_bytes_f16,
            ns20: head_dim as i32,
            nb21: row_bytes_f16,
            nb22: n_keys as u64 * row_bytes_f16,
            nb23: n_keys as u64 * row_bytes_f16,
            ne31: 1,
            ne32: 1,
            ne33: 1,
            nb31: mask_bytes,
            nb32: mask_bytes,
            nb33: mask_bytes,
            ne1: n_head as i32,
            ne2: 1,
            ne3: 1,
            scale: 1.0 / (head_dim as f32).sqrt(),
            ..Default::default()
        };
        let vec = self.specialised(
            "kernel_flash_attn_ext_vec_f16_dk512_dv512",
            // has_mask, has_sinks, has_bias, has_scap, has_kvpad, shared_kvpad
            &[(400, true), (401, true), (402, false), (403, false), (404, needs_pad), (405, false)],
            &[
                (420, head_dim as i32),
                (421, head_dim as i32),
                (422, nsg as i32),
                (423, NWG as i32),
            ],
        )?;
        let shared_elems = (align_up(head_dim as u64, 128) + 4 * NCPSG as u64
            + 2 * align_up(head_dim as u64, 128))
            * nsg as u64;
        let shared_bytes = align_up(shared_elems * 2, 16);
        let width = 32 * nsg as u64;
        let max = vec.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("the flash-attn vec pipeline caps at {max} and his host sends {width}");
        }
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &vec);
        enc.set_bytes(
            0,
            std::mem::size_of::<FlashVecArgs>() as u64,
            &vec_args as *const FlashVecArgs as *const _,
        );
        enc.set_buffer(1, Some(&qbuf), 0);
        enc.set_buffer(2, Some(&kvbuf), 0);
        enc.set_buffer(3, Some(&kvbuf), 0);
        enc.set_buffer(4, Some(&maskbuf), 0);
        enc.set_buffer(5, Some(&sinkbuf), 0);
        enc.set_buffer(6, Some(&padbuf), 0);
        enc.set_buffer(7, Some(&tmpbuf), 0);
        enc.set_threadgroup_memory_length(0, shared_bytes);
        self.counted_dispatch(enc, 
            MTLSize::new(1, n_head as u64, NWG as u64),
            MTLSize::new(32, nsg as u64, 1),
        );
        enc.end_encoding();

        // 4. the reduce over the NWG partials.
        let reduce = self
            .specialised("kernel_flash_attn_ext_vec_reduce", &[], &[(500, head_dim as i32), (501, NWG as i32)])?;
        let nrows_i = nrows as i32;
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &reduce);
        enc.set_bytes(0, 4, &nrows_i as *const i32 as *const _);
        enc.set_buffer(1, Some(&tmpbuf), 0);
        enc.set_buffer(2, Some(&obuf), 0);
        self.counted_dispatch(enc, 
            MTLSize::new(nrows, 1, 1),
            MTLSize::new(32 * NWG as u64, 1, 1),
        );
        enc.end_encoding();

        if round {
            self.encode_bf16(cb, &obuf, out_len as u64)?;
        }
        Ok((obuf, out_len))
    }
}

/// `ds4_gpu_mul_mv_id_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MulMvIdArgs {
    pub nei0: i32,
    pub nei1: i32,
    pub nbi1: u64,
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub ne10: i32,
    pub ne11: i32,
    pub ne12: i32,
    pub ne13: i32,
    pub nb10: u64,
    pub nb11: u64,
    pub nb12: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub nb1: u64,
    pub nr0: i32,
    pub tp_rank: i32,
    pub tp_world: i32,
    pub tp_addend: i32,
    pub tp_expert_base: i32,
}

impl V41Bridge {
    /// `ds4_gpu_attention_output_low_q8_tensor`: the BLOCK-DIAGONAL first half of
    /// the attention output projection.
    ///
    /// `attn_output_a` is one Q8_0 weight holding `n_groups` independent blocks.
    /// Group j reads group j of the heads (`group_dim` floats) and writes group
    /// j of `low` (`rank` floats); nothing crosses a group. V4.1 uses 8 groups
    /// of 8 heads, so `group_dim` is 4096 and `rank` 1024.
    ///
    /// The dispatch convention matters and his own comment says why: for Q8_0,
    /// one `nr0`-row group is split across ALL `nsg` simdgroups, so a threadgroup
    /// covers `nr0` rows — not `nr0 * nsg` as the Q4_K family does. Using the
    /// Q4 stride leaves `(nsg-1)/nsg` of the output rows never written, and the
    /// buffer keeps whatever was in it.
    pub fn attention_output_low_q8(
        &self,
        weight: &[u8],
        group_dim: u32,
        rank: u32,
        n_groups: u32,
        heads: &[f32],
            round: bool,
    ) -> Result<Vec<f32>> {
        if group_dim == 0 || rank == 0 || n_groups == 0 || group_dim % 32 != 0 {
            bail!("attn out low: group_dim={group_dim} rank={rank} n_groups={n_groups}");
        }
        if heads.len() != (n_groups * group_dim) as usize {
            bail!("attn out low: {} head floats for {n_groups} x {group_dim}", heads.len());
        }
        let row_a_bytes = (group_dim as u64 / 32) * 34;
        let want = n_groups as u64 * rank as u64 * row_a_bytes;
        if weight.len() as u64 != want {
            bail!("attn out low: {} weight bytes, want {want}", weight.len());
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let hbuf = self.counted_buffer_with_data(
            heads.as_ptr() as *const _,
            (heads.len() * 4) as u64,
            shared,
        );
        let out_len = (n_groups * rank) as usize;
        let obuf = self.out_buffer((out_len * 4) as u64, shared);

        let cb = self.command_buffer_at("attn_out_low_q8");
        self.encode_attn_out_low_q8(
            cb, weight, group_dim, rank, n_groups, &hbuf, &obuf, round,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the attention output low command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// The grouped K-quant projection's DISPATCHES, with no command buffer of
    /// its own. Eight of them, one per output group, differing only in buffer
    /// offsets.
    #[allow(clippy::too_many_arguments)]
    fn encode_matmul_qk_grouped(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        ty: GgmlType,
        groups: u32,
        group_dim: u32,
        rank: u32,
        xbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
    ) -> Result<()> {
        let host_name = match ty {
            GgmlType::Q6_K => "laguna_q6_K_matmul_f32",
            GgmlType::Q5_K => "laguna_q5_K_matvec_f32",
            other => bail!("encode_matmul_qk_grouped: {other:?} is not a K-quant matvec"),
        };
        let row_bytes = MoeExpertQuant::row_bytes(ty, group_dim)?;
        let stride = rank as u64 * row_bytes;
        // ONE dispatch for all groups when the kernel exists and the row count
        // divides evenly. Each threadgroup covers rows [row0, row0+4); the
        // grouped kernel derives `group = row0 / rank` and reads that group's
        // slice of the input, so a row's dequant and sum are the ungrouped
        // kernel's, byte for byte -- measured bit-identical against the loop
        // below in tests/v41_q5k_microbench.rs, 0 of 8192 rows differing.
        if matches!(ty, GgmlType::Q5_K)
            && rank % 4 == 0
            && std::env::var("DS4_V41_GROUPED_Q5K").as_deref() != Ok("0")
        {
            // With `round`, the BF16 round rides in the kernel's epilogue and
            // the separate pass is dropped -- one dispatch fewer a call.
            let kernel = if round {
                "laguna_q5_K_matvec_fast_r_f32"
            } else {
                "laguna_q5_K_matvec_fast_f32"
            };
            let pso = self.ours_pipeline(kernel)?;
            const NSG: u64 = 2;
            const NR0: u64 = 2;
            let width = 32 * NSG;
            let max = pso.max_total_threads_per_threadgroup() as u64;
            if width > max {
                bail!("grouped q5_K caps at {max} threads and this dispatch sends {width}");
            }
            let (wbuf, w_off) = self.weight_buffer(weight);
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &pso);
            enc.set_buffer(0, Some(&wbuf), w_off);
            enc.set_buffer(1, Some(xbuf), 0);
            enc.set_buffer(2, Some(obuf), 0);
            for (i, v) in [group_dim, groups * rank, 1u32].iter().enumerate() {
                enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
            }
            enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
            enc.set_bytes(7, 4, &rank as *const u32 as *const _);
            let tg = (groups as u64 * rank as u64) / (NSG * NR0);
            self.counted_dispatch(enc, MTLSize::new(tg, 1, 1), MTLSize::new(width, 1, 1));
            enc.end_encoding();
            // `round` was carried by the kernel; nothing to append.
            return Ok(());
        }
        let pso = self.ours_pipeline(host_name)?;
        const NSG: u64 = 2;
        const NR0: u64 = 2;
        let width = 32 * NSG;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("{host_name} caps at {max} threads and this dispatch sends {width}");
        }
        let (wbuf, w_off) = self.weight_buffer(weight);
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        let n_tokens: u32 = 1;
        for gi in 0..groups as u64 {
            enc.set_buffer(0, Some(&wbuf), w_off + gi * stride);
            enc.set_buffer(1, Some(xbuf), gi * group_dim as u64 * 4);
            enc.set_buffer(2, Some(obuf), gi * rank as u64 * 4);
            for (i, v) in [group_dim, rank, n_tokens].iter().enumerate() {
                enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
            }
            enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
            let tg = (rank as u64 + NSG * NR0 - 1) / (NSG * NR0);
            self.counted_dispatch(enc, MTLSize::new(tg, 1, 1), MTLSize::new(width, 1, 1));
        }
        enc.end_encoding();
        if round {
            self.encode_bf16(cb, obuf, (groups * rank) as u64)?;
        }
        Ok(())
    }

    /// The fused Q8_0 low-rank projection's DISPATCH, with no command buffer of
    /// its own.
    #[allow(clippy::too_many_arguments)]
    fn encode_attn_out_low_q8(
        &self,
        cb: &metal::CommandBufferRef,
        weight: &[u8],
        group_dim: u32,
        rank: u32,
        n_groups: u32,
        hbuf: &metal::Buffer,
        obuf: &metal::Buffer,
        round: bool,
    ) -> Result<()> {
        let row_a_bytes = (group_dim as u64 / 32) * 34;
        let args = MulMvIdArgs {
            nei0: n_groups as i32,
            nei1: 1,
            nbi1: 0,
            ne00: group_dim as i32,
            ne01: rank as i32,
            ne02: n_groups as i32,
            nb00: 34,
            nb01: row_a_bytes,
            nb02: rank as u64 * row_a_bytes,
            ne10: group_dim as i32,
            ne11: n_groups as i32,
            ne12: 1,
            ne13: 1,
            nb10: 4,
            nb11: group_dim as u64 * 4,
            nb12: n_groups as u64 * group_dim as u64 * 4,
            ne0: rank as i32,
            ne1: n_groups as i32,
            nb1: rank as u64 * 4,
            nr0: 2,
            ..Default::default()
        };
        let nsg: i16 = 4;
        let pso = self.mv_pipeline("kernel_dsv4_attn_out_low_q8_0_f32", nsg)?;
        let (wbuf, w_off) = self.weight_buffer(weight);
        // Q8_0 convention: a threadgroup covers nr0 rows, NOT nr0 * nsg.
        let rows_per_group = args.nr0 as u64;
        let row_groups = (rank as u64 + rows_per_group - 1) / rows_per_group;
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<MulMvIdArgs>() as u64,
            &args as *const MulMvIdArgs as *const _,
        );
        enc.set_buffer(1, Some(&wbuf), w_off);
        enc.set_buffer(2, Some(hbuf), 0);
        enc.set_buffer(3, Some(obuf), 0);
        enc.set_threadgroup_memory_length(0, 32 * 2 * 4);
        self.counted_dispatch(enc, 
            MTLSize::new(row_groups, 1, n_groups as u64),
            MTLSize::new(32, nsg as u64, 1),
        );
        enc.end_encoding();
        if round {
            self.encode_bf16(cb, obuf, (n_groups * rank) as u64)?;
        }
        Ok(())
    }

    /// The inverse rope, the low-rank projection and the output projection, in
    /// ONE command buffer.
    ///
    /// `ds41_attention_output` is strictly linear: the attention's head output
    /// is roped back, projected down to `n_out_group * n_lora_o`, and projected
    /// up to `n_embd`. Three command buffers became one, and `heads` -- 32768
    /// floats -- stops making a round trip it was making only so the host could
    /// hand the same values straight back.
    ///
    /// Both `low` and `block` are returned because the walk taps both; they come
    /// off the device once the single buffer completes.
    ///
    /// DS4_V41_FUSED_ATTN_OUT=0 runs the three separately.
    #[allow(clippy::too_many_arguments)]
    /// The attention output, the HC expand and the `ds41_hc_mix` chain, in ONE
    /// command buffer.
    ///
    /// `ds41_attention_output` feeds `ds41_graph_after_attention` directly: the
    /// output projection's `block` is the expand's input, and nothing on the
    /// host reads it in between except the debug taps. So the whole run from
    /// the roped heads to `ffn_norm` is one submission, with `block` and the
    /// expand's `after_attn` both staying in device buffers across two stage
    /// boundaries.
    ///
    /// Five things are still read back, because the taps want `low` and `block`
    /// and the host genuinely needs the other three -- `after_attn` for
    /// `round_then_expand` once the router returns, and the split and norm for
    /// the MoE. A readback is a `memcpy` from shared memory, not a round trip;
    /// the command buffer is what this saves.
    ///
    /// `DS4_V41_PHASE_ATTN_OUT=0` runs the attention output and the pair after
    /// it as two submissions from the same binary.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_output_then_after_attention(
        &self,
        heads: &mut [f32],
        head_dim: u32,
        n_head: u32,
        pos: u32,
        il: u32,
        compressed: bool,
        low: AttnOutLow<'_>,
        b_weight: &[u8],
        b_kind: PlainWeight,
        b_in: u32,
        b_out: u32,
        residual_hc: &[f32],
        attn_split: &[f32],
        mix_weight: &[u8],
        mix_kind: PlainWeight,
        scale: &[f32],
        base: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        norm_eps: f32,
        // With `heads_from`, the attention is encoded into THIS command buffer and
        // `heads` is IGNORED ENTIRELY -- not for its contents and not for its length,
        // which comes from the attention's own output extent. The chained caller
        // passes an empty slice, so nothing below may size a buffer from it.
        heads_from: Option<AttentionDecode<'_>>,
        // The router, encoded into this same buffer. `ffn_norm` is handed over on the
        // device; the selection comes back in the sixth return value.
        router_after: Option<RouterAfter<'_>>,
        // The split the output chain's HC sum reads, when the caller has it on
        // the device. `None` falls back to uploading `attn_split`.
        split_dev: Option<&metal::Buffer>,
        // The project's uncommitted command buffer, when the caller chained the
        // two stages. This function commits and waits it.
        cb_in: Option<metal::CommandBuffer>,
    ) -> Result<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<RouterSelectionHandle>,
        // The chained caller's read-back handle. `None` when this call read the five
        // vectors itself; `Some` when it handed the buffer over unsubmitted, in which
        // case the caller waits on that buffer and then calls `read_after_attn` on this.
        Option<AttnAfterBuffers>,
        // The caller's command buffer, handed back when it is still OPEN. `cb_in` is
        // owned, so dropping it here would discard an uncommitted buffer silently; the
        // caller is the only one who can commit it after it has read the selection.
        Option<metal::CommandBuffer>,
    )> {
        // Unfused, and the only path when the mix weight is not F32, matching
        // `expand_then_mix_norm`'s own fallback condition.
        if !phase_on(PHASE_ATTN_OUT)
            || mix_kind != PlainWeight::F32
        {
            // LOUD rather than silent: this path needs the head rows on the host, and
            // a chained caller has none. Falling through would read an empty slice and
            // compute a wrong answer that every shape check passes.
            if heads_from.is_some() || router_after.is_some() {
                bail!(
                    "attn out + after: a stage was chained in but the output chain is \
                     unfused (PHASE_ATTN_OUT off, or a {mix_kind:?} mix weight), and that \
                     path has neither device heads to read nor a buffer to encode into"
                );
            }
            let (lo, block) = self.attention_output_chain(
                heads, head_dim, n_head, pos, compressed, low, b_weight, b_kind, b_in, b_out,
            )?;
            // `expand_then_mix_norm` takes the split on the HOST, but a chained
            // caller (`need_host == false`) leaves `attn_split` empty on purpose and
            // hands the row over in `split_dev` instead. It must NOT be read back
            // here: doing that settles the row on the host purely to upload it
            // again, which is the round trip the merge exists to remove, and a
            // previous attempt that did exactly that moved 129280 of 129280 floats.
            // The device buffer is passed straight through instead, and the
            // expand+mix consumes it with `encode_hc_expand` /
            // `encode_hc_mix_norm(gates_dev)`.
            let (after, sp, nm) = self.expand_then_mix_norm(
                &block,
                residual_hc,
                attn_split,
                split_dev,
                mix_weight,
                mix_kind,
                scale,
                base,
                attn_split,
                norm_weight,
                n_embd,
                n_hc,
                sinkhorn_iters,
                hc_eps,
                norm_eps,
                true,
                true,
            )?;
            return Ok((lo, block, after, sp, nm, None, None, cb_in));
        }

        let hc_values = (n_hc * n_embd) as usize;
        if residual_hc.len() != hc_values {
            bail!("attn out + after: {} residual floats for {n_hc} x {n_embd}", residual_hc.len());
        }
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        // With the split already on the device the host copy may be empty: it is
        // only validated when it is the thing the gates will come from.
        if split_dev.is_none() && attn_split.len() != mix_hc {
            bail!("attn out + after: {} split floats for a {mix_hc}-wide row", attn_split.len());
        }
        if n_hc != 4 {
            bail!("attn out + after: only the n_hc == 4 expand kernel is ported, not {n_hc}");
        }
        if b_out != n_embd {
            bail!("attn out + after: the block is {b_out} wide but n_embd is {n_embd}");
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let rbuf = mk(residual_hc);
        let sbuf = match split_dev {
            Some(b) => b.clone(),
            None => mk(attn_split),
        };
        let expanded = self.out_buffer((hc_values * 4) as u64, shared);

        // The buffer the whole chain is encoded into. When the caller hands one in it is
        // used as-is; otherwise one is opened here. Either way the function OWNS it and
        // must hand it back on the chained path -- an `Option` that is `None` for the
        // internally-opened case is what let the chain be encoded into a buffer nobody
        // ever committed, so the router read back uninitialised memory (`1048575999`,
        // the signature `RouterBuffers::read_back` warns about) while a layer that
        // settled on the host was correct.
        let owned_cb: Option<metal::CommandBuffer> = Some(match cb_in {
            Some(c) => c,
            // `to_owned` retains the same underlying buffer the borrow points at, so
            // `cb` below and the value handed back are one object, not two.
            None => self.command_buffer_at("attn_out_chain").to_owned(),
        });
        let cb: &metal::CommandBufferRef = owned_cb
            .as_ref()
            .expect("the chain always has an owned command buffer");
        // Stage ZERO, when the caller chained it: the attention itself, writing the
        // head rows into a buffer stage one reads on the device. This is the whole
        // saving -- one submission where there were two -- and it is why
        // `encode_attention_decode_heads` exists.
        let (hbuf, heads_len) = match heads_from {
            Some(a) => self.encode_attention_decode_heads(
                cb,
                a.q,
                a.q_dev,
                a.raw_kv,
                a.raw_kv_dev,
                a.n_raw,
                a.raw_cap,
                a.raw_start,
                a.comp_kv,
                a.sinks,
                a.n_head,
                a.head_dim,
                a.round,
                a.gather,
            )?,
            None => (
                self.counted_buffer_with_data(
                    heads.as_ptr() as *const _,
                    (heads.len() * 4) as u64,
                    MTLResourceOptions::StorageModeShared,
                ),
                heads.len(),
            ),
        };
        // Stage one: heads -> low -> block. `bbuf` is never uploaded.
        let (lbuf, bbuf, low_len) = self.encode_attention_output(
            cb,
            &hbuf,
            heads_len,
            head_dim,
            n_head,
            pos,
            compressed,
            low,
            b_weight,
            b_kind,
            b_in,
            b_out,
        )?;
        // Stage two reads the block the projection just wrote. Each stage opens
        // its own compute encoder, which is what orders them -- dispatches
        // inside ONE encoder would not be ordered.
        self.encode_hc_expand(cb, &bbuf, &rbuf, &sbuf, &expanded, n_embd, n_hc, true)?;
        // Stage three reads the expand's output. ATTN_SPLIT is the sum's gates
        // here, not the ffn split, which is upstream's behaviour.
        let (splitbuf, obuf) = self.encode_hc_mix_norm(
            cb,
            &expanded,
            hc_values,
            mix_weight,
            scale,
            base,
            attn_split,
            norm_weight,
            n_embd,
            n_hc,
            sinkhorn_iters,
            hc_eps,
            norm_eps,
            true,
            split_dev,
        )?;
        // Stage four, when the caller chained it: the router, whose logits matvec is
        // the only consumer of the `ffn_norm` the mix+norm just wrote. `obuf` goes
        // over as `x_dev`, so nothing crosses the host.
        let mut router_bufs = match router_after {
            None => None,
            Some(r) => Some(self.encode_router_select(
                cb,
                &[],
                r.bias,
                r.n_expert_used,
                r.expert_weight_scale,
                Some(RouterLogits {
                    weight: r.gate_inp,
                    kind: r.kind,
                    in_dim: n_embd,
                    n_expert: r.n_expert,
                    x: &[],
                    x_dev: Some(&obuf),
                }),
            )?),
        };
        let want_host_on_attn = crate::v41_step::host_settle_on_attention(il, pos);
        // DS4_V41_BATCH_CHAIN: the batched walk asks for the five vectors to stay on
        // the device even without a chained router, so every slot's output chain
        // can ride one carrier that the walk commits once at the layer boundary.
        // Only the commit moves; the encoded kernels are the same either way.
        let defer = after_attn_deferred();
        let want_host = !defer && (router_bufs.is_none() || want_host_on_attn);
        // When the caller chained the router in, the selection is its whole product and
        // the five f32 vectors below have no consumer: the caller takes them for
        // `tap.see` and drops them in the same breath. Read back only when nothing
        // chained, so the host still holds the rows the served path needs.
        //
        // This is an interlock, not a speed-up. `host_settle_on_attention` rejects the
        // chained router, so `router_after` and that flag are never both set; asserting
        // it here makes the day someone changes that a loud failure instead of a
        // silently wrong token.
        debug_assert!(
            !(router_bufs.is_some() && want_host_on_attn),
            "the chained router and the host settle are mutually exclusive: the settle \
             needs the whole command buffer submitted and the chain has not committed yet"
        );
        if want_host {
            cb.commit();
            self.wait_and_charge_gpu(&cb);
            if cb.status() == metal::MTLCommandBufferStatus::Error {
                bail!("the attention-output + after-attention command buffer failed");
            }
            let mut lo = vec![0.0f32; low_len];
            let mut block = vec![0.0f32; b_out as usize];
            let mut after = vec![0.0f32; hc_values];
            let mut sp = vec![0.0f32; mix_hc];
            let mut nm = vec![0.0f32; n_embd as usize];
            unsafe {
                std::ptr::copy_nonoverlapping(lbuf.contents() as *const f32, lo.as_mut_ptr(), low_len);
                std::ptr::copy_nonoverlapping(
                    bbuf.contents() as *const f32,
                    block.as_mut_ptr(),
                    block.len(),
                );
                std::ptr::copy_nonoverlapping(
                    expanded.contents() as *const f32,
                    after.as_mut_ptr(),
                    after.len(),
                );
                std::ptr::copy_nonoverlapping(
                    splitbuf.contents() as *const f32,
                    sp.as_mut_ptr(),
                    sp.len(),
                );
                std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, nm.as_mut_ptr(), nm.len());
            }
            Ok((
                lo,
                block,
                after,
                sp,
                nm,
                // The COMMITTING path reads here, so this is the readback the
                // counted `resolve_counted` never sees -- the first version of
                // this instrument charged only the Deferred arm and reported
                // ZERO readbacks on a real step, which the census's own
                // unconditional check exposed.
                router_bufs.map(|b| {
                    let t0 = std::time::Instant::now();
                    let (sel, n) = b.read_back_counted();
                    self.charge_readback(n, t0.elapsed().as_nanos() as u64);
                    RouterSelectionHandle::Ready(sel)
                }),
                None,
                None,
            ))
        } else {
            // Nothing on the host reads these five, so return them empty and hand the
            // UNSUBMITTED buffer to the caller. It chains the MoE behind it, and the
            // layer pays one submission where it paid two. The buffers stay alive
            // through `router_bufs` and the caller's own handles.
            //
            // The selection is the one thing the caller cannot do without, so the
            // router's read-back rides the caller's first wait rather than one of ours.
            let sel = router_bufs.take().map(|b| b.take_selection());
            Ok((
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                sel,
                Some(AttnAfterBuffers {
                    low_len,
                    low: lbuf,
                    block_len: b_out as usize,
                    block: bbuf,
                    after_len: hc_values,
                    after: expanded,
                    split_len: mix_hc,
                    split: splitbuf,
                    norm_len: n_embd as usize,
                    norm: obuf,
                }),
                // Still unsubmitted: the router and the whole after-attention chain are
                // encoded into it. Returning it is not a convenience -- `cb_in` is owned,
                // so a `None` here drops an open command buffer, and Metal neither
                // commits nor reports it. That is how a selection read back as zeros on
                // one layer and garbage on the next, while the layer beside it, which
                // settled on the host, was right.
                owned_cb,
            ))
        }
    }

    /// Encode the inverse rope, the low-rank projection and `attn_output_b`
    /// into `cb`, returning the low and block buffers and the low length.
    ///
    /// Extracted so a caller can keep going in the same command buffer.
    /// `attention_output_chain` is its only single-dispatch caller and
    /// `attention_output_then_after_attention` chains the HC expand and mix
    /// behind it, so there is one copy of these validations -- which matters
    /// because `low_len != b_in` is the check that stops the output projection
    /// reading past its input.
    #[allow(clippy::too_many_arguments)]
    /// `hbuf` holds `heads_len` f32 head rows and is MUTATED IN PLACE by the inverse
    /// rope before the low projection reads it. It used to be a `&[f32]` uploaded here;
    /// it is a buffer so that `encode_attention_decode_heads` can hand its own output
    /// straight over without the 32768 floats making a round trip through the host.
    /// `heads_len` is passed rather than derived from `hbuf.length()`, which is the
    /// ALLOCATION and not the meaningful extent.
    fn encode_attention_output(
        &self,
        cb: &metal::CommandBufferRef,
        hbuf: &metal::Buffer,
        heads_len: usize,
        head_dim: u32,
        n_head: u32,
        pos: u32,
        compressed: bool,
        low: AttnOutLow<'_>,
        b_weight: &[u8],
        b_kind: PlainWeight,
        b_in: u32,
        b_out: u32,
    ) -> Result<(metal::Buffer, metal::Buffer, usize)> {
        let args = Self::rope_args(heads_len, head_dim, n_head, pos, compressed, true)?;
        let low_len = match low {
            AttnOutLow::FusedQ8 { group_dim, rank, n_groups, weight } => {
                if group_dim == 0 || rank == 0 || n_groups == 0 || group_dim % 32 != 0 {
                    bail!("attn out low: group_dim={group_dim} rank={rank} n_groups={n_groups}");
                }
                if heads_len != (n_groups * group_dim) as usize {
                    bail!("attn out low: {heads_len} head floats for {n_groups} x {group_dim}");
                }
                let want = n_groups as u64 * rank as u64 * (group_dim as u64 / 32) * 34;
                if weight.len() as u64 != want {
                    bail!("attn out low: {} weight bytes, want {want}", weight.len());
                }
                (n_groups * rank) as usize
            }
            AttnOutLow::Grouped { weight, ty, groups, group_dim, rank } => {
                if groups == 0 || rank == 0 {
                    bail!("matmul_qk_grouped: groups={groups} rank={rank}");
                }
                if heads_len != (groups * group_dim) as usize {
                    bail!(
                        "matmul_qk_grouped: {heads_len} inputs for {groups} groups of \
                         {group_dim}"
                    );
                }
                let stride = rank as u64 * MoeExpertQuant::row_bytes(ty, group_dim)?;
                if (weight.len() as u64) < groups as u64 * stride {
                    bail!("matmul_qk_grouped: {} weight bytes, want {}", weight.len(), groups as u64 * stride);
                }
                (groups * rank) as usize
            }
        };
        if low_len != b_in as usize {
            bail!("attention output: the low projection makes {low_len}, not {b_in}");
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let lbuf = self.out_buffer((low_len * 4) as u64, shared);
        let bbuf = self.out_buffer((b_out as usize * 4) as u64, shared);

        self.encode_rope(cb, hbuf, &args, n_head)?;
        match low {
            AttnOutLow::FusedQ8 { weight, group_dim, rank, n_groups } => self
                .encode_attn_out_low_q8(
                    cb, weight, group_dim, rank, n_groups, hbuf, &lbuf, true,
                )?,
            AttnOutLow::Grouped { weight, ty, groups, group_dim, rank } => self
                .encode_matmul_qk_grouped(
                    cb, weight, ty, groups, group_dim, rank, hbuf, &lbuf, true,
                )?,
        }
        self.encode_matmul_plain(cb, b_weight, b_kind, b_in, b_out, &lbuf, &bbuf, true)?;
        Ok((lbuf, bbuf, low_len))
    }

    /// Encode attention decode + inverse rope + low-rank projection, WITHOUT the
    /// O_proj matvec. Used by BATCH_ATTN_OUT to collect per-slot low buffers
    /// before a single batched O_proj.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_attention_low_only(
        &self,
        cb: &metal::CommandBufferRef,
        heads_from: AttentionDecode<'_>,
        head_dim: u32,
        n_head: u32,
        pos: u32,
        compressed: bool,
        low: AttnOutLow<'_>,
        b_in: u32,
    ) -> Result<(metal::Buffer, usize)> {
        let (hbuf, heads_len) = self.encode_attention_decode_heads(
            cb,
            heads_from.q,
            heads_from.q_dev,
            heads_from.raw_kv,
            heads_from.raw_kv_dev,
            heads_from.n_raw,
            heads_from.raw_cap,
            heads_from.raw_start,
            heads_from.comp_kv,
            heads_from.sinks,
            heads_from.n_head,
            heads_from.head_dim,
            heads_from.round,
            heads_from.gather,
        )?;
        let args = Self::rope_args(heads_len, head_dim, n_head, pos, compressed, true)?;
        let low_len = match low {
            AttnOutLow::FusedQ8 { n_groups, rank, .. } => (n_groups * rank) as usize,
            AttnOutLow::Grouped { groups, rank, .. } => (groups * rank) as usize,
        };
        if low_len != b_in as usize {
            bail!("attention_low_only: low projection makes {low_len}, not {b_in}");
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let lbuf = self.out_buffer((low_len * 4) as u64, shared);
        self.encode_rope(cb, &hbuf, &args, n_head)?;
        match low {
            AttnOutLow::FusedQ8 { weight, group_dim, rank, n_groups } => self
                .encode_attn_out_low_q8(cb, weight, group_dim, rank, n_groups, &hbuf, &lbuf, true)?,
            AttnOutLow::Grouped { weight, ty, groups, group_dim, rank } => self
                .encode_matmul_qk_grouped(cb, weight, ty, groups, group_dim, rank, &hbuf, &lbuf, true)?,
        }
        Ok((lbuf, low_len))
    }

    /// Encode HC expand (from a block at an offset) + mix_norm + router.
    /// The second half of `attention_output_then_after_attention`, for use with
    /// BATCH_ATTN_OUT after the batched O_proj has written a stacked block buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_output_continuation(
        &self,
        cb: &metal::CommandBufferRef,
        bbuf: &metal::Buffer,
        bbuf_offset: u64,
        residual_hc: &[f32],
        split_dev: &metal::Buffer,
        mix_weight: &[u8],
        scale: &[f32],
        base: &[f32],
        norm_weight: &[f32],
        n_embd: u32,
        n_hc: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        norm_eps: f32,
        router_after: Option<RouterAfter<'_>>,
    ) -> Result<OutputContinuationBuffers> {
        let hc_values = (n_hc * n_embd) as usize;
        let shared = MTLResourceOptions::StorageModeShared;
        let rbuf = self.counted_buffer_with_data(
            residual_hc.as_ptr() as *const _,
            (residual_hc.len() * 4) as u64,
            shared,
        );
        let expanded = self.out_buffer((hc_values * 4) as u64, shared);
        self.encode_hc_expand_n(
            cb, bbuf, bbuf_offset, &rbuf, split_dev, &expanded, n_embd, n_hc, true, 1,
        )?;
        let (splitbuf, obuf) = self.encode_hc_mix_norm(
            cb, &expanded, hc_values, mix_weight, scale, base,
            &[], norm_weight, n_embd, n_hc, sinkhorn_iters, hc_eps, norm_eps,
            true, Some(split_dev),
        )?;
        let router_bufs = match router_after {
            None => None,
            Some(r) => Some(self.encode_router_select(
                cb,
                &[],
                r.bias,
                r.n_expert_used,
                r.expert_weight_scale,
                Some(RouterLogits {
                    weight: r.gate_inp,
                    kind: r.kind,
                    in_dim: n_embd,
                    n_expert: r.n_expert,
                    x: &[],
                    x_dev: Some(&obuf),
                }),
            )?),
        };
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        Ok(OutputContinuationBuffers {
            expanded,
            after_len: hc_values,
            splitbuf,
            split_len: mix_hc,
            obuf,
            norm_len: n_embd as usize,
            router_bufs,
        })
    }

    pub fn attention_output_chain(
        &self,
        heads: &mut [f32],
        head_dim: u32,
        n_head: u32,
        pos: u32,
        compressed: bool,
        low: AttnOutLow<'_>,
        b_weight: &[u8],
        b_kind: PlainWeight,
        b_in: u32,
        b_out: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if std::env::var("DS4_V41_FUSED_ATTN_OUT").as_deref() == Ok("0") {
            self.rope(heads, head_dim, n_head, pos, compressed, true)?;
            let lo = match low {
                AttnOutLow::FusedQ8 { weight, group_dim, rank, n_groups } => self
                    .attention_output_low_q8(weight, group_dim, rank, n_groups, heads, true)?,
                AttnOutLow::Grouped { weight, ty, groups, group_dim, rank } => {
                    self.matmul_qk_grouped(weight, ty, groups, group_dim, rank, heads, true)?
                }
            };
            let block = self.matmul_plain_round(b_weight, b_kind, b_in, b_out, &lo)?;
            return Ok((lo, block));
        }
        let cb = self.command_buffer_at("attn_out_chain");
        let hbuf = self.counted_buffer_with_data(
            heads.as_ptr() as *const _,
            (heads.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let (lbuf, bbuf, low_len) = self.encode_attention_output(
            cb,
            &hbuf,
            heads.len(),
            head_dim,
            n_head,
            pos,
            compressed,
            low,
            b_weight,
            b_kind,
            b_in,
            b_out,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused attention-output command buffer failed");
        }
        let mut lo = vec![0.0f32; low_len];
        let mut block = vec![0.0f32; b_out as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(lbuf.contents() as *const f32, lo.as_mut_ptr(), low_len);
            std::ptr::copy_nonoverlapping(
                bbuf.contents() as *const f32,
                block.as_mut_ptr(),
                block.len(),
            );
        }
        Ok((lo, block))
    }
}

/// Which low-rank arm `ds41_attention_output` takes. His fused kernel is
/// Q8_0-only; a K-quant export takes the grouped block-diagonal arm, which is a
/// BLOCK-DIAGONAL map over eight groups rather than one dense projection.
#[derive(Clone, Copy, Debug)]
pub enum AttnOutLow<'a> {
    FusedQ8 { weight: &'a [u8], group_dim: u32, rank: u32, n_groups: u32 },
    Grouped { weight: &'a [u8], ty: GgmlType, groups: u32, group_dim: u32, rank: u32 },
}

/// `ds4_gpu_hc_split_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HcSplitArgs {
    pub n_hc: i32,
    pub sinkhorn_iters: i32,
    pub n_rows: i64,
    pub mix_hc: i64,
    pub nb01: u64,
    pub nb1: u64,
    pub eps: f32,
}

impl V41Bridge {
    /// `ds4_gpu_hc_split_sinkhorn_tensor`: the third dispatch of `ds41_hc_mix`,
    /// turning the 24-float mix into the layer's HC split.
    ///
    /// The 24 are not a flat vector. Per `metal/dsv4_hc.metal`: `mix[0..4]` are
    /// pre-gates (`* scale[0] + base`, then sigmoid and eps), `mix[4..8]` are
    /// post-gates (`* scale[1] + base`, then twice-sigmoid), and `mix[8..24]` is
    /// a 4x4 block (`* scale[2] + base`) taken through a max-subtracted row
    /// softmax, a column normalisation, and then `sinkhorn_iters` Sinkhorn
    /// iterations. So all 24 must be compared, and a port that reads only the
    /// first 4 would match a prefix and look finished — which is exactly how
    /// this stage was mis-tapped once.
    pub fn hc_split_sinkhorn(
        &self,
        mix: &[f32],
        scale: &[f32],
        base: &[f32],
        n_hc: u32,
        sinkhorn_iters: u32,
        eps: f32,
    ) -> Result<Vec<f32>> {
        if n_hc == 0 || n_hc > 16 {
            bail!("hc split: n_hc={n_hc} is outside the 1..=16 his host accepts");
        }
        let mix_hc = (2 * n_hc + n_hc * n_hc) as usize;
        if mix.len() != mix_hc {
            bail!("hc split: {} mix values for n_hc={n_hc} (want {mix_hc})", mix.len());
        }
        if scale.len() != 3 {
            bail!("hc split: {} scales, his host maps exactly 3", scale.len());
        }
        if base.len() != mix_hc {
            bail!("hc split: {} base values (want {mix_hc})", base.len());
        }
        let mix_bytes = (mix_hc * 4) as u64;
        let args = HcSplitArgs {
            n_hc: n_hc as i32,
            sinkhorn_iters: sinkhorn_iters as i32,
            // Decode sizes both tensors to exactly one row, and his host derives
            // the count from the buffer size, so this is 1 by construction.
            n_rows: 1,
            mix_hc: mix_hc as i64,
            nb01: mix_bytes,
            nb1: mix_bytes,
            eps,
        };
        let pso = self.pipeline("kernel_dsv4_hc_split_sinkhorn")?;

        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(
                v.as_ptr() as *const _,
                (v.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let mixbuf = mk(mix);
        let scalebuf = mk(scale);
        let basebuf = mk(base);
        let obuf = self.out_buffer(mix_bytes, MTLResourceOptions::StorageModeShared);

        let cb = self.command_buffer_at("hc");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<HcSplitArgs>() as u64,
            &args as *const HcSplitArgs as *const _,
        );
        enc.set_buffer(1, Some(&mixbuf), 0);
        enc.set_buffer(2, Some(&scalebuf), 0);
        enc.set_buffer(3, Some(&basebuf), 0);
        enc.set_buffer(4, Some(&obuf), 0);
        // One thread per row, 256 at most; decode has one row.
        self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
        enc.end_encoding();
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the HC split command buffer failed");
        }

        let mut got = vec![0.0f32; mix_hc];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), mix_hc);
        }
        Ok(got)
    }
}

// ---------------------------------------------------------------------------
// The MoE half: the router and the shared expert.
// ---------------------------------------------------------------------------

/// `ds4_gpu_unary_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UnaryArgs {
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub ne03: i32,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub ne2: i32,
    pub ne3: i32,
    pub nb0: u64,
    pub nb1: u64,
    pub nb2: u64,
    pub nb3: u64,
    pub slope: f32,
    pub scale: f32,
    pub bias: f32,
    pub val: f32,
    pub min: f32,
    pub max: f32,
}

impl UnaryArgs {
    /// `ds4_gpu_make_unary_rows_args(n, rows, c4, 0, 0)`.
    ///
    /// `c4` is not cosmetic: the `_4` kernels process a `float4` a thread, so
    /// `ne00` becomes `n / 4` while every stride stays in bytes of the full
    /// row. Passing the unquartered width to a `_4` kernel reads four times the
    /// row and writes four times the output.
    pub fn rows(n: u32, rows: u32, c4: bool) -> Self {
        let row_bytes = n as u64 * 4;
        let n_kernel = if c4 { n / 4 } else { n } as i32;
        Self {
            ne00: n_kernel,
            ne01: rows as i32,
            ne02: 1,
            ne03: 1,
            nb00: 4,
            nb01: row_bytes,
            nb02: row_bytes,
            nb03: row_bytes,
            ne0: n_kernel,
            ne1: rows as i32,
            ne2: 1,
            ne3: 1,
            nb0: 4,
            nb1: row_bytes,
            nb2: row_bytes,
            nb3: row_bytes,
            slope: 0.0,
            scale: 0.0,
            bias: 0.0,
            val: 0.0,
            min: 0.0,
            max: 0.0,
        }
    }
}

/// `ds4_gpu_bin_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BinArgs {
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub ne03: i32,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne10: i32,
    pub ne11: i32,
    pub ne12: i32,
    pub ne13: i32,
    pub nb10: u64,
    pub nb11: u64,
    pub nb12: u64,
    pub nb13: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub ne2: i32,
    pub ne3: i32,
    pub nb0: u64,
    pub nb1: u64,
    pub nb2: u64,
    pub nb3: u64,
    pub offs: u64,
    pub o1: [u64; 8],
}

impl BinArgs {
    /// `ds4_gpu_make_bin_rows_args(n, rows, rhs_n)`.
    pub fn rows(n: u32, rows: u32, rhs_n: u32) -> Self {
        let row_bytes = n as u64 * 4;
        let rhs_row_bytes = rhs_n as u64 * 4;
        Self {
            ne00: n as i32,
            ne01: rows as i32,
            ne02: 1,
            ne03: 1,
            nb00: 4,
            nb01: row_bytes,
            nb02: row_bytes,
            nb03: row_bytes,
            ne10: rhs_n as i32,
            ne11: 1,
            ne12: 1,
            ne13: 1,
            nb10: 4,
            nb11: rhs_row_bytes,
            nb12: rhs_row_bytes,
            nb13: rhs_row_bytes,
            ne0: n as i32,
            ne1: rows as i32,
            ne2: 1,
            ne3: 1,
            nb0: 4,
            nb1: row_bytes,
            nb2: row_bytes,
            nb3: row_bytes,
            offs: 0,
            o1: [0; 8],
        }
    }

    /// `ds4_gpu_make_bin_rowwise_scalar_args(width, rows)`: one right-hand
    /// scalar a row, which is how the router divides its six weights by their
    /// sum.
    pub fn rowwise_scalar(width: u32, rows: u32) -> Self {
        let lhs_row_bytes = width as u64 * 4;
        Self {
            ne00: width as i32,
            ne01: rows as i32,
            ne02: 1,
            ne03: 1,
            nb00: 4,
            nb01: lhs_row_bytes,
            nb02: rows as u64 * lhs_row_bytes,
            nb03: rows as u64 * lhs_row_bytes,
            ne10: 1,
            ne11: rows as i32,
            ne12: 1,
            ne13: 1,
            nb10: 4,
            nb11: 4,
            nb12: rows as u64 * 4,
            nb13: rows as u64 * 4,
            ne0: width as i32,
            ne1: rows as i32,
            ne2: 1,
            ne3: 1,
            nb0: 4,
            nb1: lhs_row_bytes,
            nb2: rows as u64 * lhs_row_bytes,
            nb3: rows as u64 * lhs_row_bytes,
            offs: 0,
            o1: [0; 8],
        }
    }
}

/// `ds4_gpu_get_rows_args`, as `ds4_gpu_encode_get_rows_f32_router_weights`
/// fills it: one float a row, indexed by the selected expert id.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GetRowsArgs {
    pub ne00t: i32,
    pub ne00: i32,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne10: i32,
    pub nb10: u64,
    pub nb11: u64,
    pub nb12: u64,
    pub nb1: u64,
    pub nb2: u64,
    pub nb3: u64,
}

/// `ds4_gpu_kargs_sum_rows`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SumRowsArgs {
    pub ne00: i64,
    pub ne01: i64,
    pub ne02: i64,
    pub ne03: i64,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne0: i64,
    pub ne1: i64,
    pub ne2: i64,
    pub ne3: i64,
    pub nb0: u64,
    pub nb1: u64,
    pub nb2: u64,
    pub nb3: u64,
}

/// `ds4_gpu_kargs_argsort`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArgsortArgs {
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub ne03: i32,
    pub nb00: u64,
    pub nb01: u64,
    pub nb02: u64,
    pub nb03: u64,
    pub ne0: i32,
    pub ne1: i32,
    pub ne2: i32,
    pub ne3: i32,
    pub top_k: i32,
    pub causal_start: u32,
    pub causal_ratio: u32,
}

/// `ds4_gpu_glu_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GluArgs {
    pub ne00: i32,
    pub nb01: u64,
    pub ne10: i32,
    pub nb11: u64,
    pub ne0: i32,
    pub nb1: u64,
    pub i00: i32,
    pub i10: i32,
    pub alpha: f32,
    pub limit: f32,
}

/// `ds4_gpu_make_plain_mv_dispatch(in_dim, f32_weights = 1)`.
///
/// The F32 form has NO `out_dim == 512 || 1024` NR0=4 branch — that one lives
/// in `ds4_gpu_matmul_f16_tensor_impl` and does not apply here. The router's
/// weight is F32 `[5120, 384]`, so this is the dispatch `route_logits` takes.
pub fn plain_mv_dispatch_f32(in_dim: u32) -> (&'static str, i16, i32, u64) {
    if in_dim < 32 {
        return ("kernel_mul_mv_f32_f32_short", 1, 32, 0);
    }
    let nsg = (((in_dim as u64 + 127) / 128).min(8)) as i16;
    let name =
        if in_dim % 4 == 0 { "kernel_mul_mv_f32_f32_4" } else { "kernel_mul_mv_f32_f32" };
    let mut nr0: i32 = 2;
    let mut smem: u64 = 32 * 2 * 4;
    // `ds4_gpu_plain_mv_single_row` is `out_dim <= 1024 && device is M5`; this
    // box is not, so only the env override can reach it.
    if let Ok(v) = std::env::var("DS4_METAL_PLAIN_MV_NR0") {
        if v.trim() == "1" {
            nr0 = 1;
            smem = 32 * 4;
        }
    }
    (name, nsg, nr0, smem)
}

impl MatvecArgs {
    /// `ds4_gpu_make_f32_mv_args(in_dim, out_dim, 1)`, then the `nr0` override
    /// `ds4_gpu_matmul_f32_tensor` applies from the dispatch.
    pub fn f32(in_dim: u32, out_dim: u32, nr0: i32) -> Self {
        let row_bytes = in_dim as u64 * 4;
        Self {
            ne00: in_dim as i32,
            ne01: out_dim as i32,
            ne02: 1,
            nb00: 4,
            nb01: row_bytes,
            nb02: row_bytes * out_dim as u64,
            nb03: row_bytes * out_dim as u64,
            ne10: in_dim as i32,
            ne11: 1,
            ne12: 1,
            nb10: 4,
            nb11: row_bytes,
            nb12: row_bytes,
            nb13: row_bytes,
            ne0: out_dim as i32,
            ne1: 1,
            nr0,
            r2: 1,
            r3: 1,
        }
    }
}

/// `ds4_gpu_bin_threads(width, pipeline)`.
fn bin_threads(width: u32, pso: &ComputePipelineState) -> u64 {
    let nth_max = (pso.max_total_threads_per_threadgroup() as u64).min(256);
    let mut nth = 1u64;
    while 2 * nth < width as u64 && nth < nth_max {
        nth *= 2;
    }
    nth.max(1)
}

impl V41Bridge {
    /// A pipeline specialised on `short` function constants, plus optional
    /// bools — the shape `ds4_gpu_init` uses for the unary (`1200` op, `1201`
    /// contiguous) and binary (`1300` op, `1301` form, `1302`/`1303`
    /// broadcast) kernels.
    ///
    /// Short and Int are not interchangeable here. A `short` constant set as
    /// `MTLDataTypeInt` is a specialisation failure, and specialisation
    /// failures in Metal raise an Objective-C assertion that aborts the
    /// process rather than returning an error.
    fn specialised_shorts(
        &self,
        name: &str,
        shorts: &[(u64, i16)],
        bools: &[(u64, bool)],
    ) -> Result<ComputePipelineState> {
        let mut key = name.to_string();
        for (i, v) in shorts {
            key.push_str(&format!("_s{i}={v}"));
        }
        for (i, v) in bools {
            key.push_str(&format!("_b{i}={}", *v as u8));
        }
        let mut cache = self.pipelines.lock().unwrap();
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let constants = metal::FunctionConstantValues::new();
        for (idx, v) in shorts {
            let n = *v;
            constants.set_constant_value_at_index(
                &n as *const i16 as *const _,
                metal::MTLDataType::Short,
                *idx,
            );
        }
        for (idx, v) in bools {
            let b = *v;
            constants.set_constant_value_at_index(
                &b as *const bool as *const _,
                metal::MTLDataType::Bool,
                *idx,
            );
        }
        let f = self
            .lib
            .get_function(name, Some(constants))
            .map_err(|e| anyhow!("{key}: no such specialised function: {e}"))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("{key}: makes no pipeline: {e}"))?;
        cache.insert(key, pso.clone());
        Ok(pso)
    }

    /// His `g_unary_*` pipelines: `kernel_unary_f32_f32_4` (or the unquartered
    /// `kernel_unary_f32_f32`) with the op at constant 1200 and `contiguous`
    /// false at 1201.
    pub fn unary_pipeline(&self, op: i16, c4: bool) -> Result<ComputePipelineState> {
        let name = if c4 { "kernel_unary_f32_f32_4" } else { "kernel_unary_f32_f32" };
        self.specialised_shorts(name, &[(1200, op)], &[(1201, false)])
    }

    /// His `g_add_pipeline` / `g_bin_mul_scalar_pipeline` /
    /// `g_bin_div_row_pipeline`: one `kernel_bin_fuse_f32_f32_f32` specialised
    /// four ways. op 0 is add, 2 is multiply, 3 is divide; `f` is 1 for all
    /// three; the two bools are row- and column-broadcast.
    pub fn bin_pipeline(
        &self,
        op: i16,
        row_bcast: bool,
        col_bcast: bool,
    ) -> Result<ComputePipelineState> {
        self.specialised_shorts(
            "kernel_bin_fuse_f32_f32_f32",
            &[(1300, op), (1301, 1)],
            &[(1302, row_bcast), (1303, col_bcast)],
        )
    }

    /// `metal_graph_matmul_plain_tensor` for an F32 weight at `n_tok == 1`:
    /// the router's `ffn_gate_inp`, F32 `[n_embd, n_expert]`.
    /// `metal_graph_matmul_plain_tensor` for this weight type.
    pub fn matmul_f32(&self, weight: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_f32_opt(weight, in_dim, out_dim, x, false)
    }

    /// The same with `ds41_matmul`'s `round = true`: the BF16 round rides in
    /// the SAME command buffer instead of costing its own.
    pub fn matmul_f32_round(&self, weight: &[u8], in_dim: u32, out_dim: u32, x: &[f32]) -> Result<Vec<f32>> {
        self.matmul_f32_opt(weight, in_dim, out_dim, x, true)
    }

    fn matmul_f32_opt(
        &self,
        weight: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
        round: bool,
    ) -> Result<Vec<f32>> {
        if x.len() != in_dim as usize {
            bail!("f32 matvec: {} inputs for in_dim {in_dim}", x.len());
        }
        let want = in_dim as usize * out_dim as usize * 4;
        if weight.len() != want {
            bail!("f32 matvec: {} weight bytes, want {want}", weight.len());
        }
        let (name, nsg, nr0, smem) = plain_mv_dispatch_f32(in_dim);
        let args = MatvecArgs::f32(in_dim, out_dim, nr0);
        let pso = self.mv_pipeline(name, nsg)?;
        let width = 32 * nsg as u64;
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if width > max {
            bail!("{name} caps at {max} threads and his host sends {width} (32 x nsg {nsg})");
        }
        let xbuf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_len = out_dim as usize;
        let obuf = self
            .device
            .new_buffer((out_len * 4) as u64, MTLResourceOptions::StorageModeShared);

        let cb = self.command_buffer_at("matvec_f32");
        self.encode_matvec_args(
            cb, &args, name, nsg, nr0, smem, weight, out_dim, &xbuf, &obuf, round,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the F32 matvec command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }
}

/// The three plain weight types `metal_graph_matmul_plain_tensor` accepts on
/// the V4.1 decode path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlainWeight {
    F16,
    F32,
    Q8_0,
    /// UD-IQ1_S puts the attention projections of 13 layers here.
    Q5_K,
    /// And of the other 27, plus the shared expert, `engram_kv` and the heads.
    Q6_K,
    /// The compressor and indexer projections of UD-IQ1_S. There is no BF16
    /// matvec kernel in either library, so this one widens on the host and runs
    /// the F32 matvec -- stated rather than hidden, because it is a per-call
    /// allocation. The tensors it applies to are 0.12 GB in total, which is why
    /// that is acceptable and also why nobody has written the kernel.
    BF16,
}

/// The router's results while they are still on the device.
///
/// Returned by `encode_router_select` so a caller holding an open command buffer can
/// encode the next stage against these instead of paying a submission to read them.
pub struct RouterBuffers {
    probs: metal::Buffer,
    selected: metal::Buffer,
    weights: metal::Buffer,
    logits: Option<metal::Buffer>,
    n_expert: u32,
    n_expert_used: u32,
}

impl RouterBuffers {
    /// Copy the device results into host vectors.
    ///
    /// Only valid once the command buffer that produced them has completed; the caller
    /// owns that buffer, so the caller owns the wait. Kept here rather than inlined in
    /// the wrapper so there is one place that knows how these buffers map to the host
    /// shape.
    fn read_back(&self) -> RouterSelection {
        self.read_back_counted().0
    }

    /// `read_back`, also reporting how many bytes it copied.
    ///
    /// The caller charges them to the bridge's readback counter. It is split out
    /// here rather than charged inside because `RouterBuffers` holds no bridge
    /// reference, and threading one in would make the handle outlive-checkable
    /// against a borrow it does not need.
    fn read_back_counted(&self) -> (RouterSelection, usize) {
        let mut probs = vec![0.0f32; self.n_expert as usize];
        let mut selected = vec![0i32; self.n_expert_used as usize];
        let mut weights = vec![0.0f32; self.n_expert_used as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.probs.contents() as *const f32,
                probs.as_mut_ptr(),
                probs.len(),
            );
            std::ptr::copy_nonoverlapping(
                self.selected.contents() as *const i32,
                selected.as_mut_ptr(),
                selected.len(),
            );
            std::ptr::copy_nonoverlapping(
                self.weights.contents() as *const f32,
                weights.as_mut_ptr(),
                weights.len(),
            );
        }
        let logits = self.logits.as_ref().map(|l| {
            let mut v = vec![0.0f32; self.n_expert as usize];
            unsafe {
                std::ptr::copy_nonoverlapping(l.contents() as *const f32, v.as_mut_ptr(), v.len());
            }
            v
        });
        // The bytes this copy moved, from the buffers' own lengths -- 192 f32
        // probs plus 6 ids and 6 weights is 816 B, and hard-coding that would be
        // wrong on an export with a different expert count.
        let mut bytes = self.probs.length() as usize
            + self.selected.length() as usize
            + self.weights.length() as usize;
        if let Some(l) = self.logits.as_ref() {
            bytes += l.length() as usize;
        }
        (RouterSelection { probs, selected, weights, logits }, bytes)
    }

    /// Read the selection back on the DEVICE's timeline, handing the caller the buffers
    /// instead of the rows.
    ///
    /// For the chained caller: its command buffer is still unsubmitted when this returns,
    /// so a `read_back` here would copy a buffer the GPU has not written yet -- and the
    /// zeros it copied would look like a legitimate selection of expert 0 with weight 0.
    /// The buffers are MOVED to the caller instead, which reads them through `read_back`
    /// after its own wait. They stay alive because the caller now owns them.
    pub fn take_selection(self) -> RouterSelectionHandle {
        RouterSelectionHandle::Deferred(self)
    }
}

/// The router's selection, either already on the host or still on the device behind a
/// command buffer the caller owns.
///
/// The chained path cannot copy the buffers when it produces them -- the GPU has not
/// written them yet, and a premature copy returns zeros that look exactly like a
/// legitimate selection of expert 0 with weight 0. So it hands the buffers over and the
/// caller resolves them with `resolve` after its own wait.
pub enum RouterSelectionHandle {
    /// Already copied; the committing path produced this.
    Ready(RouterSelection),
    /// Still on the device. `resolve` may only be called once the command buffer that
    /// `take_selection`'s owner was encoding into has completed.
    Deferred(RouterBuffers),
}

impl RouterSelectionHandle {
    /// Copy the selection out if it is still on the device.
    ///
    /// Only valid after the owning command buffer completed. A `Ready` handle returns its
    /// rows unchanged, so a caller can call this unconditionally.
    pub fn resolve(self) -> RouterSelection {
        match self {
            RouterSelectionHandle::Ready(s) => s,
            RouterSelectionHandle::Deferred(b) => b.read_back(),
        }
    }

    /// `resolve`, charging the copy to the bridge's readback counter.
    ///
    /// The two entries exist so an existing caller keeps working unchanged while
    /// the walk uses the counted one; a `Ready` handle charges nothing because
    /// nothing was copied here (the committing path already read it, and that
    /// path goes through `read_back` directly).
    pub fn resolve_counted(self, bridge: &V41Bridge) -> RouterSelection {
        match self {
            RouterSelectionHandle::Ready(s) => s,
            RouterSelectionHandle::Deferred(b) => {
                // THE READ POINT. Under selective deferral nothing has been
                // waited on yet, so drain first: the copy below is only valid
                // once the buffer that fills it has completed.
                bridge.wait_deferred();
                let t0 = std::time::Instant::now();
                let (out, n) = b.read_back_counted();
                bridge.charge_readback(n, t0.elapsed().as_nanos() as u64);
                out
            }
        }
    }
}

/// What `ds4_gpu_router_select_tensor` leaves in its three output buffers.
#[derive(Clone, Debug)]
pub struct RouterSelection {
    /// `g->route_probs`: `sqrt(softplus(logits))`, WITHOUT the bias. The bias
    /// steers the selection only; the weights are read back out of this.
    pub probs: Vec<f32>,
    /// `g->selected`: the expert ids, descending by biased score.
    pub selected: Vec<i32>,
    /// `g->route_weights`: the selected probs, normalised to sum 1 and scaled.
    pub weights: Vec<f32>,
    /// The raw logits, when this call computed them itself. Read back only
    /// because the debug tap wants them; the selection does not need them on
    /// the host.
    pub logits: Option<Vec<f32>>,
}

impl V41Bridge {
    /// `ds4_gpu_router_select_tensor` for V4.1 decode, dispatch for dispatch.
    ///
    /// V4.1 takes the GENERIC path, not the fused one. `flash_router_fast_path`
    /// needs `n_expert == 256`, and V4.1 has 384, so none of
    /// `kernel_dsv4_router_transform_finalize_weights_one_simd` and its
    /// siblings can fire — which is also why the router costs nine dispatches
    /// a layer here and two in V4.
    ///
    /// Nine, in his order:
    ///   1. `unary softplus` (op 115) logits -> probs
    ///   2. `unary sqrt` (op 14) probs -> probs
    ///   3. `bin add` probs + bias -> a scratch score row
    ///   4. `argsort desc` over the scored row -> selected
    ///   5. `get_rows_f32` probs[selected] -> weights
    ///   6. `sum_rows_f32` weights -> one scalar
    ///   7. `unary clamp` (op 12) that scalar to [6.103515625e-5, inf)
    ///   8. `bin div` weights / scalar -> weights
    ///   9. `bin mul` weights * expert_weight_scale -> weights
    ///
    /// The bias is added to a SEPARATE buffer, so step 5 reads the unbiased
    /// probs. A port that added the bias in place would select the same experts
    /// and weight them differently.
    /// The router, run on its own and read back to the host.
    ///
    /// A thin wrapper over `encode_router_select` so there is exactly one copy of the
    /// encoding. The split exists because the router is 48 of a token's 268 command
    /// buffers and `drain` is a per-buffer tax of 0.252 ms, so the submission is a
    /// measurable part of the cost rather than bookkeeping around it. A caller that has
    /// a command buffer open can encode the router into it and keep the results on the
    /// device; this path is for callers that want the host values.
    ///
    /// Returns how to get the selection, plus the buffer that carries it and is
    /// still OPEN when the caller supplied one.
    ///
    /// The two arms return different handles on purpose. Committed-and-waited here
    /// gives `Ready` rows. A passenger gives `Deferred`, because the selection is
    /// not readable until the caller's one wait: returning zeroed rows there would
    /// be a valid-shaped answer that every check passes and the MoE consumes.
    /// `None` for the buffer goes with `Ready` on the non-passenger arm, and the
    /// pair is one fact, so a caller cannot commit a buffer a callee already did.
    pub fn router_select(
        &self,
        logits: &[f32],
        bias: &[f32],
        n_expert_used: u32,
        expert_weight_scale: f32,
        logits_from: Option<RouterLogits<'_>>,
        // A command buffer the caller already has open. `Passenger` encodes the
        // router into it and costs no open; the caller then owns the commit and
        // the wait, and the selection is only valid after them, so nothing here
        // reads it.
        cb_in: carry::Buffers<'_>,
    ) -> Result<(RouterSelectionHandle, Option<metal::CommandBuffer>)> {
        let carried = matches!(cb_in, carry::Buffers::Passenger(_));
        let owned_cb = match cb_in {
            carry::Buffers::Passenger(c) => c.to_owned(),
            carry::Buffers::None => self.command_buffer_at("router").to_owned(),
        };
        let cb: &metal::CommandBufferRef = &owned_cb;
        let b = self.encode_router_select(
            cb,
            logits,
            bias,
            n_expert_used,
            expert_weight_scale,
            logits_from,
        )?;
        if carried {
            // The caller's submission is still being filled: committing here would
            // close a buffer that has the MoE's work still to come, and waiting
            // here would read the selection before the logits matvec that fills it
            // has even been submitted. The selection comes off `b` after the
            // caller's one wait, through `RouterSelectionHandle`.
            return Ok((RouterSelectionHandle::Deferred(b), Some(owned_cb)));
        }
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the router command buffer failed");
        }
        // The path the SERVED walk takes: the router opened and committed its own
        // buffer, so the read happens here and never reaches `resolve_counted`.
        // There are three constructions of this handle in the file and the first
        // version of this instrument charged one of them, so a real step reported
        // zero readbacks -- a counter that is always zero reads as "no readbacks"
        // rather than "not measured", which is the exact failure the comment on
        // `bytes_up` warns about.
        // THE FIFTH READ POINT, and the one the first selective arm missed.
        // This is the arm the SERVED walk takes: the router committed its own
        // buffer, `wait_and_charge_gpu` above deferred that wait, and the copy
        // below would then read an unwritten buffer. The first run of the
        // selective probe aborted here with the same garbage ids as the
        // `no_wait` ceiling (`expert 1053201004 is outside 0..192`), which is
        // exactly what an unhooked reader looks like.
        self.wait_deferred();
        let t0 = std::time::Instant::now();
        let (sel, n) = b.read_back_counted();
        self.charge_readback(n, t0.elapsed().as_nanos() as u64);
        Ok((RouterSelectionHandle::Ready(sel), None))
    }

    /// Encode the router into a command buffer the CALLER owns, and hand back the device
    /// buffers rather than host vectors.
    ///
    /// Nothing here commits or waits. That is the whole point: the next stage can be
    /// encoded into the same submission, which is what the `DS4_V41_PHASE_*` chains do
    /// with the two stages that already had an `encode_*` form.
    fn encode_router_select(
        &self,
        cb: &metal::CommandBufferRef,
        logits: &[f32],
        bias: &[f32],
        n_expert_used: u32,
        expert_weight_scale: f32,
        logits_from: Option<RouterLogits<'_>>,
    ) -> Result<RouterBuffers> {
        // With `logits_from`, the logits matvec is encoded into the router's own
        // command buffer and `logits` is IGNORED ENTIRELY -- not read for its
        // contents and not for its length, which comes from `logits_from`. The
        // chained caller passes an empty slice, so nothing here may size a
        // buffer from it.
        let n_expert = match &logits_from {
            Some(f) => f.n_expert,
            None => logits.len() as u32,
        };
        if n_expert == 0 || n_expert % 4 != 0 {
            bail!("router: {n_expert} experts; the softplus takes the float4 kernel");
        }
        if bias.len() != n_expert as usize {
            bail!("router: {} bias values for {n_expert} experts", bias.len());
        }
        if n_expert_used == 0 || n_expert_used > n_expert {
            bail!("router: {n_expert_used} of {n_expert} experts used");
        }

        let softplus = self.unary_pipeline(115, true)?;
        let sqrt = self.unary_pipeline(14, true)?;
        let clamp = self.unary_pipeline(12, false)?;
        let add = self.bin_pipeline(0, false, false)?;
        let div_row = self.bin_pipeline(3, false, true)?;
        let mul_scalar = self.bin_pipeline(2, false, true)?;
        let get_rows = self.pipeline("kernel_get_rows_f32")?;
        // `kernel_sum_rows_f32_f32` is SPECIALISED on a reduction op at 1400
        // (10 = sum) even though its name reads like a plain kernel. Asking
        // for it unspecialised does not return an error: Metal raises an
        // Objective-C assertion and aborts the process.
        let sum_rows =
            self.specialised_shorts("kernel_sum_rows_f32_f32", &[(1400, 10)], &[])?;
        let argsort = self.pipeline("kernel_argsort_f32_i32_desc")?;

        let shared = MTLResourceOptions::StorageModeShared;
        let bbuf = self.counted_buffer_with_data(
            bias.as_ptr() as *const _,
            (bias.len() * 4) as u64,
            shared,
        );
        let pbuf = self.out_buffer((n_expert as u64) * 4, shared);
        let scorebuf = self.out_buffer((n_expert as u64) * 4, shared);
        let selbuf = self.out_buffer((n_expert_used as u64) * 4, shared);
        let wbuf = self.out_buffer((n_expert_used as u64) * 4, shared);
        let sumbuf = self.out_buffer(4, shared);

        // The logits matvec, in the router's own buffer. `ffn_gate_inp` is the
        // only consumer of `ffn_norm` here and the router is the only consumer
        // of the logits, so the submission between them bought nothing. The
        // softplus below reads `lbuf`, which this writes.
        let lbuf = match &logits_from {
            // No upload buffer is MADE in the chained arm, rather than made
            // from a zero length. The first version left this unconditional and
            // the caller passed `Vec::new()`, so Metal was asked for a
            // zero-length buffer and panicked inside the binding crate -- a
            // failure that says nothing about the cause. A comment here claimed
            // the caller passes "a vector of the right size"; it did not, and
            // the fix belongs where the assumption lives, not in the caller.
            None => self.counted_buffer_with_data(
                logits.as_ptr() as *const _,
                (logits.len() * 4) as u64,
                shared,
            ),
            Some(f) => {
                let dst = self.out_buffer((n_expert as u64) * 4, shared);
                // Same discipline as the `None` arm above: with `x_dev` the host slice
                // is empty, so no buffer may be sized from it.
                let owned = match f.x_dev {
                    Some(_) => None,
                    None => Some(self.counted_buffer_with_data(
                        f.x.as_ptr() as *const _,
                        (f.x.len() * 4) as u64,
                        shared,
                    )),
                };
                let xbuf = f.x_dev.unwrap_or_else(|| owned.as_ref().unwrap());
                self.encode_matmul_plain(
                    cb, f.weight, f.kind, f.in_dim, n_expert, xbuf, &dst, false,
                )?;
                dst
            }
        };

        // 1 and 2: softplus then sqrt, both over the quartered width.
        for (pso, src, dst) in [(&softplus, &lbuf, &pbuf), (&sqrt, &pbuf, &pbuf)] {
            let args = UnaryArgs::rows(n_expert, 1, true);
            let nth = (args.ne00 as u64).min(
                (pso.max_total_threads_per_threadgroup() as u64).min(256),
            );
            let nk0 = (args.ne00 as u64 + nth - 1) / nth;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<UnaryArgs>() as u64,
                &args as *const UnaryArgs as *const _,
            );
            enc.set_buffer(1, Some(src), 0);
            enc.set_buffer(2, Some(dst), 0);
            self.counted_dispatch(enc, MTLSize::new(nk0, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }

        // 3: the bias goes into its own buffer.
        {
            let args = BinArgs::rows(n_expert, 1, n_expert);
            let nth = bin_threads(args.ne0 as u32, &add);
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &add);
            enc.set_bytes(
                0,
                std::mem::size_of::<BinArgs>() as u64,
                &args as *const BinArgs as *const _,
            );
            enc.set_buffer(1, Some(&pbuf), 0);
            enc.set_buffer(2, Some(&bbuf), 0);
            enc.set_buffer(3, Some(&scorebuf), 0);
            self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }

        // 4: `ds4_gpu_indexer_topk_tensor(selected, score, n_expert, 1, used)`.
        //
        // `nth` is the largest power of two below `n_expert` that the pipeline
        // can run; `npr` is how many such blocks the row needs. At 384 experts
        // on a 1024-thread pipeline that is one block and the merge loop never
        // runs. A shape that needed merging would need the merge kernel too,
        // so refuse rather than silently sort one block of the row.
        let max_threads = argsort.max_total_threads_per_threadgroup() as u64;
        let mut nth = 1u64;
        while nth < n_expert as u64 && 2 * nth <= max_threads {
            nth *= 2;
        }
        let npr = (n_expert as u64 + nth - 1) / nth;
        if npr > 1 {
            bail!(
                "router: {n_expert} experts need {npr} argsort blocks of {nth} and the merge \
                 pass is not ported; his host would run kernel_argsort_merge_f32_i32_desc here"
            );
        }
        let block_top_k = (n_expert_used as u64).min(nth) as i32;
        {
            let row_bytes = n_expert as u64 * 4;
            let args = ArgsortArgs {
                ne00: n_expert as i32,
                ne01: 1,
                ne02: 1,
                ne03: 1,
                nb00: 4,
                nb01: row_bytes,
                nb02: row_bytes,
                nb03: row_bytes,
                ne0: n_expert_used as i32,
                ne1: 1,
                ne2: 1,
                ne3: 1,
                top_k: block_top_k,
                causal_start: 0,
                causal_ratio: 0,
            };
            // His comment: the block's scores are staged behind the index
            // array, so nth int32 plus nth float, rounded up to 16.
            let smem = (nth * 8 + 15) & !15u64;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &argsort);
            enc.set_bytes(
                0,
                std::mem::size_of::<ArgsortArgs>() as u64,
                &args as *const ArgsortArgs as *const _,
            );
            enc.set_buffer(1, Some(&scorebuf), 0);
            enc.set_buffer(2, Some(&selbuf), 0);
            enc.set_threadgroup_memory_length(0, smem);
            self.counted_dispatch(enc, MTLSize::new(npr, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }

        // 5: gather the UNBIASED probs at the selected ids.
        {
            let args = GetRowsArgs {
                ne00t: 1,
                ne00: 1,
                nb01: 4,
                nb02: n_expert as u64 * 4,
                nb03: n_expert as u64 * 4,
                ne10: n_expert_used as i32,
                nb10: 4,
                nb11: n_expert_used as u64 * 4,
                nb12: n_expert_used as u64 * 4,
                nb1: 4,
                nb2: n_expert_used as u64 * 4,
                nb3: n_expert_used as u64 * 4,
            };
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &get_rows);
            enc.set_bytes(
                0,
                std::mem::size_of::<GetRowsArgs>() as u64,
                &args as *const GetRowsArgs as *const _,
            );
            enc.set_buffer(1, Some(&pbuf), 0);
            enc.set_buffer(2, Some(&selbuf), 0);
            enc.set_buffer(3, Some(&wbuf), 0);
            self.counted_dispatch(enc, 
                MTLSize::new(n_expert_used as u64, 1, 1),
                MTLSize::new(1, 1, 1),
            );
            enc.end_encoding();
        }

        // 6: their sum.
        {
            let row_bytes = n_expert_used as u64 * 4;
            let args = SumRowsArgs {
                ne00: n_expert_used as i64,
                ne01: 1,
                ne02: 1,
                ne03: 1,
                nb00: 4,
                nb01: row_bytes,
                nb02: row_bytes,
                nb03: row_bytes,
                ne0: 1,
                ne1: 1,
                ne2: 1,
                ne3: 1,
                nb0: 4,
                nb1: 4,
                nb2: 4,
                nb3: 4,
            };
            let max = sum_rows.max_total_threads_per_threadgroup() as u64;
            let mut nth = 32u64;
            while nth < args.ne00 as u64 && nth < max {
                nth *= 2;
            }
            nth = nth.min(max).min(args.ne00 as u64).max(1);
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &sum_rows);
            enc.set_bytes(
                0,
                std::mem::size_of::<SumRowsArgs>() as u64,
                &args as *const SumRowsArgs as *const _,
            );
            enc.set_buffer(1, Some(&wbuf), 0);
            enc.set_buffer(2, Some(&sumbuf), 0);
            enc.set_threadgroup_memory_length(0, 32 * 4);
            self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }

        // 7: clamp the sum away from zero. 6.103515625e-5 is the smallest
        // normal half, which is where his floor comes from.
        {
            let mut args = UnaryArgs::rows(1, 1, false);
            args.min = 6.103515625e-5;
            args.max = f32::INFINITY;
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &clamp);
            enc.set_bytes(
                0,
                std::mem::size_of::<UnaryArgs>() as u64,
                &args as *const UnaryArgs as *const _,
            );
            enc.set_buffer(1, Some(&sumbuf), 0);
            enc.set_buffer(2, Some(&sumbuf), 0);
            self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
            enc.end_encoding();
        }

        // 8: divide, column-broadcasting the one scalar across the row.
        {
            let args = BinArgs::rowwise_scalar(n_expert_used, 1);
            let nth = bin_threads(args.ne0 as u32, &div_row);
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &div_row);
            enc.set_bytes(
                0,
                std::mem::size_of::<BinArgs>() as u64,
                &args as *const BinArgs as *const _,
            );
            enc.set_buffer(1, Some(&wbuf), 0);
            enc.set_buffer(2, Some(&sumbuf), 0);
            enc.set_buffer(3, Some(&wbuf), 0);
            self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }

        // 9: the expert weight scale, passed as BYTES at index 2 rather than a
        // buffer — his one scalar operand that is not a tensor.
        {
            let args = BinArgs::rows(n_expert_used, 1, 1);
            let nth = bin_threads(args.ne0 as u32, &mul_scalar);
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &mul_scalar);
            enc.set_bytes(
                0,
                std::mem::size_of::<BinArgs>() as u64,
                &args as *const BinArgs as *const _,
            );
            enc.set_buffer(1, Some(&wbuf), 0);
            enc.set_bytes(2, 4, &expert_weight_scale as *const f32 as *const _);
            enc.set_buffer(3, Some(&wbuf), 0);
            self.counted_dispatch(enc, 
                MTLSize::new(args.ne1 as u64, args.ne2 as u64, args.ne3 as u64),
                MTLSize::new(nth, 1, 1),
            );
            enc.end_encoding();
        }

        Ok(RouterBuffers {
            probs: pbuf,
            selected: selbuf,
            weights: wbuf,
            // Only the chained arm has logits worth returning: unchained, the caller
            // already holds them, which is how it got here.
            logits: logits_from.as_ref().map(|_| lbuf.clone()),
            n_expert,
            n_expert_used,
        })
    }

    /// `ds4_gpu_swiglu_tensor(out, gate, up, n, clamp, weight)`: his
    /// `kernel_swiglu_flat_f32`, which the shared expert runs between its two
    /// up projections and its down projection.
    pub fn swiglu(
        &self,
        gate: &[f32],
        up: &[f32],
        clamp: f32,
        weight: f32,
        round: bool,
    ) -> Result<Vec<f32>> {
        let n = gate.len();
        if up.len() != n || n == 0 {
            bail!("swiglu: {n} gate values and {} up values", up.len());
        }
        let pso = self.pipeline("kernel_swiglu_flat_f32")?;
        let shared = MTLResourceOptions::StorageModeShared;
        let gbuf =
            self.counted_buffer_with_data(gate.as_ptr() as *const _, (n * 4) as u64, shared);
        let ubuf =
            self.counted_buffer_with_data(up.as_ptr() as *const _, (n * 4) as u64, shared);
        let obuf = self.out_buffer((n * 4) as u64, shared);
        let args = GluArgs {
            ne00: n as i32,
            nb01: n as u64 * 4,
            ne10: n as i32,
            nb11: n as u64 * 4,
            ne0: n as i32,
            nb1: n as u64 * 4,
            i00: 0,
            i10: 0,
            alpha: weight,
            limit: clamp,
        };
        let nth = (pso.max_total_threads_per_threadgroup() as u64).min(256).min(n as u64).max(1);
        let groups = (n as u64 + nth - 1) / nth;
        let cb = self.command_buffer_at("swiglu");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<GluArgs>() as u64,
            &args as *const GluArgs as *const _,
        );
        enc.set_buffer(1, Some(&gbuf), 0);
        enc.set_buffer(2, Some(&ubuf), 0);
        enc.set_buffer(3, Some(&obuf), 0);
        self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(nth, 1, 1));
        enc.end_encoding();
        if round {
            self.encode_bf16(cb, &obuf, n as u64)?;
        }
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the SwiGLU command buffer failed");
        }
        let mut got = vec![0.0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), n);
        }
        Ok(got)
    }

    /// `ds41_moe_shared`: the shared expert's whole chain in ONE command buffer.
    ///
    /// Gate and up are independent -- both read `ffn_norm` -- so they encode
    /// side by side with no barrier; the SwiGLU joins them and the down
    /// projection closes it. Four command buffers become one, forty times a
    /// token: 120 of them. `gate`, `up` and the SwiGLU's output never leave the
    /// device, which also saves six uploads and three readbacks of 2304 floats
    /// and one upload of 5120.
    ///
    /// Each stage keeps its own BF16 round, which is what `matmul_plain_round`
    /// and `swiglu(round = true)` applied before; dropping one would change the
    /// numbers rather than just where they are computed.
    ///
    /// DS4_V41_FUSED_SHEXP=0 runs the four separately, so the two can be A/B'd
    /// from one binary.
    #[allow(clippy::too_many_arguments)]
    /// Encode the shared expert's gate, up, SwiGLU, round and down into `cb`,
    /// returning its output buffer.
    ///
    /// Extracted so the MoE's own command buffer can hold it. `ds41_moe` runs
    /// the shared expert and the routed experts off the SAME input -- `ffn_norm`
    /// -- and neither reads the other, so there was never a reason for two
    /// submissions beyond the host holding the intermediate.
    ///
    /// `shared_expert` is its only single-dispatch caller.
    #[allow(clippy::too_many_arguments)]
    fn encode_shared_expert(
        &self,
        cb: &metal::CommandBufferRef,
        xbuf: &metal::Buffer,
        x_len: usize,
        gate_w: &[u8],
        gate_kind: PlainWeight,
        up_w: &[u8],
        up_kind: PlainWeight,
        down_w: &[u8],
        down_kind: PlainWeight,
        n_embd: u32,
        n_ff: u32,
        clamp: f32,
    ) -> Result<metal::Buffer> {
        let n_tokens = if n_embd == 0 { 1 } else { (x_len / n_embd as usize) as u32 };
        if n_tokens == 0 || x_len != n_embd as usize * n_tokens as usize {
            bail!("shared expert: {x_len} inputs is not a whole number of {n_embd}-wide tokens");
        }
        self.encode_shared_expert_n(
            cb, xbuf, x_len, gate_w, gate_kind, up_w, up_kind, down_w, down_kind, n_embd, n_ff,
            clamp, n_tokens,
        )
    }

    /// The shared expert for N tokens, in ONE command buffer.
    ///
    /// Three stages, and each widens differently:
    ///
    /// - gate and up are plain matvecs. Their Q5_K/Q6_K arms go through
    ///   `encode_matmul_qk_n`, which takes `n_tokens`; every other arm goes
    ///   through `encode_matvec_args`, which still launches `y = 1` and is
    ///   therefore only valid at `n_tokens == 1`. That is checked, not assumed.
    /// - the SwiGLU is FLAT: `kernel_swiglu_flat_f32` reads `src0[i]`, `src1[i]`
    ///   and writes `dst[i]` under a 1-D grid bounded by `args.ne0`. N contiguous
    ///   token rows are therefore `ne0 = n_ff * N` with no kernel change.
    /// - the down projection is another plain matvec over the same N rows.
    #[allow(clippy::too_many_arguments)]
    fn encode_shared_expert_n(
        &self,
        cb: &metal::CommandBufferRef,
        xbuf: &metal::Buffer,
        x_len: usize,
        gate_w: &[u8],
        gate_kind: PlainWeight,
        up_w: &[u8],
        up_kind: PlainWeight,
        down_w: &[u8],
        down_kind: PlainWeight,
        n_embd: u32,
        n_ff: u32,
        clamp: f32,
        n_tokens: u32,
    ) -> Result<metal::Buffer> {
        {
            // The bytes these three kernels read, from the slices handed in --
            // not from `weight_buffer`, which cannot see a caller. Charged per
            // CALL times the token count because each token re-reads the whole
            // weight.
            let per_token = (gate_w.len() + up_w.len() + down_w.len()) as u64;
            self.cost.lock().unwrap().shared_expert_bytes += per_token * n_tokens as u64;
        }
        if x_len != n_embd as usize * n_tokens as usize {
            bail!("shared expert: {x_len} inputs for {n_tokens} tokens of n_embd {n_embd}");
        }
        // The arms that cannot take N yet: F16 and Q8_0 still launch y = 1, so
        // an N-token call on them would compute token 0 N times and return three
        // wrong rows. Refuse rather than produce that. The set here must match
        // `encode_matmul_plain_n`'s gated arms exactly -- a guard that is
        // STRICTER than the dispatch silently costs the hoist, and one that is
        // LOOSER lets a wrong-row result through.
        let has_axis = |k: PlainWeight| {
            matches!(
                k,
                PlainWeight::Q5_K | PlainWeight::Q6_K | PlainWeight::F32 | PlainWeight::BF16
            )
        };
        if n_tokens != 1 && !(has_axis(gate_kind) && has_axis(up_kind) && has_axis(down_kind)) {
            bail!(
                "shared expert: {n_tokens} tokens needs both matvecs on an arm with a gated \
                 token axis (K-quant, F32 or BF16); gate {gate_kind:?}, up {up_kind:?}, \
                 down {down_kind:?} include one that still launches a single vector"
            );
        }
        let glu_pso = self.pipeline("kernel_swiglu_flat_f32")?;
        let n = n_ff as usize;
        let n_all = n * n_tokens as usize;
        let glu_args = GluArgs {
            ne00: n as i32,
            nb01: n as u64 * 4,
            ne10: n as i32,
            nb11: n as u64 * 4,
            ne0: n_all as i32,
            nb1: n as u64 * 4,
            i00: 0,
            i10: 0,
            alpha: 1.0,
            limit: clamp,
        };
        let nth = (glu_pso.max_total_threads_per_threadgroup() as u64)
            .min(256)
            .min(n_all as u64)
            .max(1);
        let glu_groups = (n_all as u64 + nth - 1) / nth;

        let shared = MTLResourceOptions::StorageModeShared;
        let ff_bytes = (n_all * 4) as u64;
        let gbuf = self.out_buffer(ff_bytes, shared);
        let ubuf = self.out_buffer(ff_bytes, shared);
        let mbuf = self.out_buffer(ff_bytes, shared);
        let out_len = n_embd as usize * n_tokens as usize;
        let obuf = self.out_buffer((out_len * 4) as u64, shared);

        self.encode_matmul_plain_n(
            cb, gate_w, gate_kind, n_embd, n_ff, xbuf, &gbuf, true, n_tokens,
        )?;
        self.encode_matmul_plain_n(
            cb, up_w, up_kind, n_embd, n_ff, xbuf, &ubuf, true, n_tokens,
        )?;
        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &glu_pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<GluArgs>() as u64,
                &glu_args as *const GluArgs as *const _,
            );
            enc.set_buffer(1, Some(&gbuf), 0);
            enc.set_buffer(2, Some(&ubuf), 0);
            enc.set_buffer(3, Some(&mbuf), 0);
            self.counted_dispatch(enc, MTLSize::new(glu_groups, 1, 1), MTLSize::new(nth, 1, 1));
            enc.end_encoding();
        }
        self.encode_bf16(cb, &mbuf, n_all as u64)?;
        self.encode_matmul_plain_n(
            cb, down_w, down_kind, n_ff, n_embd, &mbuf, &obuf, true, n_tokens,
        )?;
        Ok(obuf)
    }

    /// The shared expert for N token rows in ONE command buffer.
    ///
    /// Token rows are contiguous and token-major: `x` is `N * n_embd`, the
    /// result is `N * n_embd`, and both intermediate matvec outputs are
    /// `N * n_ff`. The gate/up/down matvecs must be on a K-quant arm (the only
    /// ones with a token axis); every other arm is refused rather than silently
    /// computing token 0 N times.
    ///
    /// This exists so the four-slot batched walk can pay the shared expert once
    /// a layer instead of once a slot. It is not wired to a caller yet --
    /// `decode_step_batch` still computes it per slot inside phase B -- and
    /// `tests/v41_shexp_token_axis.rs` is the gate that must pass before it is.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_expert_n(
        &self,
        gate_w: &[u8],
        gate_kind: PlainWeight,
        up_w: &[u8],
        up_kind: PlainWeight,
        down_w: &[u8],
        down_kind: PlainWeight,
        x: &[f32],
        n_embd: u32,
        n_ff: u32,
        clamp: f32,
        n_tokens: u32,
    ) -> Result<Vec<f32>> {
        if n_tokens == 0 {
            bail!("shared expert: zero tokens");
        }
        if x.len() != n_embd as usize * n_tokens as usize {
            bail!(
                "shared expert: {} inputs for {n_tokens} tokens of n_embd {n_embd}",
                x.len()
            );
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf =
            self.counted_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, shared);
        let out_len = n_embd as usize * n_tokens as usize;
        let cb = self.command_buffer_at("shexp");
        let obuf = self.encode_shared_expert_n(
            cb, &xbuf, x.len(), gate_w, gate_kind, up_w, up_kind, down_w, down_kind, n_embd,
            n_ff, clamp, n_tokens,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused shared-expert command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    pub fn shared_expert(
        &self,
        gate_w: &[u8],
        gate_kind: PlainWeight,
        up_w: &[u8],
        up_kind: PlainWeight,
        down_w: &[u8],
        down_kind: PlainWeight,
        x: &[f32],
        n_embd: u32,
        n_ff: u32,
        clamp: f32,
    ) -> Result<Vec<f32>> {
        if std::env::var("DS4_V41_FUSED_SHEXP").as_deref() == Ok("0") {
            let gate = self.matmul_plain_round(gate_w, gate_kind, n_embd, n_ff, x)?;
            let up = self.matmul_plain_round(up_w, up_kind, n_embd, n_ff, x)?;
            let mid = self.swiglu(&gate, &up, clamp, 1.0, true)?;
            return self.matmul_plain_round(down_w, down_kind, n_ff, n_embd, &mid);
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf =
            self.counted_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, shared);
        let out_len = n_embd as usize;
        let cb = self.command_buffer_at("shexp");
        let obuf = self.encode_shared_expert(
            cb, &xbuf, x.len(), gate_w, gate_kind, up_w, up_kind, down_w, down_kind, n_embd,
            n_ff, clamp,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused shared-expert command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    /// A projection and the weighted RMS norm that follows it, in ONE command
    /// buffer.
    ///
    /// The walk does this for `attn_q_a` into `attn_q_a_norm`, `attn_kv` into
    /// `attn_kv_a_norm` and the indexer's `attn_k` into `k_norm` -- a matvec
    /// whose only consumer is the norm on the next line. The projection's
    /// output stays on the device.
    ///
    /// DS4_V41_FUSED_PROJ_NORM=0 runs the two separately.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_then_norm(
        &self,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
        norm_weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>> {
        if std::env::var("DS4_V41_FUSED_PROJ_NORM").as_deref() == Ok("0") {
            let y = self.matmul_plain_round(weight, kind, in_dim, out_dim, x)?;
            return self.rms_norm_weight_bf16(&y, norm_weight, eps);
        }
        if x.len() != in_dim as usize {
            bail!("projection + norm: {} inputs for in_dim {in_dim}", x.len());
        }
        if norm_weight.len() != out_dim as usize {
            bail!("projection + norm: {} norm weights for {out_dim}", norm_weight.len());
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf =
            self.counted_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, shared);
        let nwbuf = self.counted_buffer_with_data(
            norm_weight.as_ptr() as *const _,
            (norm_weight.len() * 4) as u64,
            shared,
        );
        let out_len = out_dim as usize;
        // The projection's output: the only reason this method exists.
        let mid = self.out_buffer((out_len * 4) as u64, shared);
        let obuf = self.out_buffer((out_len * 4) as u64, shared);

        let cb = self.command_buffer_at("proj_norm");
        self.encode_matmul_plain(cb, weight, kind, in_dim, out_dim, &xbuf, &mid, true)?;
        self.encode_rms_norm_mul(cb, &mid, &nwbuf, &obuf, out_dim, eps, true)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the fused projection + norm command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }
}

/// `ds4_gpu_hc_expand_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HcExpandArgs {
    pub n_embd: i64,
    pub n_hc: i64,
    pub n_tokens: i64,
    pub nb_block0: u64,
    pub nb_block1: u64,
    pub nb_add0: u64,
    pub nb_add1: u64,
    pub nb_res0: u64,
    pub nb_res1: u64,
    pub nb_res2: u64,
    pub nb_post0: u64,
    pub nb_post1: u64,
    pub nb_comb0: u64,
    pub nb_comb1: u64,
    pub nb_comb2: u64,
    pub nb0: u64,
    pub nb1: u64,
    pub nb2: u64,
    pub has_add: i32,
    pub round_bf16: i32,
    pub round_block_in: i32,
}

impl V41Bridge {
    /// `ds4_gpu_hc_expand_split_tensor`: push one `n_embd` block output back out
    /// across the HC lanes of the residual, through the split's post gates and
    /// its Sinkhorn combine block.
    ///
    /// Both halves of a V4.1 layer end here — `ds41_graph_after_attention`
    /// calls it with `(block, residual, attn_split)` to make `after_attn`, and
    /// `ds41_graph_after_moe` with `(block, after_attn, ffn_split)` to make the
    /// next residual.
    ///
    /// The split is passed as THREE views of one 24-float row and the kernel is
    /// handed the last two: buffer 3 at `+n_hc` floats (the post gates) and
    /// buffer 4 at `+2*n_hc` (the `n_hc x n_hc` combine block). The first
    /// `n_hc`, which `hc_weighted_sum_split` reads, are not bound at all. At
    /// `n_hc == 4` the dispatch also changes kernel, to `kernel_dsv4_hc_expand4`
    /// over `n_embd` elements rather than `n_embd * n_hc`.
    pub fn hc_expand_split(
        &self,
        block: &[f32],
        residual_hc: &[f32],
        split: &[f32],
        n_embd: u32,
        n_hc: u32,
            round: bool,
    ) -> Result<Vec<f32>> {
        let hc_values = (n_embd * n_hc) as usize;
        if block.len() != n_embd as usize {
            bail!("hc expand: {} block floats for n_embd {n_embd}", block.len());
        }
        if residual_hc.len() != hc_values {
            bail!("hc expand: {} residual floats for {n_hc} x {n_embd}", residual_hc.len());
        }
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        if split.len() != mix_hc {
            bail!("hc expand: {} split floats for a {mix_hc}-wide row", split.len());
        }
        if n_hc != 4 {
            bail!("hc expand: only the n_hc == 4 kernel is ported, not {n_hc}");
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let bbuf = mk(block);
        let rbuf = mk(residual_hc);
        let sbuf = mk(split);
        let obuf = self.out_buffer((hc_values * 4) as u64, shared);

        let cb = self.command_buffer_at("hc");
        self.encode_hc_expand(cb, &bbuf, &rbuf, &sbuf, &obuf, n_embd, n_hc, round)?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the HC expand command buffer failed");
        }
        let mut got = vec![0.0f32; hc_values];
        unsafe {
            std::ptr::copy_nonoverlapping(
                obuf.contents() as *const f32,
                got.as_mut_ptr(),
                hc_values,
            );
        }
        Ok(got)
    }
}

// ---------------------------------------------------------------------------
// The compressed-KV publish and the indexer, which first exist at layer 2.
// ---------------------------------------------------------------------------

/// `ds4_gpu_glm_indexer_score_one_args`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndexerScoreArgs {
    pub n_rows: u32,
    pub n_head: u32,
    pub head_dim: u32,
    pub cache_f16: u32,
    pub scale: f32,
}

impl V41Bridge {
    /// `metal_graph_matmul_plain_tensor`: pick the matvec by the WEIGHT's
    /// type, as his host does, rather than making the caller know it.
    ///
    /// V4.1 mixes them inside one layer — the attention projections are Q8_0,
    /// the compressor and indexer are F16, the router is F32 — so a caller
    /// that hardcoded one would be right for part of a layer and wrong for the
    /// rest.
    /// `matmul_plain` for N token rows, on the arms that have a gated token axis.
    ///
    /// This is the entry the batched walk needs for the router: `ffn_gate_inp` is
    /// the last dense projection it still runs once per slot, and on this export
    /// it is BF16 (67 tensors), which widens on the host and dispatches F32.
    ///
    /// `x` is `N * in_dim` token-major and the result is `N * out_dim`, the same
    /// layout the single-vector form uses for one row. Arms without a gated axis
    /// are REFUSED rather than approximated -- see `encode_matmul_plain_n`.
    pub fn matmul_plain_n(
        &self,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
        n_tokens: u32,
    ) -> Result<Vec<f32>> {
        if n_tokens == 0 {
            bail!("matmul_plain_n: zero tokens");
        }
        if x.len() != in_dim as usize * n_tokens as usize {
            bail!(
                "matmul_plain_n: {} inputs for {n_tokens} tokens of in_dim {in_dim}",
                x.len()
            );
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let xbuf =
            self.counted_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, shared);
        let out_len = out_dim as usize * n_tokens as usize;
        let obuf = self.out_buffer((out_len * 4) as u64, shared);
        let label = match kind {
            PlainWeight::Q5_K => "matvec_q5_K",
            PlainWeight::Q6_K => "matvec_q6_K",
            PlainWeight::F32 | PlainWeight::BF16 => "matvec_f32",
            other => bail!("matmul_plain_n: {other:?} has no gated token axis"),
        };
        let cb = self.command_buffer_at(label);
        self.encode_matmul_plain_n(
            cb, weight, kind, in_dim, out_dim, &xbuf, &obuf, false, n_tokens,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the {label} command buffer failed");
        }
        let mut got = vec![0.0f32; out_len];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), out_len);
        }
        Ok(got)
    }

    pub fn matmul_plain(
        &self,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        match kind {
            PlainWeight::F16 => self.matmul_f16(weight, in_dim, out_dim, x),
            PlainWeight::F32 => self.matmul_f32(weight, in_dim, out_dim, x),
            PlainWeight::Q8_0 => self.matmul_q8_0(weight, in_dim, out_dim, x),
            PlainWeight::Q5_K => self.matmul_q5_k(weight, in_dim, out_dim, x),
            PlainWeight::Q6_K => self.matmul_q6_k(weight, in_dim, out_dim, x),
            PlainWeight::BF16 => {
                let widened = self.bf16_widened(weight, in_dim, out_dim)?;
                self.matmul_f32(&widened, in_dim, out_dim, x)
            }
        }
    }

    /// `ds41_matmul(..., round = true)`: the matvec and its BF16 round in ONE
    /// command buffer.
    pub fn matmul_plain_round(
        &self,
        weight: &[u8],
        kind: PlainWeight,
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        match kind {
            PlainWeight::F16 => self.matmul_f16_round(weight, in_dim, out_dim, x),
            PlainWeight::F32 => self.matmul_f32_round(weight, in_dim, out_dim, x),
            PlainWeight::Q8_0 => self.matmul_q8_0_round(weight, in_dim, out_dim, x),
            PlainWeight::Q5_K => self.matmul_q5_k_round(weight, in_dim, out_dim, x),
            PlainWeight::Q6_K => self.matmul_q6_k_round(weight, in_dim, out_dim, x),
            PlainWeight::BF16 => {
                let widened = self.bf16_widened(weight, in_dim, out_dim)?;
                self.matmul_f32_round(&widened, in_dim, out_dim, x)
            }
        }
    }

    /// `ds4_gpu_dsv41_pool2`: pool two consecutive KV latents into one
    /// compressed row, gated by the compressor's own scores.
    ///
    /// **It writes nothing at an even position.** `pairs` is
    /// `(rows + (start & 1)) / 2`, so at `start = 0, rows = 1` it is zero, the
    /// kernel is not dispatched at all, and the call only copies this row into
    /// `previous_kv`/`previous_scores` for the next one. A port that expected
    /// an output every position would read a stale buffer and find it
    /// plausible — the fixture's `pool_latent` row at position 0 is exactly
    /// that stale value, and is not a checkpoint.
    ///
    /// This returns the pooled row and the two `previous` buffers as his host
    /// leaves them, so a caller can chain positions.
    pub fn pool2(
        &self,
        kv: &[f32],
        scores: &[f32],
        previous_kv: &[f32],
        previous_scores: &[f32],
        width: u32,
        start: u32,
    ) -> Result<Option<Vec<f32>>> {
        if kv.len() != width as usize || scores.len() != width as usize {
            bail!("pool2: kv {} and scores {} for width {width}", kv.len(), scores.len());
        }
        if previous_kv.len() != width as usize || previous_scores.len() != width as usize {
            bail!("pool2: the previous buffers are not {width} wide");
        }
        let pairs = Self::pool2_pairs(start);
        if pairs == 0 {
            return Ok(None);
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let kvbuf = mk(kv);
        let sbuf = mk(scores);
        let pkbuf = mk(previous_kv);
        let psbuf = mk(previous_scores);
        let cb = self.command_buffer_at("engram_pool");
        let obuf =
            self.encode_pool2(cb, &kvbuf, &sbuf, &pkbuf, &psbuf, width, pairs, start)?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the pool2 command buffer failed");
        }
        let n = width as usize * pairs as usize;
        let mut got = vec![0.0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), n);
        }
        Ok(Some(got))
    }

    /// The whole compressor publish path in ONE command buffer.
    ///
    /// Six submissions become one on a ratio-2 layer at an odd position, four on a
    /// ratio-1 layer: the pooled-KV matvec, the gate matvec, pool2, the compressor
    /// norm, the indexer-key projection with its norm, and the rope pair with its two
    /// quantizes. The only things the host needs are read back at the END -- `pool_kv`
    /// and `score` for `state.prev_*` on even positions, and the published pair for
    /// the two growing caches -- so nothing forces a boundary inside the chain.
    ///
    /// `pool2` is a no-op on an even position (`pairs == 0`) and is simply not encoded
    /// there, which a caller can decide because the answer comes from `pos` alone.
    /// That is what makes this chain possible at all: a device value in that branch
    /// would have put a stop in the middle.
    ///
    /// `norm` is an UPLOAD, not a round trip: `attn_project` leaves it on the host
    /// because the KV ring consumes its `kv` there.
    #[allow(clippy::too_many_arguments)]
    pub fn compressor_publish(
        &self,
        kv_weight: &[u8],
        kv_kind: PlainWeight,
        // Ratio 1 rounds the pooled-KV matvec and ratio 2 does not -- his behaviour,
        // carried over from the two call sites this replaces.
        kv_round: bool,
        // `attn_compressor_gate.weight`, present only on a ratio-2 layer. Its absence
        // is also what says pool2 does not run.
        gate: Option<(&[u8], PlainWeight)>,
        norm: &[f32],
        norm_dim: u32,
        width: u32,
        prev_kv: &[f32],
        prev_score: &[f32],
        pos: u32,
        publish: Option<CompressorPublish<'_>>,
    ) -> Result<CompressorOut> {
        if norm.len() != norm_dim as usize {
            bail!("compressor: {} norm floats for an in_dim of {norm_dim}", norm.len());
        }
        if width == 0 {
            bail!("compressor: a width of zero");
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let nbuf = mk(norm);
        let cb = self.command_buffer_at("compressor");

        let kvbuf = self.out_buffer((width as u64) * 4, shared);
        self.encode_matmul_plain(
            cb, kv_weight, kv_kind, norm_dim, width, &nbuf, &kvbuf, kv_round,
        )?;

        // `latent` starts as the pooled KV and pool2 replaces it. The host form clones
        // the vector here; this ALIASES the buffer instead, which is safe because the
        // only thing that overwrites `latent` is the compressor norm below, and that
        // writes a fresh output buffer rather than working in place. `pool_kv` is still
        // intact at the readback, which the even-position `state.prev_kv` write needs.
        let mut latentbuf = kvbuf.clone();
        let mut scorebuf = None;
        if let Some((gw, gk)) = gate {
            let sbuf = self.out_buffer((width as u64) * 4, shared);
            self.encode_matmul_plain(cb, gw, gk, norm_dim, width, &nbuf, &sbuf, false)?;
            let pairs = Self::pool2_pairs(pos);
            if pairs != 0 {
                if prev_kv.len() != width as usize || prev_score.len() != width as usize {
                    bail!("compressor: the previous buffers are not {width} wide");
                }
                let pkbuf = mk(prev_kv);
                let psbuf = mk(prev_score);
                latentbuf =
                    self.encode_pool2(cb, &kvbuf, &sbuf, &pkbuf, &psbuf, width, pairs, pos)?;
            }
            scorebuf = Some(sbuf);
        }

        let mut pubbufs = None;
        if let Some(pb) = publish {
            if pb.norm_weight.len() != width as usize {
                bail!(
                    "compressor publish: {} norm weights for a width of {width}",
                    pb.norm_weight.len()
                );
            }
            if pb.ik_norm_weight.len() != pb.idx_dim as usize {
                bail!(
                    "compressor publish: {} key-norm weights for {}",
                    pb.ik_norm_weight.len(),
                    pb.idx_dim
                );
            }
            let ik_args =
                Self::rope_args(pb.idx_dim as usize, pb.idx_dim, 1, pb.rope_pos, pb.compressed, false)?;
            let la_args =
                Self::rope_args(width as usize, width, 1, pb.rope_pos, pb.compressed, false)?;
            Self::check_quantize(pb.idx_dim as usize, pb.idx_dim, 1, 2)?;
            Self::check_quantize(width as usize, width, 1, 3)?;

            let nwbuf = mk(pb.norm_weight);
            let lnorm = self.out_buffer((width as u64) * 4, shared);
            self.encode_rms_norm_mul(cb, &latentbuf, &nwbuf, &lnorm, width, pb.eps, true)?;
            // The indexer key: projection then its own weighted norm, which is what
            // `matmul_then_norm` encodes, with round TRUE on both as it does.
            let ikmid = self.out_buffer((pb.idx_dim as u64) * 4, shared);
            self.encode_matmul_plain(
                cb, pb.ik_weight, pb.ik_kind, width, pb.idx_dim, &lnorm, &ikmid, true,
            )?;
            let iknw = mk(pb.ik_norm_weight);
            let ikbuf = self.out_buffer((pb.idx_dim as u64) * 4, shared);
            self.encode_rms_norm_mul(cb, &ikmid, &iknw, &ikbuf, pb.idx_dim, pb.eps, true)?;
            // The rope pair, in the order `rope_pair_then_quantize` has it. `lnorm` was
            // READ by the projection above and is mutated in place here, so the order
            // of these two encoders against that one is load-bearing.
            self.encode_rope(cb, &ikbuf, &ik_args, 1)?;
            self.encode_quantize(cb, &ikbuf, pb.idx_dim, 1, 2)?;
            self.encode_rope(cb, &lnorm, &la_args, 1)?;
            self.encode_quantize(cb, &lnorm, width, 1, 3)?;
            pubbufs = Some((ikbuf, lnorm, pb.idx_dim));
        }

        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the compressor command buffer failed");
        }
        let read = |b: &metal::Buffer, n: usize| {
            let mut v = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(b.contents() as *const f32, v.as_mut_ptr(), n);
            }
            v
        };
        Ok(CompressorOut {
            pool_kv: read(&kvbuf, width as usize),
            score: scorebuf.as_ref().map(|b| read(b, width as usize)),
            published: pubbufs
                .as_ref()
                .map(|(ik, la, idx)| (read(ik, *idx as usize), read(la, width as usize))),
        })
    }

    /// `pairs` for the decode shape, where rows is 1: his
    /// `last_even = (start + rows - 1) & ~1` reduces to ONE pair on an odd position and
    /// none on an even one, so pool2 is a no-op on even positions and submits nothing.
    /// A caller chaining it has to know that before encoding, which it can, because the
    /// answer comes from `start` alone and not from any device value.
    fn pool2_pairs(start: u32) -> u32 {
        (1 + (start & 1)) / 2
    }

    /// Encode pool2 into a command buffer the CALLER owns.
    #[allow(clippy::too_many_arguments)]
    fn encode_pool2(
        &self,
        cb: &metal::CommandBufferRef,
        kvbuf: &metal::Buffer,
        sbuf: &metal::Buffer,
        pkbuf: &metal::Buffer,
        psbuf: &metal::Buffer,
        width: u32,
        pairs: u32,
        start: u32,
    ) -> Result<metal::Buffer> {
        let source = self.source_for("kernel_dsv41_pool2");
        self.note("kernel_dsv41_pool2", source);
        let pso = match source {
            KernelSource::Antirez => self.pipeline("kernel_dsv41_pool2")?,
            KernelSource::Ours => self.ours_pipeline("kernel_dsv41_pool2")?,
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let obuf = self.out_buffer((width as u64 * pairs as u64) * 4, shared);
        let args: [u32; 3] = [width, pairs, start & 1];
        let nth = (width as u64).min(256);
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if nth > max {
            bail!("kernel_dsv41_pool2 caps at {max} threads and his host sends {nth}");
        }
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        match source {
            KernelSource::Antirez => {
                enc.set_bytes(0, 12, args.as_ptr() as *const _);
                for (i, b) in [&obuf, kvbuf, sbuf, pkbuf, psbuf].iter().enumerate() {
                    enc.set_buffer(1 + i as u64, Some(b), 0);
                }
                // `dispatchThreads`, not `dispatchThreadgroups`: a non-uniform
                // grid of exactly `width` by `pairs`.
                self.counted_dispatch_threads(enc, 
                    MTLSize::new(width as u64, pairs as u64, 1),
                    MTLSize::new(nth, 1, 1),
                );
            }
            // OUR convention is not his. The buffers come first, with no args
            // struct, and each scalar is its own `constant` binding. The grid
            // is FLATTENED: the kernel rebuilds `gid = row * tcount + tid` and
            // splits it into `x = gid % width`, `y = gid / width`, so the
            // dispatch has to cover `width * pairs` threads in total rather
            // than his non-uniform `dispatchThreads(width, pairs)`. One
            // threadgroup of 256 would compute half of a 512-wide row and
            // leave the rest as it found it.
            KernelSource::Ours => {
                for (i, b) in [&obuf, kvbuf, sbuf, pkbuf, psbuf].iter().enumerate() {
                    enc.set_buffer(i as u64, Some(b), 0);
                }
                for (i, v) in args.iter().enumerate() {
                    enc.set_bytes(5 + i as u64, 4, v as *const u32 as *const _);
                }
                let total = width as u64 * pairs as u64;
                let nth_ours = total.min(256).max(1);
                let groups = (total + nth_ours - 1) / nth_ours;
                self.counted_dispatch(enc, 
                    MTLSize::new(groups, 1, 1),
                    MTLSize::new(nth_ours, 1, 1),
                );
            }
        }
        enc.end_encoding();
        Ok(obuf)
    }

    /// `ds4_gpu_indexer_topk_tensor(selected, scores, n, 1, top)`: the
    /// descending argsort the router and the indexer both use.
    ///
    /// One `kernel_argsort_f32_i32_desc` block when `n` fits a single
    /// threadgroup, which both V4.1 callers do: 384 experts and, in a test-sized
    /// context, a handful of compressed rows. A shape needing the merge pass
    /// would need `kernel_argsort_merge_f32_i32_desc` too, so this refuses
    /// rather than sorting one block and calling it the answer.
    pub fn indexer_topk(&self, scores: &[f32], top: u32) -> Result<Vec<i32>> {
        let n = scores.len() as u32;
        if top == 0 || top > n {
            bail!("top-k: {top} of {n}");
        }
        let argsort = self.pipeline("kernel_argsort_f32_i32_desc")?;
        let max_threads = argsort.max_total_threads_per_threadgroup() as u64;
        let mut nth = 1u64;
        while nth < n as u64 && 2 * nth <= max_threads {
            nth *= 2;
        }
        let npr = (n as u64 + nth - 1) / nth;
        if npr == 1 {
            return self.indexer_topk_block(scores, top);
        }
        // The GPU merge kernel is still not ported. Above one block, sort each
        // block on the GPU and merge the per-block top lists on the host: every
        // global top-k element is in its own block's top-k, so this is exact,
        // and the lists are at most `top` long each.
        let mut merged: Vec<(f32, i32)> = Vec::new();
        for b in 0..npr {
            let start = (b * nth) as usize;
            let end = ((b + 1) * nth).min(n as u64) as usize;
            let want = (top as usize).min(end - start) as u32;
            let part = self.indexer_topk_block(&scores[start..end], want)?;
            for idx in part {
                let global = start as i32 + idx;
                merged.push((scores[global as usize], global));
            }
        }
        merged.sort_by(|a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        merged.truncate(top as usize);
        Ok(merged.into_iter().map(|(_, i)| i).collect())
    }

    /// One block of the descending argsort: `scores.len()` must fit one
    /// threadgroup's power-of-two width.
    fn indexer_topk_block(&self, scores: &[f32], top: u32) -> Result<Vec<i32>> {
        let n = scores.len() as u32;
        if top == 0 || top > n {
            bail!("top-k block: {top} of {n}");
        }
        let argsort = self.pipeline("kernel_argsort_f32_i32_desc")?;
        let max_threads = argsort.max_total_threads_per_threadgroup() as u64;
        let mut nth = 1u64;
        while nth < n as u64 {
            nth *= 2;
        }
        if nth > max_threads {
            bail!("top-k block: {n} scores need {nth} threads, cap {max_threads}");
        }
        let row_bytes = n as u64 * 4;
        let args = ArgsortArgs {
            ne00: n as i32,
            ne01: 1,
            ne02: 1,
            ne03: 1,
            nb00: 4,
            nb01: row_bytes,
            nb02: row_bytes,
            nb03: row_bytes,
            ne0: top as i32,
            ne1: 1,
            ne2: 1,
            ne3: 1,
            top_k: top as i32,
            causal_start: 0,
            causal_ratio: 0,
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let sbuf = self.counted_buffer_with_data(
            scores.as_ptr() as *const _,
            row_bytes,
            shared,
        );
        let obuf = self.out_buffer(top as u64 * 4, shared);
        let cb = self.command_buffer_at("indexer_topk");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &argsort);
        enc.set_bytes(
            0,
            std::mem::size_of::<ArgsortArgs>() as u64,
            &args as *const ArgsortArgs as *const _,
        );
        enc.set_buffer(1, Some(&sbuf), 0);
        enc.set_buffer(2, Some(&obuf), 0);
        enc.set_threadgroup_memory_length(0, (nth * 8 + 15) & !15u64);
        self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(nth, 1, 1));
        enc.end_encoding();
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the top-k command buffer failed");
        }
        let mut got = vec![0i32; top as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                obuf.contents() as *const i32,
                got.as_mut_ptr(),
                got.len(),
            );
        }
        Ok(got)
    }

    /// Encode the compressed-KV gather into `cb`, returning its output buffer.
    ///
    /// Extracted so the attention can hold it. The gather's only consumer is
    /// the attention immediately after it -- the gathered rows are copied
    /// straight into the attention's own f16 key buffer -- so the submission
    /// between them existed only because the rows came back as a `Vec<f32>`.
    ///
    /// `gather_kv` is its only single-dispatch caller.
    fn encode_gather_kv(
        &self,
        cb: &metal::CommandBufferRef,
        source: &[f32],
        ids: &[i32],
        source_rows: u32,
    ) -> Result<metal::Buffer> {
        let selected = ids.len() as u32;
        if selected == 0 || selected > 512 || selected > source_rows {
            bail!("gather kv: {selected} of {source_rows} rows");
        }
        if source.len() as u64 != source_rows as u64 * 512 {
            bail!("gather kv: {} source floats for {source_rows} rows of 512", source.len());
        }
        let pso = self.pipeline("kernel_get_rows_f32")?;
        let row_bytes = 512u64 * 4;
        let args = GetRowsArgs {
            ne00t: 512,
            ne00: 512,
            nb01: row_bytes,
            nb02: source_rows as u64 * row_bytes,
            nb03: source_rows as u64 * row_bytes,
            ne10: selected as i32,
            nb10: 4,
            nb11: selected as u64 * 4,
            nb12: selected as u64 * 4,
            nb1: row_bytes,
            nb2: selected as u64 * row_bytes,
            nb3: selected as u64 * row_bytes,
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let sbuf = self.counted_buffer_with_data(
            source.as_ptr() as *const _,
            (source.len() * 4) as u64,
            shared,
        );
        let ibuf = self.counted_buffer_with_data(
            ids.as_ptr() as *const _,
            (ids.len() * 4) as u64,
            shared,
        );
        let n = selected as usize * 512;
        let obuf = self.out_buffer((n * 4) as u64, shared);
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<GetRowsArgs>() as u64,
            &args as *const GetRowsArgs as *const _,
        );
        enc.set_buffer(1, Some(&sbuf), 0);
        enc.set_buffer(2, Some(&ibuf), 0);
        enc.set_buffer(3, Some(&obuf), 0);
        self.counted_dispatch(enc, 
            MTLSize::new(2 * selected as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
        Ok(obuf)
    }

    /// `ds4_gpu_dsv41_gather_kv`: pull the selected compressed rows out of the
    /// cache, 512 floats a row.
    ///
    /// His own `kernel_get_rows_f32` again, but with a dispatch the router's
    /// weight gather does not use: TWO threadgroups of 256 a selected row,
    /// because a row is 512 floats wide. The router gathers one float a row and
    /// dispatches one thread.
    pub fn gather_kv(
        &self,
        source: &[f32],
        ids: &[i32],
        source_rows: u32,
    ) -> Result<Vec<f32>> {
        let cb = self.command_buffer_at("gather_kv");
        let obuf = self.encode_gather_kv(cb, source, ids, source_rows)?;
        let n = ids.len() * 512;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the KV gather command buffer failed");
        }
        let mut got = vec![0.0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, got.as_mut_ptr(), n);
        }
        Ok(got)
    }

    /// `ds4_gpu_dsv41_engram_add`: fold the Engram's gated contribution into
    /// the HC residual, in place.
    ///
    /// Only layers 1 and 14 have this (`ds41_engram_layer`), and it runs before
    /// the HC mix, so it changes the input every later stage of those layers
    /// sees. `kv` is FIVE times the embedding width — the kernel reads a query
    /// and key side plus the value — and `q_weight`/`k_weight` are each four
    /// rows of `width`, one a lane.
    ///
    /// The mask argument is NULL on the decode path, and his host then binds
    /// the residual in its place rather than leaving the slot empty, with
    /// `masked = 0` telling the kernel to ignore it.
    pub fn engram_add(
        &self,
        residual_hc: &[f32],
        kv: &[f32],
        q_weight: &[f32],
        k_weight: &[f32],
        width: u32,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let count = width as usize; // rows == 1, the decode shape
        if residual_hc.len() != count * 4 {
            bail!("engram add: {} residual floats for 4 x {width}", residual_hc.len());
        }
        if kv.len() != count * 5 {
            bail!("engram add: {} kv floats, want 5 x {width}", kv.len());
        }
        if q_weight.len() != count * 4 || k_weight.len() != count * 4 {
            bail!("engram add: the norms are not 4 x {width}");
        }
        let source = self.source_for("kernel_dsv41_engram_add");
        self.note("kernel_dsv41_engram_add", source);
        let pso = match source {
            KernelSource::Antirez => self.pipeline("kernel_dsv41_engram_add")?,
            KernelSource::Ours => self.ours_pipeline("kernel_dsv41_engram_add")?,
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let rbuf = self.counted_buffer_with_data(
            residual_hc.as_ptr() as *const _,
            (residual_hc.len() * 4) as u64,
            shared,
        );
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(
                v.as_ptr() as *const _,
                (v.len() * 4) as u64,
                shared,
            )
        };
        let kvbuf = mk(kv);
        let qbuf = mk(q_weight);
        let kbuf = mk(k_weight);
        #[repr(C)]
        struct Args {
            width: u32,
            rows: u32,
            eps: f32,
            masked: u32,
        }
        let args = Args { width, rows: 1, eps, masked: 0 };
        let cb = self.command_buffer_at("engram_pool");
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        match source {
            KernelSource::Antirez => {
                enc.set_bytes(0, 16, &args as *const Args as *const _);
                for (i, b) in [&rbuf, &kvbuf, &qbuf, &kbuf, &rbuf].iter().enumerate() {
                    enc.set_buffer(1 + i as u64, Some(b), 0);
                }
                // His grid is (rows, n_hc) threadgroups of 32: one simdgroup an
                // HC lane.
                self.counted_dispatch(enc, MTLSize::new(1, 4, 1), MTLSize::new(32, 1, 1));
            }
            // Ours: buffers from 0, the three scalars as their own bindings,
            // and a FLATTENED 1D grid. The kernel splits its threadgroup index
            // itself (`token = row / 4`, `sub_row = row % 4`), which is the
            // emitter's convention, so the grid is `4 * rows` threadgroups of
            // 32 rather than his 2D `(rows, 4)`. Sending one threadgroup of
            // 128 instead leaves `row` at 0 for every thread: token 0, lane 0,
            // computed four times over, racing on one output row. That was the
            // first divergence this swap produced and it was the host, not the
            // kernel.
            KernelSource::Ours => {
                for (i, b) in [&rbuf, &kvbuf, &qbuf, &kbuf, &rbuf].iter().enumerate() {
                    enc.set_buffer(i as u64, Some(b), 0);
                }
                enc.set_bytes(5, 4, &width as *const u32 as *const _);
                enc.set_bytes(6, 4, &eps as *const f32 as *const _);
                let masked = 0u32;
                enc.set_bytes(7, 4, &masked as *const u32 as *const _);
                let max = pso.max_total_threads_per_threadgroup() as u64;
                if 32 > max {
                    bail!("our engram add caps at {max} threads, under the simdgroup it needs");
                }
                self.counted_dispatch(enc, MTLSize::new(4, 1, 1), MTLSize::new(32, 1, 1));
            }
        }
        enc.end_encoding();
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the engram add command buffer failed");
        }
        let mut got = vec![0.0f32; residual_hc.len()];
        unsafe {
            std::ptr::copy_nonoverlapping(
                rbuf.contents() as *const f32,
                got.as_mut_ptr(),
                got.len(),
            );
        }
        Ok(got)
    }

    /// `ds4_gpu_glm_indexer_score_one_tensor`: one score a compressed row, from
    /// the 32 indexer heads, their per-head weights and the FP4 key cache.
    ///
    /// V4.1's shape (`n_head == 32`, `head_dim == 128`) takes the DIRECT
    /// pipeline, `kernel_glm_indexer_score_one_direct`, dispatched one
    /// threadgroup a row at `(32, 4, 1)` with `(head_dim + 4)` floats of
    /// threadgroup memory. The generic `kernel_glm_indexer_score_one` has a
    /// different width and would be the wrong kernel here.
    ///
    /// `cache_f16` is false on this path: the cache holds f32 values that carry
    /// only what FP4 E8M0 can represent, which is what
    /// `ds4_gpu_dsv41_quantize(index_k, 128, 1, DS4_V41_FP4_E8M0)` leaves.
    /// The indexer's score, optionally with the three stages before it in the same
    /// command buffer.
    ///
    /// With `chain`, `q` and `weights` are IGNORED ENTIRELY -- not for their contents
    /// and not for their lengths, which come from `n_head` and `head_dim`. The chained
    /// caller passes empty slices, so nothing here may size a buffer from them.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_score_one(
        &self,
        q: &[f32],
        weights: &[f32],
        key_cache: &[f32],
        n_rows: u32,
        n_head: u32,
        head_dim: u32,
        scale: f32,
        chain: Option<IndexerChain<'_>>,
    ) -> Result<Vec<f32>> {
        self.indexer_score_one_with_key(q, weights, key_cache, None, n_rows, n_head, head_dim, scale, chain, None)
            .map(|(s, _)| s)
    }

    pub fn indexer_score_one_dev(
        &self,
        q: &[f32],
        weights: &[f32],
        key_cache: &[f32],
        key_dev: &metal::Buffer,
        n_rows: u32,
        n_head: u32,
        head_dim: u32,
        scale: f32,
        chain: Option<IndexerChain<'_>>,
    ) -> Result<Vec<f32>> {
        self.indexer_score_one_with_key(q, weights, key_cache, Some(key_dev), n_rows, n_head, head_dim, scale, chain, None)
            .map(|(s, _)| s)
    }

    /// [`Self::indexer_score_one_dev`] plus the top-`top` selection in the SAME
    /// command buffer (DS4_V41_INDEXER_TOPK_FUSED=1). The indices are None when
    /// the shape needs the multi-block sort; the caller then calls
    /// [`Self::indexer_topk`] on the returned scores.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_select_one_dev(
        &self,
        q: &[f32],
        weights: &[f32],
        key_cache: &[f32],
        key_dev: &metal::Buffer,
        n_rows: u32,
        n_head: u32,
        head_dim: u32,
        scale: f32,
        chain: Option<IndexerChain<'_>>,
        top: u32,
    ) -> Result<(Vec<f32>, Option<Vec<i32>>)> {
        self.indexer_score_one_with_key(q, weights, key_cache, Some(key_dev), n_rows, n_head, head_dim, scale, chain, Some(top))
    }

    /// Allocate (and on first use fill from the host ring) one layer's device
    /// window, without copying a new KV row. The mix chain blits the row in.
    pub fn ensure_window(
        &self,
        dslot: usize,
        layer: usize,
        host: &[f32],
        head_dim: u32,
    ) -> Result<metal::Buffer> {
        let cap = 128usize * head_dim as usize;
        if host.len() != cap {
            bail!("ensure_window: layer {layer}, {} host floats for {cap}", host.len());
        }
        let mut ws = self.window_dev.lock().unwrap();
        if dslot >= ws.len() {
            bail!("ensure_window: decode slot {dslot} out of range ({})", ws.len());
        }
        let ws = &mut ws[dslot];
        if layer >= ws.len() {
            bail!("ensure_window: layer {layer} out of range");
        }
        if ws[layer].is_none() {
            let b = self.out_buffer_kept((cap * 4) as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(host.as_ptr(), b.contents() as *mut f32, cap);
            }
            ws[layer] = Some(b);
        }
        Ok(ws[layer].as_ref().unwrap().clone())
    }

    /// Drop the per-layer window and per-owner key-cache DEVICE mirrors.
    ///
    /// The mirrors are now keyed by (decode slot, layer), so two slots no longer
    /// share one ring. Within a slot the old caveat still applies: the window is
    /// uploaded on first use and thereafter only the newly written row is
    /// copied, which is correct for a session decoding in order but WRONG for a
    /// session that adopts a prefilled state at position N, because the ring
    /// still holds that slot's later positions. A prefix-reuse adopt therefore
    /// resets the mirrors and pays one full upload, 10.5 MB over all layers.
    ///
    /// The window mirrors are dropped too, not just the key caches: after the
    /// window became per-slot they are no longer implicitly invalidated by
    /// another session's traffic, so an adopt that reused a stale ring would
    /// now stay stale instead of being clobbered. Clearing both is what keeps
    /// the adopt path's full-upload guarantee true.
    pub fn reset_session_mirrors(&self, dslot: usize) {
        let mut kc = self.key_cache_dev.lock().unwrap();
        if let Some(c) = kc.get_mut(dslot) {
            for e in c.iter_mut() {
                *e = None;
            }
        }
        drop(kc);
        let mut wd = self.window_dev.lock().unwrap();
        if let Some(ws) = wd.get_mut(dslot) {
            for e in ws.iter_mut() {
                *e = None;
            }
        }
    }

    /// Copy every layer's DEVICE raw-KV ring out, for a prefill snapshot.
    ///
    /// The host rings are NOT the live state after the first step: the mix
    /// chain blits each new row into the device ring and leaves the host copy as
    /// the first-use template. The device ring is also only 128 rows deep, so a
    /// session that decodes even one token overwrites the oldest rows of the
    /// prefix it just prefilled. A reusable snapshot therefore has to carry the
    /// rings themselves, not the stale host template.
    pub fn window_snapshot(&self, dslot: usize) -> Vec<Option<Vec<f32>>> {
        let guard = self.window_dev.lock().unwrap();
        let Some(ws) = guard.get(dslot) else {
            return Vec::new();
        };
        ws.iter()
            .map(|o| {
                o.as_ref().map(|b| {
                    let n = (b.length() / 4) as usize;
                    let mut v = vec![0.0f32; n];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            b.contents() as *const f32,
                            v.as_mut_ptr(),
                            n,
                        );
                    }
                    v
                })
            })
            .collect()
    }

    /// Put a snapshot's rings back into the device buffers before decoding.
    pub fn window_restore(&self, dslot: usize, rings: &[Option<Vec<f32>>]) -> Result<()> {
        let mut guard = self.window_dev.lock().unwrap();
        if dslot >= guard.len() {
            bail!("window restore: decode slot {dslot} out of range");
        }
        let ws = &mut guard[dslot];
        for (i, r) in rings.iter().enumerate() {
            let Some(v) = r else { continue };
            if i >= ws.len() {
                bail!("window restore: layer {i} out of range");
            }
            if ws[i].is_none() {
                ws[i] = Some(
                    self.out_buffer_kept((v.len() * 4) as u64, MTLResourceOptions::StorageModeShared),
                );
            }
            let b = ws[i].as_ref().unwrap();
            if b.length() < (v.len() * 4) as u64 {
                bail!("window restore: layer {i} buffer {} < {}", b.length(), v.len() * 4);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut f32, v.len());
            }
        }
        Ok(())
    }

    /// Keep one layer's raw-KV ring current on the device. The host ring stays
    /// authoritative; only the slot just written is copied after the first use.
    pub fn sync_window(
        &self,
        dslot: usize,
        layer: usize,
        host: &[f32],
        slot: usize,
        kv: &[f32],
        head_dim: u32,
    ) -> Result<metal::Buffer> {
        let cap = 128usize * head_dim as usize;
        {
            let g = self.window_dev.lock().unwrap();
            if dslot >= g.len() || layer >= g[dslot].len() {
                bail!("window sync: decode slot {dslot} layer {layer} out of range");
            }
        }
        if host.len() != cap || slot >= 128 || kv.len() != head_dim as usize {
            bail!("window sync: layer {layer}, host {}, slot {slot}, kv {}", host.len(), kv.len());
        }
        let mut guard = self.window_dev.lock().unwrap();
        let ws = &mut guard[dslot];
        let entry = &mut ws[layer];
        if entry.is_none() {
            let b = self.out_buffer_kept((cap * 4) as u64, MTLResourceOptions::StorageModeShared);
            unsafe {
                std::ptr::copy_nonoverlapping(host.as_ptr(), b.contents() as *mut f32, cap);
            }
            *entry = Some(b);
        }
        let b = entry.as_ref().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                kv.as_ptr(),
                (b.contents() as *mut f32).add(slot * head_dim as usize),
                kv.len(),
            );
        }
        Ok(b.clone())
    }

    /// Keep the per-owner key-cache mirror current. The host rows remain
    /// authoritative; this copies only the new tail, or all rows after a rewind
    /// or a grow. Returns the device buffer for `indexer_score_one_dev`.
    pub fn sync_key_cache(
        &self,
        dslot: usize,
        owner: usize,
        host: &[f32],
        head_dim: u32,
    ) -> Result<metal::Buffer> {
        if owner >= 4 || head_dim == 0 || host.len() % head_dim as usize != 0 {
            bail!("key cache sync: owner {owner}, {} floats, head_dim {head_dim}", host.len());
        }
        let rows = host.len() / head_dim as usize;
        let mut guard = self.key_cache_dev.lock().unwrap();
        if dslot >= guard.len() {
            bail!("key cache sync: decode slot {dslot} out of range");
        }
        let entry = &mut guard[dslot][owner];
        let need = (host.len() * 4) as u64;
        if let Some((buf, have)) = entry {
            if *have == rows {
                return Ok(buf.clone());
            }
            if *have < rows && buf.length() >= need {
                let from = *have * head_dim as usize;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        host.as_ptr().add(from),
                        buf.contents() as *mut f32,
                        host.len() - from,
                    );
                }
                *have = rows;
                return Ok(buf.clone());
            }
        }
        let cap = need.max(entry.as_ref().map(|(b, _)| b.length()).unwrap_or(0) * 2);
        let buf = self.out_buffer_kept(cap, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                host.as_ptr(),
                buf.contents() as *mut f32,
                host.len(),
            );
        }
        *entry = Some((buf.clone(), rows));
        Ok(buf)
    }

    /// Encode the (optionally chained) indexer score and the fused top-k into `cb`.
    /// `kept`: the score and top-k buffers are read on the host only later (the
    /// batched indexer's second pass), so they must not come from the recycling
    /// pool, which a wait in between may hand to another stage.
    #[allow(clippy::too_many_arguments)]
    fn indexer_encode_select(
        &self,
        cb: &metal::CommandBufferRef,
        q: &[f32],
        weights: &[f32],
        key_cache: &[f32],
        key_dev: Option<&metal::Buffer>,
        n_rows: u32,
        n_head: u32,
        head_dim: u32,
        scale: f32,
        chain: Option<IndexerChain<'_>>,
        fuse_top: Option<u32>,
        kept: bool,
    ) -> Result<IndexerOut> {
        if chain.is_none() && q.len() != (n_head * head_dim) as usize {
            bail!("indexer score: {} q floats for {n_head} x {head_dim}", q.len());
        }
        if chain.is_none() && weights.len() != n_head as usize {
            bail!("indexer score: {} weights for {n_head} heads", weights.len());
        }
        if key_cache.len() != (n_rows * head_dim) as usize {
            bail!("indexer score: {} cache floats for {n_rows} x {head_dim}", key_cache.len());
        }
        if n_head != 32 || head_dim != 128 {
            bail!(
                "indexer score: only the direct {n_head}=32 / {head_dim}=128 pipeline is ported"
            );
        }
        let pso = self.pipeline("kernel_glm_indexer_score_one_direct")?;
        let args = IndexerScoreArgs {
            n_rows,
            n_head,
            head_dim,
            cache_f16: 0,
            scale,
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let mk = |v: &[f32]| {
            self.counted_buffer_with_data(
                v.as_ptr() as *const _,
                (v.len() * 4) as u64,
                shared,
            )
        };
        let cbuf = match key_dev {
            Some(b) => b.clone(),
            None => mk(key_cache),
        };
        let sbuf = if kept {
            self.out_buffer_kept(n_rows as u64 * 4, shared)
        } else {
            self.out_buffer(n_rows as u64 * 4, shared)
        };
        let max = pso.max_total_threads_per_threadgroup() as u64;
        if 32 * 4 > max {
            bail!("the direct indexer score pipeline caps at {max} threads, under his 128");
        }
        // Stages one to three, when the caller chained them: q matvec, then the rope
        // and quantize over its result, then the per-head weight matvec. Each opens
        // its own encoder, which is what orders them.
        let (qbuf, wbuf) = match chain {
            None => (mk(q), mk(weights)),
            Some(c) => {
                let q_len = (n_head * head_dim) as usize;
                if c.qr.len() != c.qr_dim as usize {
                    bail!("indexer chain: {} qr floats for an in_dim of {}", c.qr.len(), c.qr_dim);
                }
                if c.norm.len() != c.norm_dim as usize {
                    bail!(
                        "indexer chain: {} norm floats for an in_dim of {}",
                        c.norm.len(),
                        c.norm_dim
                    );
                }
                let args = Self::rope_args(q_len, head_dim, n_head, c.pos, c.compressed, false)?;
                Self::check_quantize(q_len, head_dim, n_head, c.quant_format)?;
                let qrbuf = mk(c.qr);
                let nbuf = mk(c.norm);
                let qb = self.out_buffer((q_len * 4) as u64, shared);
                let wb = self.out_buffer((n_head as u64) * 4, shared);
                // round = TRUE on both, matching `matmul_plain_round` at the two call
                // sites this replaces. The MoE tail's expand is the standing reminder
                // that getting this wrong moves every argmax while every length checks
                // out.
                self.encode_matmul_plain(
                    cb, c.q_weight, c.q_kind, c.qr_dim, n_head * head_dim, &qrbuf, &qb, true,
                )?;
                self.encode_rope(cb, &qb, &args, n_head)?;
                self.encode_quantize(cb, &qb, head_dim, n_head, c.quant_format)?;
                self.encode_matmul_plain(
                    cb, c.w_weight, c.w_kind, c.norm_dim, n_head, &nbuf, &wb, true,
                )?;
                (qb, wb)
            }
        };
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pso);
        enc.set_bytes(
            0,
            std::mem::size_of::<IndexerScoreArgs>() as u64,
            &args as *const IndexerScoreArgs as *const _,
        );
        enc.set_buffer(1, Some(&qbuf), 0);
        enc.set_buffer(2, Some(&wbuf), 0);
        enc.set_buffer(3, Some(&cbuf), 0);
        enc.set_buffer(4, Some(&sbuf), 0);
        enc.set_threadgroup_memory_length(0, (head_dim as u64 + 4) * 4);
        self.counted_dispatch(enc, MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(32, 4, 1));
        enc.end_encoding();
        // DS4_V41_INDEXER_TOPK_FUSED: the top-k argsort rides in the score's own
        // command buffer, reading the score buffer on the device, instead of a
        // second submission that re-uploads the scores from the host. Same
        // kernel, same input values, so the same indices. Only the single-block
        // shape is fused; a wider one returns None and the caller sorts as before.
        // Multi-block shapes are fused too: every block's sort is encoded here at
        // its offset, and the per-block lists are merged on the host exactly as
        // [`Self::indexer_topk`] merges them after one submission per block.
        let top_buf: Option<(u32, Vec<(usize, u32, metal::Buffer)>)> = match fuse_top {
            Some(top) => {
                if top == 0 || top > n_rows {
                    bail!("fused top-k: {top} of {n_rows}");
                }
                let argsort = self.pipeline("kernel_argsort_f32_i32_desc")?;
                let max_threads = argsort.max_total_threads_per_threadgroup() as u64;
                let mut nth = 1u64;
                while nth < n_rows as u64 && 2 * nth <= max_threads {
                    nth *= 2;
                }
                let npr = (n_rows as u64 + nth - 1) / nth;
                let mut blocks = Vec::with_capacity(npr as usize);
                let mut ok = true;
                for blk in 0..npr {
                    let start = (blk * nth) as usize;
                    let end = ((blk + 1) * nth).min(n_rows as u64) as usize;
                    let want = if npr == 1 { top } else { (top as usize).min(end - start) as u32 };
                    match self.encode_argsort_block(cb, &sbuf, start as u64 * 4, (end - start) as u32, want, kept)? {
                        Some(b) => blocks.push((start, want, b)),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok { Some((top, blocks)) } else { None }
            }
            None => None,
        };
        Ok(IndexerOut { sbuf, n_rows, top_buf })
    }

    /// Read back what [`Self::indexer_encode_select`] wrote, after its buffer completed.
    fn indexer_read(&self, o: &IndexerOut) -> (Vec<f32>, Option<Vec<i32>>) {
        let (sbuf, n_rows) = (&o.sbuf, o.n_rows);
        let top_buf = o.top_buf.as_ref().map(|(t, b)| (*t, b.as_slice()));
        let mut got = vec![0.0f32; n_rows as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                sbuf.contents() as *const f32,
                got.as_mut_ptr(),
                n_rows as usize,
            );
        }
        let ids = top_buf.map(|(top, blocks)| {
            let read = |b: &metal::Buffer, len: usize| {
                let mut v = vec![0i32; len];
                unsafe {
                    std::ptr::copy_nonoverlapping(b.contents() as *const i32, v.as_mut_ptr(), len);
                }
                v
            };
            if blocks.len() == 1 {
                return read(&blocks[0].2, top as usize);
            }
            let mut merged: Vec<(f32, i32)> = Vec::new();
            for (start, want, b) in blocks {
                for idx in read(b, *want as usize) {
                    let global = *start as i32 + idx;
                    merged.push((got[global as usize], global));
                }
            }
            merged.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            merged.truncate(top as usize);
            merged.into_iter().map(|(_, i)| i).collect()
        });
        (got, ids)
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_score_one_with_key(
        &self,
        q: &[f32],
        weights: &[f32],
        key_cache: &[f32],
        key_dev: Option<&metal::Buffer>,
        n_rows: u32,
        n_head: u32,
        head_dim: u32,
        scale: f32,
        chain: Option<IndexerChain<'_>>,
        fuse_top: Option<u32>,
    ) -> Result<(Vec<f32>, Option<Vec<i32>>)> {
        let cb = self.command_buffer_at("indexer_score");
        let o = self.indexer_encode_select(
            cb, q, weights, key_cache, key_dev, n_rows, n_head, head_dim, scale, chain, fuse_top, false,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        self.wait_deferred();
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the indexer score command buffer failed");
        }
        Ok(self.indexer_read(&o))
    }

    /// DS4_V41_BATCH_INDEXER, pass one: encode and COMMIT one slot's indexer score
    /// and fused top-k, without waiting. The slots' buffers queue back to back and
    /// [`Self::indexer_select_collect`] reads each after the queue drained it, so
    /// N slots pay one wait instead of N.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_select_submit(
        &self,
        key_cache: &[f32],
        key_dev: &metal::Buffer,
        n_rows: u32,
        n_head: u32,
        head_dim: u32,
        scale: f32,
        chain: IndexerChain<'_>,
        top: u32,
    ) -> Result<IndexerPending> {
        let cb = self.command_buffer_at("indexer_score");
        let out = self.indexer_encode_select(
            cb, &[], &[], key_cache, Some(key_dev), n_rows, n_head, head_dim, scale, Some(chain), Some(top), true,
        )?;
        cb.commit();
        Ok(IndexerPending { cb: cb.to_owned(), out })
    }

    /// Pass two: wait for one submitted slot (free once a later one completed) and
    /// read its scores and selection. Indices are None for a shape the fused sort
    /// does not cover; the caller then sorts the scores itself.
    pub fn indexer_select_collect(&self, p: IndexerPending) -> Result<(Vec<f32>, Option<Vec<i32>>)> {
        self.wait_and_charge_gpu(&p.cb);
        self.wait_deferred();
        if p.cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the batched indexer score command buffer failed");
        }
        Ok(self.indexer_read(&p.out))
    }

    /// Encode one block of the descending argsort over a DEVICE score buffer into
    /// `cb`. None when `n` needs more than one threadgroup (the caller then
    /// falls back to [`Self::indexer_topk`]).
    fn encode_argsort_block(
        &self,
        cb: &metal::CommandBufferRef,
        sbuf: &metal::Buffer,
        offset: u64,
        n: u32,
        top: u32,
        kept: bool,
    ) -> Result<Option<metal::Buffer>> {
        if top == 0 || top > n {
            bail!("fused top-k: {top} of {n}");
        }
        let argsort = self.pipeline("kernel_argsort_f32_i32_desc")?;
        let max_threads = argsort.max_total_threads_per_threadgroup() as u64;
        let mut nth = 1u64;
        while nth < n as u64 {
            nth *= 2;
        }
        if nth > max_threads {
            return Ok(None);
        }
        let row_bytes = n as u64 * 4;
        let args = ArgsortArgs {
            ne00: n as i32,
            ne01: 1,
            ne02: 1,
            ne03: 1,
            nb00: 4,
            nb01: row_bytes,
            nb02: row_bytes,
            nb03: row_bytes,
            ne0: top as i32,
            ne1: 1,
            ne2: 1,
            ne3: 1,
            top_k: top as i32,
            causal_start: 0,
            causal_ratio: 0,
        };
        let obuf = if kept {
            self.out_buffer_kept(top as u64 * 4, MTLResourceOptions::StorageModeShared)
        } else {
            self.out_buffer(top as u64 * 4, MTLResourceOptions::StorageModeShared)
        };
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &argsort);
        enc.set_bytes(
            0,
            std::mem::size_of::<ArgsortArgs>() as u64,
            &args as *const ArgsortArgs as *const _,
        );
        enc.set_buffer(1, Some(sbuf), offset);
        enc.set_buffer(2, Some(&obuf), 0);
        enc.set_threadgroup_memory_length(0, (nth * 8 + 15) & !15u64);
        self.counted_dispatch(enc, MTLSize::new(1, 1, 1), MTLSize::new(nth, 1, 1));
        enc.end_encoding();
        Ok(Some(obuf))
    }
}

// ---------------------------------------------------------------------------
// The routed experts.
// ---------------------------------------------------------------------------

/// `ds4_gpu_dsv4_moe_swiglu_weight_args`. The fused pair-SwiGLU kernel takes
/// this beside the matvec struct even though no separate SwiGLU kernel runs.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeSwigluWeightArgs {
    pub width: u32,
    pub rows: u32,
    pub gate_row_stride: u64,
    pub up_row_stride: u64,
    pub mid_row_stride: u64,
    pub weight_stride: u64,
    pub write_clamped: u32,
    pub clamp_value: f32,
}

impl MulMvIdArgs {
    /// `ds4_gpu_make_mul_mv_id_args`.
    #[allow(clippy::too_many_arguments)]
    pub fn routed(
        src0_cols: u32,
        src0_rows: u32,
        src0_experts: u32,
        src0_row_bytes: u64,
        src0_expert_bytes: u64,
        src1_expert_rows: u32,
        selected_experts: u32,
        n_tokens: u32,
        nr0: u32,
    ) -> Self {
        let src1_row_bytes = src0_cols as u64 * 4;
        let blocks = src0_cols as u64 / 256;
        let block_bytes = if blocks != 0 { src0_row_bytes / blocks } else { 1 };
        Self {
            nei0: selected_experts as i32,
            nei1: n_tokens as i32,
            nbi1: selected_experts as u64 * 4,
            ne00: src0_cols as i32,
            ne01: src0_rows as i32,
            ne02: src0_experts as i32,
            nb00: block_bytes,
            nb01: src0_row_bytes,
            nb02: src0_expert_bytes,
            ne10: src0_cols as i32,
            ne11: src1_expert_rows as i32,
            ne12: n_tokens as i32,
            ne13: 1,
            nb10: 4,
            nb11: src1_row_bytes,
            nb12: src1_expert_rows as u64 * src1_row_bytes,
            ne0: src0_rows as i32,
            ne1: selected_experts as i32,
            nb1: src0_rows as u64 * 4,
            nr0: nr0 as i32,
            tp_rank: 0,
            tp_world: 1,
            tp_addend: 0,
            tp_expert_base: 0,
        }
    }
}

/// One slot's inputs for `routed_moe_ids_merged`.
pub struct MergedMoeSlot<'a> {
    pub selected: &'a [i32],
    pub x: &'a [f32],
    pub route_weights: &'a [f32],
}

/// What the two routed dispatches leave behind.
///
/// On the `slots6` path all four are real: the fused pair kernel writes `gate`
/// and `up` from the matvec core and re-reads them in the same threadgroup to
/// form `mid`, each slot into its own region, because the host has already
/// offset the dst pointer by the slot.
///
/// On the `_id_` path `gate` and `up` are NOT per-slot. That kernel writes them
/// at `i11 * ne0` with `i11 = idx % args.ne11`, and `ne11` is 1 on the gate
/// side, so all six slots land on row 0 and five slots' regions are never
/// written. Only `mid` (`pair_row = i12*nei0 + idx`) and `out` are meaningful
/// there, which is why both paths still produce the same output. Measured in
/// `v41_long_context`: 11520 of 13824 gate values are zero.
#[derive(Clone, Debug)]
pub struct RoutedMoe {
    /// `[n_expert_used][mid_dim]`, the raw gate matvec BEFORE the clamp.
    pub gate: Vec<f32>,
    /// `[n_expert_used][mid_dim]`, the raw up matvec, likewise unclamped.
    pub up: Vec<f32>,
    /// `[n_expert_used][mid_dim]`, `silu(min(g,c)) * clamp(u,-c,c) * weight`.
    pub mid: Vec<f32>,
    /// `[out_dim]`, the six experts' down projections summed.
    pub out: Vec<f32>,
    /// The after-MoE tail, when it was chained into the same command buffer:
    /// `(moe_block, next_residual)`. `None` when no tail was asked for.
    ///
    /// `moe_block` is the routed output plus the shared expert's, rounded to
    /// BF16; `next_residual` is that folded into the HC residual. Both are what
    /// `round_then_expand` returns, computed without a second submission.
    pub tail: Option<(Vec<f32>, Vec<f32>)>,
    /// The shared expert's own output, when it was encoded into this buffer.
    /// Read back only because the debug tap wants it; nothing else does.
    pub shared: Option<Vec<f32>>,
}

/// The routed MoE's results while they are still on the device.
///
/// Returned by `encode_routed_moe` so a caller holding an open command buffer can
/// encode the next stage against these instead of paying a submission to read them.
/// The shapes are not stored for convenience: `read_back` cannot recover `act_len`
/// or `out_dim` from a Metal buffer, whose length is the allocation and not the
/// meaningful extent.
/// The five f32 vectors `attention_output_then_after_attention` produces, kept as DEVICE
/// buffers so a caller that chained more work behind them can read them after ITS OWN
/// submission instead of forcing a submission here.
///
/// Buffers returned by `encode_output_continuation` for the BATCH_ATTN_OUT path.
pub struct OutputContinuationBuffers {
    pub expanded: metal::Buffer,
    pub after_len: usize,
    pub splitbuf: metal::Buffer,
    pub split_len: usize,
    pub obuf: metal::Buffer,
    pub norm_len: usize,
    pub router_bufs: Option<RouterBuffers>,
}

/// A device-fed batched chain B encoded into a still-open buffer (DS4_V41_CHAIN_B_DEVICE_IN).
pub struct WideDevPending {
    bufs: Vec<(RouterBuffers, RoutedMoeBuffers)>,
    shbuf: metal::Buffer,
    blockbuf: metal::Buffer,
    residbuf: metal::Buffer,
    d: usize,
    hc_values: usize,
}

/// The vectors are `(low, block, after_attn, ffn_split, ffn_norm)` and they are exactly
/// what the committing path copies into `Vec`s. This exists only so the copy can be
/// deferred past the caller's commit; the bytes read are the same bytes.
pub struct AttnAfterBuffers {
    low: metal::Buffer,
    low_len: usize,
    block: metal::Buffer,
    block_len: usize,
    after: metal::Buffer,
    after_len: usize,
    split: metal::Buffer,
    split_len: usize,
    norm: metal::Buffer,
    norm_len: usize,
}

impl AttnAfterBuffers {
    pub fn new(
        low: metal::Buffer, low_len: usize,
        block: metal::Buffer, block_len: usize,
        after: metal::Buffer, after_len: usize,
        split: metal::Buffer, split_len: usize,
        norm: metal::Buffer, norm_len: usize,
    ) -> Self {
        Self { low, low_len, block, block_len, after, after_len, split, split_len, norm, norm_len }
    }

    /// Copy the five device buffers into host vectors.
    ///
    /// Only valid once the command buffer that wrote them has completed. The caller owns
    /// that buffer -- this handle does not carry it -- so the caller owns the wait.
    pub fn read(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        self.read_counted().0
    }

    /// `read`, also reporting how many bytes it copied.
    ///
    /// The THIRD host readback population, and the third one that was invisible.
    /// Rows 141-149 counted the router's 40; row 150 added the routed MoE's 40
    /// and doubled the figure to 80. This one -- five vectors per layer, read by
    /// the chained caller once per layer -- was charged to nothing at all, so
    /// "the walk has 80 host serialisation points" was still an enumeration of
    /// the readers someone had thought of rather than of every reader in the
    /// code.
    pub fn read_counted(&self) -> ((Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), usize) {
        let read = |b: &metal::Buffer, n: usize| {
            let mut v = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(b.contents() as *const f32, v.as_mut_ptr(), n);
            }
            v
        };
        let bytes = (self.low_len + self.block_len + self.after_len + self.split_len + self.norm_len) * 4;
        (
            (
                read(&self.low, self.low_len),
                read(&self.block, self.block_len),
                read(&self.after, self.after_len),
                read(&self.split, self.split_len),
                read(&self.norm, self.norm_len),
            ),
            bytes,
        )
    }
}

pub struct RoutedMoeBuffers {
    gate: metal::Buffer,
    up: metal::Buffer,
    mid: metal::Buffer,
    out: metal::Buffer,
    act_len: usize,
    out_dim: u32,
    /// How many tokens this dispatch carried. `act_len` already includes it; the
    /// projection output does not, so the read-back needs it to size `out`, and
    /// the tail/shared reads need it for the same reason.
    n_tokens: usize,
    /// `(moe_block, next_residual, residual_len, shared_expert)` when a tail was
    /// chained into the same buffer.
    tail: Option<(metal::Buffer, metal::Buffer, usize, metal::Buffer)>,
}

impl RoutedMoeBuffers {
    /// Copy the device results into host vectors.
    ///
    /// Only valid once the command buffer that produced them has completed; the caller
    /// owns that buffer, so the caller owns the wait.
    fn read_back(&self) -> RoutedMoe {
        self.read_back_counted().0
    }

    /// `read_back`, also reporting how many bytes it copied.
    ///
    /// The caller charges them to the bridge's readback counter, for the same
    /// reason `RouterBuffers::read_back_counted` exists: this struct holds no
    /// bridge reference.
    ///
    /// **This readback was invisible to the counter for three rows.** Row 142
    /// asserted `readbacks == N_LAYER` and concluded the step has 40 host
    /// readbacks, one a layer, from the ROUTER alone. But the served walk also
    /// calls this one every layer, and it copies SIX buffers: the pair kernel's
    /// gate and up, the sum6 mid, the projected out, and the tail's block and
    /// residual plus the shared expert. So the true population is larger than
    /// the number those rows reasoned from.
    fn read_back_counted(&self) -> (RoutedMoe, usize) {
        let read = |b: &metal::Buffer, n: usize| {
            let mut v = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(b.contents() as *const f32, v.as_mut_ptr(), n);
            }
            v
        };
        // Counted from the same lengths the copies use, so the byte figure
        // cannot disagree with what was actually moved.
        let act = self.act_len;
        let od = self.out_dim as usize * self.n_tokens;
        let mut bytes = 3 * act * 4 + od * 4;
        if let Some((b, r, n, sh)) = self.tail.as_ref() {
            let _ = (b, r, sh);
            bytes += od * 4 + *n * 4 + od * 4;
        }
        (RoutedMoe {
            gate: read(&self.gate, self.act_len),
            up: read(&self.up, self.act_len),
            mid: read(&self.mid, self.act_len),
            out: read(&self.out, self.out_dim as usize * self.n_tokens),
            tail: self
                .tail
                .as_ref()
                .map(|(b, r, n, _)| (read(b, self.out_dim as usize * self.n_tokens), read(r, *n))),
            shared: self
                .tail
                .as_ref()
                .map(|(_, _, _, sh)| read(sh, self.out_dim as usize * self.n_tokens)),
        }, bytes)
    }

    /// The chained tail's two vectors and the shared expert's, for a caller that has
    /// already waited on the buffer that produced them.
    ///
    /// `(moe_block, next_residual, shared_expert)`. The whole point of a chained tail is
    /// that the shared expert is added on the device, so `shared_expert` is returned only
    /// because the layer reports it through `tap.see`; nothing computes with it.
    ///
    /// # Panics
    ///
    /// If no tail was chained. That is a caller bug -- it asked for the vectors of a tail
    /// it did not ask the bridge to run -- and the alternative is returning an empty
    /// vector that the walk would happily feed into the next layer.
    pub fn read_tail(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let read = |b: &metal::Buffer, n: usize| {
            let mut v = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(b.contents() as *const f32, v.as_mut_ptr(), n);
            }
            v
        };
        let (b, r, n, sh) = self
            .tail
            .as_ref()
            .expect("read_tail: no tail was chained into this command buffer");
        (
            read(b, self.out_dim as usize),
            read(r, *n),
            read(sh, self.out_dim as usize),
        )
    }
}


/// Every flag that makes an activation cross a stage boundary on the device.
///
/// ONE list, read by the code that honours the flags and by the gate that
/// switches them. They used to be two lists -- string literals at the call
/// sites and a `const` in the test -- which made the gate's coverage a fact
/// about whoever added the last conversion rather than about the code. A
/// conversion added without its flag reaching the test's list would leave the
/// gate comparing the new path with ITSELF, and its "fewer command buffers"
/// precondition would still pass on the strength of the other six.
///
/// That is the same failure as an A/B whose arms were never different, which
/// cost a void measurement today: a null result and a silently-unswitched arm
/// are indistinguishable unless something asserts the arms differ. `phase_on`
/// below is the only way these are read, and `PHASE_FLAGS` is the only list, so
/// the two cannot drift.
pub const PHASE_AFTER_ATTN: &str = "DS4_V41_PHASE_AFTER_ATTN";
pub const PHASE_ATTN_OUT: &str = "DS4_V41_PHASE_ATTN_OUT";
pub const PHASE_PROJECT: &str = "DS4_V41_PHASE_PROJECT";
pub const PHASE_MOE_TAIL: &str = "DS4_V41_PHASE_MOE_TAIL";
pub const PHASE_ROUTER: &str = "DS4_V41_PHASE_ROUTER";
pub const PHASE_GATHER: &str = "DS4_V41_PHASE_GATHER";
pub const PHASE_ATTN_HEADS: &str = "DS4_V41_PHASE_ATTN_HEADS";
pub const PHASE_ROUTER_AFTER: &str = "DS4_V41_PHASE_ROUTER_AFTER";
pub const PHASE_INDEXER: &str = "DS4_V41_PHASE_INDEXER";
pub const PHASE_COMPRESSOR: &str = "DS4_V41_PHASE_COMPRESSOR";

/// The flags above, for a caller that switches all of them.
pub const PHASE_FLAGS: [&str; 10] = [
    PHASE_AFTER_ATTN,
    PHASE_ATTN_OUT,
    PHASE_PROJECT,
    PHASE_MOE_TAIL,
    PHASE_ROUTER,
    PHASE_GATHER,
    PHASE_ATTN_HEADS,
    PHASE_ROUTER_AFTER,
    PHASE_INDEXER,
    PHASE_COMPRESSOR,
];

/// Is this stage-boundary chain on? `=0` is the only thing that turns one off.
///
/// The attention-output chain (`PHASE_ATTN_OUT` and the three stages that ride on
/// it) is the exception: it defaults OFF, and `=1` is what turns it on. It is
/// correct now -- `5939ce6` fixed the dropped command buffer that made the chained
/// path read uninitialised memory -- but it is a net loss on this host. Composing
/// eight layers' work into one submission cuts the count from 386 to 226 command
/// buffers per token while making each submission do eight times the work, and the
/// wall clock says the composition loses by 2.53x (236.33 -> 597.66 ms/step, same
/// text). See `benchmarks/v41/chain_arm.json`. Leaving a 2.5x regression on by
/// default is not defensible, so the chain is opt-in until someone prices a version
/// of it that pays.
thread_local! {
    static DEFER_AFTER_ATTN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is inside [`with_after_attn_deferred`].
fn after_attn_deferred() -> bool {
    DEFER_AFTER_ATTN.with(|c| c.get())
}

/// Run `f` with `attention_output_then_after_attention` told NOT to commit and read
/// back on its fused arm: it returns the read handle and the still-open buffer, as
/// it does when the router is chained in. Used only by the batched walk under
/// `DS4_V41_BATCH_CHAIN=1`, which commits that buffer once for all slots and reads
/// the handles after its single wait. The flag is cleared on every exit, panics
/// included, so no other caller can observe it.
pub fn with_after_attn_deferred<R>(f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            DEFER_AFTER_ATTN.with(|c| c.set(false));
        }
    }
    DEFER_AFTER_ATTN.with(|c| c.set(true));
    let _reset = Reset;
    f()
}

pub fn phase_on(flag: &str) -> bool {
    debug_assert!(
        PHASE_FLAGS.contains(&flag),
        "{flag} is not in PHASE_FLAGS, so the gate will never switch it"
    );
    let default_off = matches!(
        flag,
        PHASE_ATTN_OUT | PHASE_ATTN_HEADS | PHASE_ROUTER | PHASE_ROUTER_AFTER
    );
    match std::env::var(flag).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => !default_off,
    }
}

/// The decode attention, to encode into the attention-output chain's own command
/// buffer.
///
/// The head rows are 32768 floats produced by the attention and consumed by the low
/// projection, and the only thing the host ever did with them was copy them out and
/// hand them straight back -- so this pair needs no host work between its halves,
/// which is exactly what the router and the routed MoE cannot say: their boundary
/// carries the expert slab, whose eighteen copy units a layer are addressed by the
/// router's own output.
#[derive(Clone, Copy)]
pub struct AttentionDecode<'a> {
    pub q: &'a [f32],
    pub q_dev: Option<&'a metal::Buffer>,
    pub raw_kv: &'a [f32],
    /// When present, the attention binds this ring instead of uploading `raw_kv`.
    pub raw_kv_dev: Option<&'a metal::Buffer>,
    pub n_raw: u32,
    pub raw_cap: u32,
    pub raw_start: u32,
    pub comp_kv: &'a [f32],
    pub sinks: &'a [f32],
    pub n_head: u32,
    pub head_dim: u32,
    pub round: bool,
    pub gather: Option<GatherKv<'a>>,
}

/// The compressed-KV gather, to encode into the attention's own command buffer.
///
/// The gathered rows go straight into the attention's f16 key buffer, so they
/// never need to be a host `Vec`. `ids.len()` is what sets `n_comp`, so the
/// attention takes its key count from here rather than from `comp_kv`.
#[derive(Clone, Copy)]
pub struct GatherKv<'a> {
    /// The compressed KV pool, `[source_rows][512]`.
    pub source: &'a [f32],
    /// The selected row ids.
    pub ids: &'a [i32],
    pub source_rows: u32,
}

/// The router's logits matvec, to encode into the router's own command buffer.
///
/// `round` is deliberately FALSE on this matvec, matching `matmul_f32` rather
/// than `matmul_plain_round`: the router's logits take no BF16 round, and the
/// same mistake on the MoE tail's expand moved every argmax.
#[derive(Clone, Copy)]
pub struct RouterLogits<'a> {
    /// `ffn_gate_inp`, F32 in this export.
    pub weight: &'a [u8],
    pub kind: PlainWeight,
    /// The input width, `n_embd`.
    pub in_dim: u32,
    /// The output width, which is the expert count.
    pub n_expert: u32,
    /// `ffn_norm`, on the host. IGNORED ENTIRELY when `x_dev` is set -- not for its
    /// contents and not for its length. A caller chaining the output chain into the
    /// router has no host copy and passes an empty slice.
    pub x: &'a [f32],
    /// `ffn_norm` still on the device, when the stage that produced it is encoding
    /// into this same command buffer. The output chain's mix+norm writes it, and the
    /// logits matvec is its only consumer before the router, so handing the buffer
    /// over removes the submission between them.
    pub x_dev: Option<&'a metal::Buffer>,
}

/// The compressor path's publish half, when `(pos + 1) % ratio == 0`.
///
/// `latent` is normed, projected to the indexer's key width and normed again, then
/// the key and the latent are both roped and quantized. The normed latent is read by
/// the projection AND mutated in place by its own rope, so the projection must be
/// encoded first -- which it is, each stage in its own encoder.
#[derive(Clone, Copy)]
pub struct CompressorPublish<'a> {
    /// `attn_compressor_norm.weight`.
    pub norm_weight: &'a [f32],
    /// `indexer.attn_k.weight` and `indexer.k_norm.weight`.
    pub ik_weight: &'a [u8],
    pub ik_kind: PlainWeight,
    pub ik_norm_weight: &'a [f32],
    pub idx_dim: u32,
    pub rope_pos: u32,
    pub compressed: bool,
    pub eps: f32,
}

/// What the host still needs from the compressor path after one submission.
///
/// `pool_kv` and `score` go into `state.prev_kv` / `state.prev_score` on even
/// positions, and `published` into the two growing caches. All of it is read back at
/// the END of the chain, which is why none of it forces a boundary inside it.
pub struct CompressorOut {
    pub pool_kv: Vec<f32>,
    pub score: Option<Vec<f32>>,
    /// `(indexer key, latent)`, both roped and quantized.
    pub published: Option<(Vec<f32>, Vec<f32>)>,
}

/// What one indexer score encode left on the device: the score buffer and, when
/// the top-k was fused, the per-block sorted index buffers `(start, want, buf)`.
/// DS4_V41_UPLOAD_HIST=1: uploads per (byte length, open site), drained by
/// [`take_upload_hist`] -- a diagnostic for what the per-call upload volume is.
static UPLOAD_HIST: std::sync::LazyLock<Mutex<HashMap<(u64, &'static str), (u64, u64)>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

fn widened_buf_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_V41_WIDENED_BUF").as_deref() != Ok("0"))
}

fn upload_hist_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_V41_UPLOAD_HIST").as_deref() == Ok("1"))
}

/// Drain the upload histogram: (len, site, count, ns), largest total bytes first.
pub fn take_upload_hist() -> Vec<(u64, &'static str, u64, u64)> {
    let mut v: Vec<_> = std::mem::take(&mut *UPLOAD_HIST.lock().unwrap())
        .into_iter()
        .map(|((l, s), (n, ns))| (l, s, n, ns))
        .collect();
    v.sort_by(|a, b| (b.0 * b.2).cmp(&(a.0 * a.2)));
    v
}

pub struct IndexerOut {
    sbuf: metal::Buffer,
    n_rows: u32,
    top_buf: Option<(u32, Vec<(usize, u32, metal::Buffer)>)>,
}

/// A slot's indexer, committed but not yet read (DS4_V41_BATCH_INDEXER).
pub struct IndexerPending {
    cb: metal::CommandBuffer,
    out: IndexerOut,
}

/// The indexer's three stages before the score, to encode into its own command buffer.
///
/// `qr` and `norm` are legitimately on the host -- `attn_project` produced them and
/// the KV ring consumes `kv` there -- so these are UPLOADS, not round trips. What the
/// chain removes is the three submissions between the four stages: the q matvec, the
/// rope and quantize over its result, the per-head weight matvec, and the score.
///
/// The block ends at `indexer_topk`, which reads the scores on the host. That stop is
/// real and stays; this chains everything up to it. `attn_project` itself cannot join
/// -- the compressor path appends to `state.index_cache` and the score READS it, in
/// the same layer iteration on layers 2, 8, 14 and 20.
#[derive(Clone, Copy)]
pub struct IndexerChain<'a> {
    /// `indexer.attn_q_b.weight`: `qr` -> the indexer's q.
    pub q_weight: &'a [u8],
    pub q_kind: PlainWeight,
    pub qr: &'a [f32],
    pub qr_dim: u32,
    /// `indexer.proj.weight`: `norm` -> one weight a head.
    pub w_weight: &'a [u8],
    pub w_kind: PlainWeight,
    pub norm: &'a [f32],
    pub norm_dim: u32,
    /// The rope and quantize over the q, between the two matvecs.
    pub pos: u32,
    pub compressed: bool,
    pub quant_format: u32,
}

/// The router, to encode into the attention-output chain's own command buffer.
///
/// `ffn_norm` leaves the mix+norm on the device and the logits matvec is its only
/// consumer before the router, so the pair is adjacent with nothing on the host
/// between them. The MoE still needs `ffn_norm` as its `x`, and it is read back at
/// the router's boundary -- which is PERMANENT anyway, because the expert slab is
/// addressed by the selection, so the host has to stop there regardless. `n_embd`
/// floats, about 28 KB, against the slab's 1.8 GB a layer.
#[derive(Clone, Copy)]
pub struct RouterAfter<'a> {
    /// `ffn_gate_inp`, the logits matvec's weight.
    pub gate_inp: &'a [u8],
    pub kind: PlainWeight,
    pub n_expert: u32,
    /// `exp_probs_b.bias`, which steers the selection without entering the weights.
    pub bias: &'a [f32],
    pub n_expert_used: u32,
    pub expert_weight_scale: f32,
}

/// The after-MoE stages, to encode into the routed MoE's own command buffer.
///
/// `ds41_graph_after_moe` adds the shared expert to the routed output, rounds
/// the sum to BF16 and folds it into the HC residual. The add was a host loop
/// over 5120 floats purely because the two summands were already back on the
/// host; given `kernel_add2_f32`, which the reference's own library carries and
/// nothing here used, all three run on the device and the MoE's buffer can hold
/// them.
#[derive(Clone, Copy)]
pub struct MoeTail<'a> {
    /// The shared expert's three weights, encoded into the MoE's own buffer.
    ///
    /// `ds41_moe` runs the shared expert and the routed experts off the SAME
    /// input -- `ffn_norm`, which is the MoE's `x` -- and neither reads the
    /// other's output, so they belong in one submission. Passing the weights
    /// rather than a finished vector is what lets the add read the shared
    /// output in place: the first version of this tail took `shared: &[f32]`,
    /// which meant reading it back from its own command buffer and uploading it
    /// again a few microseconds later.
    pub shexp: SharedExpertWeights<'a>,
    /// The HC residual the block folds into, `[n_hc][n_embd]`.
    pub after_attn: &'a [f32],
    /// The FFN split, whose first `n_hc` values gate the fold.
    pub ffn_split: &'a [f32],
    /// `n_hc`, which must be 4: the only expand kernel ported.
    pub n_hc: u32,
    /// `n_ff` for the shared expert, and its SwiGLU clamp.
    pub n_ff: u32,
    pub shexp_clamp: f32,
}

/// The shared expert's weights, for encoding into another command buffer.
#[derive(Clone, Copy)]
pub struct SharedExpertWeights<'a> {
    pub gate: &'a [u8],
    pub gate_kind: PlainWeight,
    pub up: &'a [u8],
    pub up_kind: PlainWeight,
    pub down: &'a [u8],
    pub down_kind: PlainWeight,
}

/// One selected expert's three weight blocks, as they sit in the file.
#[derive(Clone, Copy)]
pub struct RoutedExpert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
}

/// IQ2_XXS gate/up and Q2_K down, the V4.1 Q2 routed layout. From
/// `ds4_gpu_routed_mv_nr0`/`_nsg`/`_smem`: both types take `nr0` 4 and `nsg` 2,
/// the gate side asks for 2176 bytes of threadgroup memory
/// (`256 * sizeof(uint64_t) + 128`), the down side for none, and neither type is
/// `rows_per_group_is_nr0` — that is Q8_0 only, so a threadgroup here covers
/// `nr0 * nsg` = 8 rows.
const ROUTED_NR0: u32 = 4;
const ROUTED_NSG: u64 = 2;
const ROUTED_GATE_SMEM: u64 = 512 * 8 + 128;

impl V41Bridge {
    /// `ds4_gpu_routed_moe_one_tensor` in the shape a streaming decode token
    /// takes before the address-table machinery arms: the `slots6` pair, two
    /// dispatches, six per-expert weight bases.
    ///
    /// **Why slots6 and not the `_id_` kernels.** His `_id_` variants bind one
    /// buffer covering all 384 experts and let the kernel index with `ids`.
    /// That is the resident path, and on this box V4.1 cannot be resident: the
    /// Q2 file is about 341 GB. With streaming on, the host resolves the route
    /// on the CPU and binds one buffer per selected expert, and the slots6
    /// kernel has **no `ids` argument at all** — the expert is `tgpig.z % nei0`.
    /// The addr/masked variants take over once the cache is warm
    /// (`ds4_gpu_stream_expert_split_ready`: four decode tokens and a half-full
    /// cache, with no env var involved), so a two-token reference run is in the
    /// slots6 regime.
    ///
    /// Each slot gets ONE buffer holding gate, up and down back to back, which
    /// is how `ds4_gpu_stream_expert_slab_slot_buffers` lays out a cache slab:
    /// the same `MTLBuffer` at `base`, `base + gate_expert_bytes` and
    /// `base + 2 * gate_expert_bytes`. His slab is filled by host `pread`, so
    /// copying the bytes here is the same thing the reference does.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_moe_slots6(
        &self,
        experts: &[RoutedExpert],
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
    ) -> Result<RoutedMoe> {
        self.routed_moe_slots6_batch(experts, x, route_weights, mid_dim, out_dim, n_total_expert, clamp, 1)
    }

    /// The same six-slot routed MoE over `n_tokens` tokens in ONE dispatch pair.
    ///
    /// This is the batch form the single-token entry cannot express. The layout
    /// falls out of the strides the kernels already use, so nothing below the
    /// call site changes: with `t` the token index and `s` the expert slot,
    /// pair writes gate/up/down-mid at `(t*used + s)*mid_dim`, sum6 reads mid
    /// at the same place (`token*nb12 + slot*nb11`), and sum6 writes out at
    /// `t*out_dim`. All four are therefore token-major with the token stride the
    /// kernels already compute; the only thing the single-token path was missing
    /// is a token extent large enough to hold them.
    ///
    /// The two kernels carry the token index on DIFFERENT grid axes -- pair on
    /// `z` (`iid1 = tgpig.z / nei0`), sum6 on `y` (`token = tgpig.y`) -- so the
    /// two dispatches are widened separately. Sharing one axis between them
    /// produces wrong output for tokens 2..n rather than a crash, which is why
    /// the extents are written out here rather than derived from a common value.
    #[allow(clippy::too_many_arguments)]
    /// Encode ONE slots6 SUM6 dispatch into an OPEN command buffer.
    ///
    /// The sum6's counterpart of `encode_slots6_pair_for_test`, for the same
    /// reason: `routed_moe_slots6` reads six buffers back per call, so a sweep
    /// through it measures host work. The caller owns the six down-tensor
    /// buffers, the mid input and the output.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_slots6_sum6_for_test(
        &self,
        cb: &metal::CommandBufferRef,
        down_args: &MulMvIdArgs,
        down_slots: &[metal::Buffer],
        midbuf: &metal::Buffer,
        outbuf: &metal::Buffer,
        down_groups: u64,
        n_tokens: u64,
    ) -> Result<()> {
        if down_slots.len() < 6 {
            bail!("encode_slots6_sum6_for_test: {} slots, want 6", down_slots.len());
        }
        let sum6_name = "kernel_mul_mv_slots6_q2_K_sum6_f32";
        if self.source_for_available(sum6_name)? != KernelSource::Ours {
            bail!("encode_slots6_sum6_for_test: the sum6 must be forced to Ours");
        }
        let sum6 = self.ours_specialised(
            sum6_name,
            &[(600, ROUTED_NSG as i16)],
            &[(604, self.slots6_sum6_loadonly())],
        )?;
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &sum6);
        enc.set_bytes(
            0,
            std::mem::size_of::<MulMvIdArgs>() as u64,
            down_args as *const MulMvIdArgs as *const _,
        );
        for (i, b) in down_slots.iter().take(6).enumerate() {
            enc.set_buffer(1 + i as u64, Some(b), 0);
        }
        enc.set_buffer(7, Some(midbuf), 0);
        enc.set_buffer(8, Some(outbuf), 0);
        self.counted_dispatch(
            enc,
            MTLSize::new(down_groups, n_tokens, 1),
            MTLSize::new(32, ROUTED_NSG as u64, 1),
        );
        enc.end_encoding();
        Ok(())
    }

    /// Encode ONE slots6 pair dispatch into an OPEN command buffer.
    ///
    /// `routed_moe_slots6` allocates, commits, WAITS and copies SIX buffers back
    /// per call, so every sweep through it measures host work -- round 19 read
    /// 9.3 / 5.8 / 5.4 GB/s FALLING with size for exactly that reason. This is
    /// the same dispatch with the wait hoisted to the caller, which is what
    /// round 15's `encode_plain_matvec_for_test` did for the plain matvecs.
    ///
    /// The caller owns every buffer: six experts as (gate, up) pairs, the
    /// activation, the three outputs and the route weights. `pair_nsg` and
    /// `pair_nr0` come from the same setters the served path reads, so an arm
    /// and a control differ only in what the caller asks for.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_slots6_pair_for_test(
        &self,
        cb: &metal::CommandBufferRef,
        gate_args: &MulMvIdArgs,
        act: &MoeSwigluWeightArgs,
        gate_slots: &[metal::Buffer],
        up_slots: &[metal::Buffer],
        xbuf: &metal::Buffer,
        gbuf: &metal::Buffer,
        ubuf: &metal::Buffer,
        mbuf: &metal::Buffer,
        wbuf: &metal::Buffer,
        gate_groups: u64,
        used: u64,
    ) -> Result<()> {
        if gate_slots.len() < 6 || up_slots.len() < 6 {
            bail!(
                "encode_slots6_pair_for_test: {} gate / {} up slots, want 6 of each",
                gate_slots.len(),
                up_slots.len()
            );
        }
        let pair_nr0 = self.slots6_pair_nr0();
        let pair_nsg = self.slots6_pair_nsg();
        let pair_loadonly = self.slots6_pair_loadonly();
        let pair_nodot = self.slots6_pair_nodot();
        let pair_name = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";
        if self.source_for_available(pair_name)? != KernelSource::Ours {
            bail!("encode_slots6_pair_for_test: the pair must be forced to Ours");
        }
        let pair = self.ours_specialised(
            pair_name,
            &[(600, pair_nsg as i16), (601, pair_nr0 as i16)],
            &[(602, pair_loadonly), (603, pair_nodot)],
        )?;
        let enc = cb.new_compute_command_encoder();
        self.set_pipeline(enc, &pair);
        enc.set_bytes(
            0,
            std::mem::size_of::<MulMvIdArgs>() as u64,
            gate_args as *const MulMvIdArgs as *const _,
        );
        enc.set_bytes(
            1,
            std::mem::size_of::<MoeSwigluWeightArgs>() as u64,
            act as *const MoeSwigluWeightArgs as *const _,
        );
        // GATE and UP are SEPARATE tensors and the pair reads BOTH: binding one
        // buffer to both would halve the bytes under test. Indices match the
        // served encoder: args 0, act 1, gate 2..7, up 8..13.
        for (i, b) in gate_slots.iter().take(6).enumerate() {
            enc.set_buffer(2 + i as u64, Some(b), 0);
        }
        for (i, b) in up_slots.iter().take(6).enumerate() {
            enc.set_buffer(8 + i as u64, Some(b), 0);
        }
        enc.set_buffer(14, Some(xbuf), 0);
        enc.set_buffer(15, Some(gbuf), 0);
        enc.set_buffer(16, Some(ubuf), 0);
        enc.set_buffer(17, Some(mbuf), 0);
        enc.set_buffer(18, Some(wbuf), 0);
        enc.set_threadgroup_memory_length(0, ROUTED_GATE_SMEM);
        self.counted_dispatch(
            enc,
            MTLSize::new(gate_groups, 1, used),
            MTLSize::new(32, pair_nsg as u64, 1),
        );
        enc.end_encoding();
        Ok(())
    }

    pub fn routed_moe_slots6_batch(
        &self,
        experts: &[RoutedExpert],
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        n_tokens: u32,
    ) -> Result<RoutedMoe> {
        let used = experts.len();
        if used != 6 {
            bail!("the slots6 kernels take exactly six experts, not {used}");
        }
        if route_weights.len() != used * n_tokens as usize {
            bail!(
                "{} route weights for {used} experts over {n_tokens} tokens",
                route_weights.len()
            );
        }
        if n_tokens == 0 {
            bail!("routed MoE: zero tokens");
        }
        // `x` is `n_tokens` token rows back to back, so its length is the token
        // count times one row; the row itself must still be the model width.
        if x.len() % n_tokens as usize != 0 {
            bail!(
                "{} floats is not a whole number of rows over {n_tokens} tokens",
                x.len()
            );
        }
        let in_dim = (x.len() / n_tokens as usize) as u32;
        if in_dim % 256 != 0 || mid_dim % 256 != 0 {
            bail!("routed MoE: his host refuses in_dim {in_dim} / mid_dim {mid_dim} unless both \
                   are multiples of 256");
        }
        let gate_expert_bytes = experts[0].gate.len();
        let down_expert_bytes = experts[0].down.len();
        for (i, e) in experts.iter().enumerate() {
            if e.gate.len() != gate_expert_bytes
                || e.up.len() != gate_expert_bytes
                || e.down.len() != down_expert_bytes
            {
                bail!("expert {i}'s blocks are a different size from expert 0's");
            }
        }
        // The row strides his host derives, recomputed from the block layouts
        // rather than passed in, so a caller cannot hand over a stride that
        // disagrees with the bytes.
        let gate_row_bytes = (in_dim as u64 / 256) * 66;
        let down_row_bytes = (mid_dim as u64 / 256) * 84;
        if gate_row_bytes * mid_dim as u64 != gate_expert_bytes as u64 {
            bail!(
                "a gate block of {gate_expert_bytes} B is not {mid_dim} IQ2_XXS rows of \
                 {gate_row_bytes} B"
            );
        }
        if down_row_bytes * out_dim as u64 != down_expert_bytes as u64 {
            bail!(
                "a down block of {down_expert_bytes} B is not {out_dim} Q2_K rows of \
                 {down_row_bytes} B"
            );
        }

        // THROUGH THE SOURCE SWITCH, so `DS4_V41_KERNEL_kernel_mul_mv_slots6_...`
        // can select our implementation. Before this the fetch went straight to
        // the bridge library and the switch had no effect on this kernel.
        //
        // NR0 travels as function constant 601, which only OUR kernel declares. The
        // reference bakes N_R0_IQ2_XXS=4 in its source, so an NR0 the caller asked for
        // is expressible only in ours -- refuse rather than run 4 under an arm
        // labelled 8, the control-against-control failure this campaign has hit.
        let pair_nr0 = self.slots6_pair_nr0();
        let pair_nsg = self.slots6_pair_nsg();
        let pair_loadonly = self.slots6_pair_loadonly();
        let pair_nodot = self.slots6_pair_nodot();
        let pair_name = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";
        let pair_src = self.source_for_available(pair_name)?;
        // His slots6 pair bakes N_R0_IQ2_XXS=4, its codebook load is unguarded,
        // and it declares no load-only constant, so none of these arms is
        // expressible there. Refuse rather than run the control under an
        // experimental label.
        if pair_src == KernelSource::Antirez
            && (pair_nr0 != ROUTED_NR0 as u32
                || pair_nsg != ROUTED_NSG as u32
                || pair_loadonly
                || pair_nodot)
        {
            bail!(
                "the reference slots6 pair hardcodes N_R0_IQ2_XXS={ROUTED_NR0}, has an \
                 unguarded codebook load and declares no diagnostic constant, so NR0 \
                 {pair_nr0} / NSG {pair_nsg} / loadonly {pair_loadonly} / nodot \
                 {pair_nodot} needs our kernel; force \
                 DS4_V41_KERNEL_kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32=ours"
            );
        }
        let pair = match pair_src {
            KernelSource::Ours => {
                self.specialised_shorts_src(
                    pair_name,
                    &[(600, pair_nsg as i16), (601, pair_nr0 as i16)],
                    &[(602, pair_loadonly), (603, pair_nodot)],
                )?
            }
            KernelSource::Antirez => {
                self.specialised_shorts(pair_name, &[(600, ROUTED_NSG as i16)], &[])?
            }
        };
        // The SUM6 half now has an `Ours` implementation too
        // (`ds4_kernel_mul_mv_slots6_q2_K_sum6_f32`). It declares function
        // constant 600, so it is fetched through the specialised seam exactly as
        // the pair is -- `ours_pipeline` cannot build a kernel that declares a
        // function constant.
        let sum6_name = "kernel_mul_mv_slots6_q2_K_sum6_f32";
        let sum6_src = self.source_for_available(sum6_name)?;
        // RECORD THE PROVENANCE OF THE SERVED CALL. `note` existed for the
        // `_id_` path only, so the slots6 path -- the one the served decode
        // actually takes -- never charged either kernel to a library and
        // `sources_taken()` could not answer "which library ran". A provenance
        // claim with no record is how rows 142-158 got control against control.
        self.note(pair_name, pair_src);
        self.note(sum6_name, sum6_src);
        let sum6_loadonly = self.slots6_sum6_loadonly();
        let sum6 = match sum6_src {
            KernelSource::Ours => {
                let sum6_nofold = self.slots6_sum6_nofold();
                self.specialised_shorts_src(
                    sum6_name,
                    &[(600, ROUTED_NSG as i16)],
                    &[(604, sum6_loadonly), (605, sum6_nofold)],
                )?
            }
            KernelSource::Antirez => {
                self.specialised_shorts(sum6_name, &[(600, ROUTED_NSG as i16)], &[])?
            }
        };

        let shared = MTLResourceOptions::StorageModeShared;
        // One binding a block, through the no-copy window when the model is
        // registered.
        //
        // His streaming cache stages gate | up | down contiguously into one
        // slab and binds it at three offsets; the kernel cannot tell that from
        // three separate (buffer, offset) pairs, and the gates prove the bits
        // either way. So when the blocks are already mapped there is nothing
        // to stage: six experts is 57 MiB a token that does not need copying.
        let slots: Vec<[(metal::Buffer, u64); 3]> = experts
            .iter()
            .map(|e| {
                [
                    self.weight_buffer(e.gate),
                    self.weight_buffer(e.up),
                    self.weight_buffer(e.down),
                ]
            })
            .collect();
        let xbuf = self.counted_buffer_with_data(
            x.as_ptr() as *const _,
            (x.len() * 4) as u64,
            shared,
        );
        let wbuf = self.counted_buffer_with_data(
            route_weights.as_ptr() as *const _,
            (route_weights.len() * 4) as u64,
            shared,
        );
        // One expert-slot block per token: `act_len` is the single-token size and
        // the kernels index the token dimension on top of it, so every activation
        // buffer is `n_tokens` of them. `out` is `out_dim` a token, and sum6
        // already steps it by `token * nb1` with `nb1 = out_dim * 4`.
        let act_len = used * mid_dim as usize;
        let act_bytes = (act_len * n_tokens as usize * 4) as u64;
        let gbuf = self.out_buffer(act_bytes, shared);
        let ubuf = self.out_buffer(act_bytes, shared);
        let mbuf = self.out_buffer(act_bytes, shared);
        let obuf = self.out_buffer((out_dim as usize * n_tokens as usize * 4) as u64, shared);

        let gate_args = MulMvIdArgs::routed(
            in_dim,
            mid_dim,
            n_total_expert,
            gate_row_bytes,
            gate_expert_bytes as u64,
            1,
            used as u32,
            n_tokens,
            pair_nr0,
        );
        let down_args = MulMvIdArgs::routed(
            mid_dim,
            out_dim,
            n_total_expert,
            down_row_bytes,
            down_expert_bytes as u64,
            used as u32,
            used as u32,
            n_tokens,
            ROUTED_NR0,
        );
        let act = MoeSwigluWeightArgs {
            width: mid_dim,
            rows: used as u32,
            gate_row_stride: mid_dim as u64 * 4,
            up_row_stride: mid_dim as u64 * 4,
            mid_row_stride: mid_dim as u64 * 4,
            weight_stride: 4,
            // `DS4_METAL_MOE_WRITE_CLAMPED_ACT` unset: the gate and up buffers
            // get the PRE-clamp matvec, and the clamp applies only on the way
            // into mid.
            write_clamped: 0,
            clamp_value: clamp,
        };

        // The PAIR's geometry is the knob; the reference sum6's rows stay at 4,
        // NSG 2. Each kernel strides by `args.nr0` and its grid is sized per
        // kernel, so a pair threadgroup covering 16 rows over a sum6 threadgroup
        // covering 8 is coherent: both index rows through the same row-major mid.
        let gate_rows_per_group = pair_nr0 as u64 * pair_nsg as u64;
        let down_rows_per_group = ROUTED_NR0 as u64 * ROUTED_NSG;
        let gate_groups = (mid_dim as u64 + gate_rows_per_group - 1) / gate_rows_per_group;
        let down_groups = (out_dim as u64 + down_rows_per_group - 1) / down_rows_per_group;
        for (name, pso, width) in [
            ("pair swiglu", &pair, 32 * pair_nsg as u64),
            ("sum6", &sum6, 32 * ROUTED_NSG),
        ] {
            let max = pso.max_total_threads_per_threadgroup() as u64;
            if width > max {
                bail!("the {name} pipeline caps at {max} threads and his host sends {width}");
            }
        }

        let cb = self.command_buffer_at("routed_moe");
        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &pair);
            enc.set_bytes(
                0,
                std::mem::size_of::<MulMvIdArgs>() as u64,
                &gate_args as *const MulMvIdArgs as *const _,
            );
            enc.set_bytes(
                1,
                std::mem::size_of::<MoeSwigluWeightArgs>() as u64,
                &act as *const MoeSwigluWeightArgs as *const _,
            );
            for (i, slot) in slots.iter().enumerate() {
                enc.set_buffer(2 + i as u64, Some(&slot[0].0), slot[0].1);
                enc.set_buffer(8 + i as u64, Some(&slot[1].0), slot[1].1);
            }
            enc.set_buffer(14, Some(&xbuf), 0);
            enc.set_buffer(15, Some(&gbuf), 0);
            enc.set_buffer(16, Some(&ubuf), 0);
            enc.set_buffer(17, Some(&mbuf), 0);
            enc.set_buffer(18, Some(&wbuf), 0);
            if pair_src == KernelSource::Antirez {
                let slot_map: [u8; 8] = [0, 1, 2, 3, 4, 5, 0, 0];
                enc.set_bytes(19, 8, slot_map.as_ptr() as *const _);
            }
            enc.set_threadgroup_memory_length(0, ROUTED_GATE_SMEM);
            // pair carries the token on `z`: `iid1 = tgpig.z / nei0` is the token
            // and `idx = tgpig.z % nei0` the expert slot, so z is the two
            // together, token-major.
            self.counted_dispatch(enc,
                MTLSize::new(gate_groups, 1, used as u64 * n_tokens as u64),
                MTLSize::new(32, pair_nsg as u64, 1),
            );
            enc.end_encoding();
        }
        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &sum6);
            enc.set_bytes(
                0,
                std::mem::size_of::<MulMvIdArgs>() as u64,
                &down_args as *const MulMvIdArgs as *const _,
            );
            for (i, slot) in slots.iter().enumerate() {
                enc.set_buffer(1 + i as u64, Some(&slot[2].0), slot[2].1);
            }
            enc.set_buffer(7, Some(&mbuf), 0);
            enc.set_buffer(8, Some(&obuf), 0);
            if sum6_src == KernelSource::Antirez {
                let span: [u32; 2] = [0, 6];
                enc.set_buffer(9, Some(&obuf), 0);
                enc.set_bytes(10, 8, span.as_ptr() as *const _);
            }
            // The down side asks for no threadgroup memory, and his encoder
            // skips the call entirely rather than passing zero.
            //
            // sum6 carries the token on `y` (`const uint token = tgpig.y`), NOT on
            // z the way pair does. z stays 1 here.
            self.counted_dispatch(enc, 
                MTLSize::new(down_groups, n_tokens as u64, 1),
                MTLSize::new(32, ROUTED_NSG, 1),
            );
            enc.end_encoding();
        }
        cb.commit();
        self.wait_and_charge_gpu(&cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the routed MoE command buffer failed");
        }

        let read = |b: &metal::Buffer, n: usize| {
            let mut v = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(b.contents() as *const f32, v.as_mut_ptr(), n);
            }
            v
        };
        Ok(RoutedMoe {
            gate: read(&gbuf, act_len * n_tokens as usize),
            up: read(&ubuf, act_len * n_tokens as usize),
            mid: read(&mbuf, act_len * n_tokens as usize),
            out: read(&obuf, out_dim as usize * n_tokens as usize),
            // The slots6 path takes no tail: it is the Q2 export's arm, and the
            // chained tail is wired on the ids path the IQ1_S walk uses.
            tail: None,
            shared: None,
        })
    }

    /// The same routed MoE through his `_id_` kernels: ONE buffer a tensor
    /// covering all `n_total_expert` experts, with the kernel doing the expert
    /// indirection itself from `ids`.
    ///
    /// This is the RESIDENT path, the shape `ds4_gpu_routed_moe_one_tensor`
    /// takes with streaming off. V4.1 cannot be resident on a 128 GB box — the
    /// Q2 file is about 341 GB — so his engine never takes it here, and the
    /// point of porting it is to compare the two addressings against the same
    /// reference bytes: the matvec core is shared and only the addressing
    /// differs, so they should agree, and "should" is not a measurement.
    ///
    /// The three tensors are 1.17, 1.17 and 1.49 GB, so they are bound NO-COPY
    /// over the mapped file rather than staged. Metal needs a page-aligned base,
    /// which a tensor offset is not, so each binding is a page-aligned window
    /// plus an inner offset — which is what his own
    /// `ds4_gpu_wrap_model_exact_range` does.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_moe_ids(
        &self,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        // Which layer's expert pool this is. Only the expert-keyed cache uses it: a pool
        // keyed by expert id is per layer, because expert 7 of layer 3 and expert 7 of
        // layer 4 are different weights.
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
    ) -> Result<RoutedMoe> {
        let cb = self.command_buffer_at("routed_moe");
        let b = self.encode_routed_moe(
            cb,
            quant,
            gate,
            up,
            down,
            selected,
            layer,
            x,
            route_weights,
            mid_dim,
            out_dim,
            n_total_expert,
            clamp,
            tail,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the resident routed MoE command buffer failed");
        }
        // THE READ POINT: the MoE's six host copies need the buffer complete.
        self.wait_deferred();
        let t0 = std::time::Instant::now();
        let (moe, n) = b.read_back_counted();
        self.charge_readback(n, t0.elapsed().as_nanos() as u64);
        Ok(moe)
    }

    /// Several slots' routed MoE in ONE command buffer, each at n_tokens=1.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_moe_ids_merged(
        &self,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        slots: &[MergedMoeSlot<'_>],
        layer: u32,
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
    ) -> Result<Vec<RoutedMoe>> {
        let cb = self.command_buffer_at("routed_moe");
        let mut bufs: Vec<RoutedMoeBuffers> = Vec::with_capacity(slots.len());
        for s in slots {
            bufs.push(self.encode_routed_moe(
                cb, quant, gate, up, down, s.selected, layer, s.x, s.route_weights,
                mid_dim, out_dim, n_total_expert, clamp, None,
            )?);
        }
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the merged routed MoE command buffer failed");
        }
        self.wait_deferred();
        let mut results: Vec<RoutedMoe> = Vec::with_capacity(bufs.len());
        for b in &bufs {
            let t0 = std::time::Instant::now();
            let (moe, n) = b.read_back_counted();
            self.charge_readback(n, t0.elapsed().as_nanos() as u64);
            results.push(moe);
        }
        Ok(results)
    }

    /// The routed MoE for several tokens at once, each with its OWN experts.
    ///
    /// `selected` is `n_tokens * used` entries, token-major: token `t`'s experts
    /// occupy `selected[t * used .. (t + 1) * used]`. `route_weights` is laid out
    /// the same way. `x` is `n_tokens * in_dim`.
    ///
    /// This is the entry point the widened decode step will call, and it exists
    /// separately from `routed_moe_ids` so the single-token path keeps exactly the
    /// signature and behaviour production already depends on.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_moe_ids_batch(
        &self,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
        n_tokens: u32,
    ) -> Result<RoutedMoe> {
        let cb = self.command_buffer_at("routed_moe");
        let b = self.encode_routed_moe_n(
            cb, quant, gate, up, down, selected, layer, x, route_weights, mid_dim, out_dim,
            n_total_expert, clamp, tail, n_tokens,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the resident routed MoE command buffer failed");
        }
        // THE READ POINT: the MoE's six host copies need the buffer complete.
        self.wait_deferred();
        let t0 = std::time::Instant::now();
        let (moe, n) = b.read_back_counted();
        self.charge_readback(n, t0.elapsed().as_nanos() as u64);
        Ok(moe)
    }
    ///
    /// The command buffer is the caller's only because the caller is the one that knows
    /// whether anything follows. Nothing is committed or waited here, so the host reads
    /// `routed_moe_ids` performs are NOT performed; the caller does them once its own
    /// submission completes. Returns the buffer handles, which is the same thing
    /// `RoutedMoeBuffers` already is -- this exists so that path is reachable without
    /// duplicating the 400 lines of slab, pool and kernel setup above it.
    #[allow(clippy::too_many_arguments)]
    pub fn routed_moe_ids_into(
        &self,
        cb: &metal::CommandBufferRef,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
    ) -> Result<RoutedMoeBuffers> {
        self.encode_routed_moe(
            cb,
            quant,
            gate,
            up,
            down,
            selected,
            layer,
            x,
            route_weights,
            mid_dim,
            out_dim,
            n_total_expert,
            clamp,
            tail,
        )
    }

    /// Encode the routed MoE into a command buffer the CALLER owns, and hand back the
    /// device buffers rather than host vectors.
    ///
    /// Nothing here commits or waits, so the stage before it -- the router, whose
    /// `encode_router_select` exists for exactly this -- can share the submission.
    ///
    /// What does NOT move is the expert slab. Its `charge_host_site("moe_slab")` entries
    /// are host charges, not command buffers: the slab is a host copy of six experts'
    /// bytes and it costs the same whoever owns the buffer. Chaining this stage buys the
    /// submission, not the slab.
    #[allow(clippy::too_many_arguments)]
    fn encode_routed_moe(
        &self,
        cb: &metal::CommandBufferRef,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        // Which layer's expert pool this is. Only the expert-keyed cache uses it: a pool
        // keyed by expert id is per layer, because expert 7 of layer 3 and expert 7 of
        // layer 4 are different weights.
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
    ) -> Result<RoutedMoeBuffers> {
        // The single-token path is the widened path at n_tokens = 1. Keeping one
        // implementation means the batch case cannot drift from production.
        self.encode_routed_moe_n(
            cb, quant, gate, up, down, selected, layer, x, route_weights, mid_dim, out_dim,
            n_total_expert, clamp, tail, 1,
        )
    }

    /// The routed MoE with an explicit token count.
    ///
    /// WHY THIS IS A SEPARATE LAYER AND NOT A NEW KERNEL. Both served kernels
    /// already read their expert ids per token:
    ///
    ///   * pair (`moe.metal:3601-3605`): `iid1 = tgpig.z / args.nei0` is the
    ///     token, `idx = tgpig.z % args.nei0` the slot, and the id is read from
    ///     `ids + iid1 * args.nbi1`.
    ///   * sum6 (`moe.metal:5917-5918`): `token = tgpig.y`, ids read from
    ///     `ids + token * args.nbi1`.
    ///
    /// `MulMvIdArgs::routed` already sets `nbi1 = selected_experts * 4`, which is
    /// exactly the stride a token-major `[token][used]` id list needs. So a token
    /// axis is a layout and launch-geometry change -- `ids_for_kernel` gains
    /// `n_tokens` rows, the pair grid's `z` spans `used * n_tokens`, the sum6
    /// grid's `y` spans `n_tokens` -- and no kernel or emitter changes at all.
    ///
    /// `selected` is therefore `n_tokens * used` long and laid out token-major
    /// when `n_tokens > 1`; at `n_tokens == 1` it is the flat list it has always
    /// been, so production is unaffected.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn encode_routed_moe_n(
        &self,
        cb: &metal::CommandBufferRef,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
        n_tokens: u32,
    ) -> Result<RoutedMoeBuffers> {
        self.encode_routed_moe_core(
            cb, quant, gate, up, down, selected, layer, x, route_weights, mid_dim, out_dim,
            n_total_expert, clamp, tail, n_tokens, None,
        )
    }

    /// The router (logits matvec + selection) and the routed MoE (+ its chained
    /// tail) in ONE command buffer, the MoE reading the selection from the
    /// router's device buffers (CRSI round 9 step 2, `DS4_V41_DEVICE_ROUTE=1`).
    /// One commit and one wait where the per-stage walk pays three (logits,
    /// router, MoE). Needs the no-copy expert arm. Returns the selection (read
    /// after the wait, for taps) and the MoE result.
    #[allow(clippy::too_many_arguments)]
    pub fn router_then_routed_moe(
        &self,
        ffn_norm: &[f32],
        gate_inp: &[u8],
        gate_kind: PlainWeight,
        n_expert: u32,
        bias: &[f32],
        n_expert_used: u32,
        expert_weight_scale: f32,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        layer: u32,
        mid_dim: u32,
        out_dim: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
    ) -> Result<(RouterSelection, RoutedMoe)> {
        let cb_owned = self.command_buffer_at("routed_moe").to_owned();
        let cb: &metal::CommandBufferRef = &cb_owned;
        let rb = self.encode_router_select(
            cb,
            &[],
            bias,
            n_expert_used,
            expert_weight_scale,
            Some(RouterLogits {
                weight: gate_inp,
                kind: gate_kind,
                in_dim: ffn_norm.len() as u32,
                n_expert,
                x: ffn_norm,
                x_dev: None,
            }),
        )?;
        // Placeholders with the right lengths: on the device-route arm the kernel
        // reads ids and weights from `rb`, never from these.
        let ids = vec![0i32; n_expert_used as usize];
        let w = vec![0f32; n_expert_used as usize];
        let mb = self.encode_routed_moe_core(
            cb, quant, gate, up, down, &ids, layer, ffn_norm, &w, mid_dim, out_dim, n_expert,
            clamp, tail, 1, Some((&rb.selected, &rb.weights)),
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the router + routed MoE command buffer failed");
        }
        self.wait_deferred();
        let t0 = std::time::Instant::now();
        let (sel, n1) = rb.read_back_counted();
        let (moe, n2) = mb.read_back_counted();
        self.charge_readback(n1 + n2, t0.elapsed().as_nanos() as u64);
        Ok((sel, moe))
    }

    /// `router_then_routed_moe` for N slots at one position, in ONE command buffer
    /// (`DS4_V41_BATCH_CHAIN=1`, batched walk only).
    ///
    /// Per slot it encodes exactly what `router_then_routed_moe` encodes -- the
    /// router (logits matvec + selection) from that slot's `ffn_norm`, then the
    /// routed MoE reading the selection from the router's device buffers, with
    /// that slot's own chained tail -- one slot after another into the same
    /// buffer. Every slot gets its own uploads and output buffers, and nothing
    /// waits between the encodes, so the upload pool's cursors are not reset
    /// under a pending read. One commit and one wait where the per-slot walk
    /// pays N (or 3N without DEVICE_ROUTE). Results are in slot order.
    #[allow(clippy::too_many_arguments)]
    pub fn router_then_routed_moe_n(
        &self,
        slots: Vec<(&[f32], Option<MoeTail<'_>>)>,
        gate_inp: &[u8],
        gate_kind: PlainWeight,
        n_expert: u32,
        bias: &[f32],
        n_expert_used: u32,
        expert_weight_scale: f32,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        layer: u32,
        mid_dim: u32,
        out_dim: u32,
        clamp: f32,
    ) -> Result<Vec<(RouterSelection, RoutedMoe)>> {
        if slots.is_empty() {
            bail!("router + routed MoE batch: zero slots");
        }
        // DS4_V41_CHAIN_B_SHEXP_N=1: the shared expert and the MoE tail once for
        // all N slots instead of once per slot. See `router_then_routed_moe_n_wide`
        // for when it applies and why it is bit-identical; when it does not apply
        // this falls through to the per-slot encode below, unchanged.
        if std::env::var("DS4_V41_CHAIN_B_SHEXP_N").as_deref() == Ok("1")
            && Self::chain_b_shexp_n_applies(&slots)
        {
            return self.router_then_routed_moe_n_wide(
                slots, gate_inp, gate_kind, n_expert, bias, n_expert_used, expert_weight_scale,
                quant, gate, up, down, layer, mid_dim, out_dim, clamp,
            );
        }
        let cb_owned = self.command_buffer_at("routed_moe").to_owned();
        let cb: &metal::CommandBufferRef = &cb_owned;
        let mut bufs = Vec::with_capacity(slots.len());
        for (ffn_norm, tail) in slots {
            let rb = self.encode_router_select(
                cb,
                &[],
                bias,
                n_expert_used,
                expert_weight_scale,
                Some(RouterLogits {
                    weight: gate_inp,
                    kind: gate_kind,
                    in_dim: ffn_norm.len() as u32,
                    n_expert,
                    x: ffn_norm,
                    x_dev: None,
                }),
            )?;
            let ids = vec![0i32; n_expert_used as usize];
            let w = vec![0f32; n_expert_used as usize];
            let mb = self.encode_routed_moe_core(
                cb, quant, gate, up, down, &ids, layer, ffn_norm, &w, mid_dim, out_dim, n_expert,
                clamp, tail, 1, Some((&rb.selected, &rb.weights)),
            )?;
            bufs.push((rb, mb));
        }
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the batched router + routed MoE command buffer failed (layer {layer})");
        }
        self.wait_deferred();
        let t0 = std::time::Instant::now();
        let mut n = 0usize;
        let mut out = Vec::with_capacity(bufs.len());
        for (rb, mb) in bufs.iter() {
            let (sel, n1) = rb.read_back_counted();
            let (moe, n2) = mb.read_back_counted();
            n += n1 + n2;
            out.push((sel, moe));
        }
        self.charge_readback(n, t0.elapsed().as_nanos() as u64);
        Ok(out)
    }

    /// `router_then_routed_moe_n_wide` fed from the DEVICE (DS4_V41_CHAIN_B_DEVICE_IN):
    /// each slot's ffn_norm / after_attn / ffn_split are the phase-A output chain's own
    /// buffers (`AttnAfterBuffers`), stacked by blit into the same contiguous layout the
    /// host path uploads, and everything is encoded into `cb` -- the phase-A carrier,
    /// still open. Nothing is committed here: the caller commits once and waits once,
    /// then calls [`Self::wide_dev_read`]. Same kernels, same inputs, same order per slot.
    #[allow(clippy::too_many_arguments)]
    pub fn router_then_routed_moe_n_wide_dev(
        &self,
        cb: &metal::CommandBufferRef,
        slots: &[&AttnAfterBuffers],
        t0: MoeTail<'_>,
        gate_inp: &[u8],
        gate_kind: PlainWeight,
        n_expert: u32,
        bias: &[f32],
        n_expert_used: u32,
        expert_weight_scale: f32,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        layer: u32,
        mid_dim: u32,
        out_dim: u32,
        clamp: f32,
    ) -> Result<WideDevPending> {
        let n_slots = slots.len();
        if n_slots < 2 {
            bail!("wide dev chain: {n_slots} slots");
        }
        let n_hc = t0.n_hc;
        if n_hc != 4 {
            bail!("wide dev chain: n_hc {n_hc}");
        }
        let d = out_dim as usize;
        let hc_values = (n_hc * out_dim) as usize;
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        let in_dim = slots[0].norm_len;
        for s in slots {
            if s.norm_len != in_dim || s.after_len != hc_values || s.split_len != mix_hc {
                bail!(
                    "wide dev chain: norm {} / after {} / split {} for in {in_dim} / {hc_values} / {mix_hc}",
                    s.norm_len, s.after_len, s.split_len
                );
            }
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let mut bufs = Vec::with_capacity(n_slots);
        for s in slots {
            let rb = self.encode_router_select(
                cb,
                &[],
                bias,
                n_expert_used,
                expert_weight_scale,
                Some(RouterLogits {
                    weight: gate_inp,
                    kind: gate_kind,
                    in_dim: in_dim as u32,
                    n_expert,
                    x: &[],
                    x_dev: Some(&s.norm),
                }),
            )?;
            let ids = vec![0i32; n_expert_used as usize];
            let w = vec![0f32; n_expert_used as usize];
            let mb = self.encode_routed_moe_core_x(
                cb, quant, gate, up, down, &ids, layer, &[], &w, mid_dim, out_dim, n_expert,
                clamp, None, 1, Some((&rb.selected, &rb.weights)), Some((&s.norm, in_dim)),
            )?;
            bufs.push((rb, mb));
        }
        // Stack the slots' rows exactly as the host path's extend_from_slice does.
        let xbuf = self.out_buffer((n_slots * in_dim * 4) as u64, shared);
        let rbuf = self.out_buffer((n_slots * hc_values * 4) as u64, shared);
        let spbuf = self.out_buffer((n_slots * mix_hc * 4) as u64, shared);
        {
            let blit = cb.new_blit_command_encoder();
            for (i, s) in slots.iter().enumerate() {
                blit.copy_from_buffer(&s.norm, 0, &xbuf, (i * in_dim * 4) as u64, (in_dim * 4) as u64);
                blit.copy_from_buffer(&s.after, 0, &rbuf, (i * hc_values * 4) as u64, (hc_values * 4) as u64);
                blit.copy_from_buffer(&s.split, 0, &spbuf, (i * mix_hc * 4) as u64, (mix_hc * 4) as u64);
            }
            blit.end_encoding();
        }
        let shbuf = self.encode_shared_expert_n(
            cb,
            &xbuf,
            n_slots * in_dim,
            t0.shexp.gate,
            t0.shexp.gate_kind,
            t0.shexp.up,
            t0.shexp.up_kind,
            t0.shexp.down,
            t0.shexp.down_kind,
            out_dim,
            t0.n_ff,
            t0.shexp_clamp,
            n_slots as u32,
        )?;
        let blockbuf = self.out_buffer((n_slots * d * 4) as u64, shared);
        {
            let pso = self.pipeline("kernel_add2_f32")?;
            let width = pso.max_total_threads_per_threadgroup().min(256);
            let groups = (out_dim as u64 + width - 1) / width;
            for (i, (_, mb)) in bufs.iter().enumerate() {
                let off = (i * d * 4) as u64;
                let enc = cb.new_compute_command_encoder();
                self.set_pipeline(enc, &pso);
                enc.set_bytes(0, 4, &out_dim as *const u32 as *const _);
                enc.set_buffer(1, Some(&mb.out), 0);
                enc.set_buffer(2, Some(&shbuf), off);
                enc.set_buffer(3, Some(&blockbuf), off);
                self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(width, 1, 1));
                enc.end_encoding();
            }
        }
        self.encode_bf16(cb, &blockbuf, (n_slots * d) as u64)?;
        let residbuf = self.out_buffer((n_slots * hc_values * 4) as u64, shared);
        self.encode_hc_expand_n(
            cb, &blockbuf, 0, &rbuf, &spbuf, &residbuf, out_dim, n_hc, true, n_slots as u32,
        )?;
        Ok(WideDevPending { bufs, shbuf, blockbuf, residbuf, d, hc_values })
    }

    /// Read what [`Self::router_then_routed_moe_n_wide_dev`] encoded, after the caller's
    /// single wait on the buffer that carried it.
    pub fn wide_dev_read(&self, p: WideDevPending) -> Vec<(RouterSelection, RoutedMoe)> {
        let t0 = std::time::Instant::now();
        let (d, hc_values) = (p.d, p.hc_values);
        let read = |b: &metal::Buffer, off: usize, len: usize| {
            let mut v = vec![0.0f32; len];
            unsafe {
                std::ptr::copy_nonoverlapping((b.contents() as *const f32).add(off), v.as_mut_ptr(), len);
            }
            v
        };
        let mut n = 0usize;
        let mut out = Vec::with_capacity(p.bufs.len());
        for (i, (rb, mb)) in p.bufs.iter().enumerate() {
            let (sel, n1) = rb.read_back_counted();
            let (mut moe, n2) = mb.read_back_counted();
            moe.tail = Some((read(&p.blockbuf, i * d, d), read(&p.residbuf, i * hc_values, hc_values)));
            moe.shared = Some(read(&p.shbuf, i * d, d));
            n += n1 + n2 + (d + hc_values + d) * 4;
            out.push((sel, moe));
        }
        self.charge_readback(n, t0.elapsed().as_nanos() as u64);
        out
    }

    /// Whether `DS4_V41_CHAIN_B_SHEXP_N=1` can take these slots: more than one,
    /// every slot chained a tail, all tails share one set of shared-expert weights
    /// and scalars, `n_hc == 4`, and all three shared-expert matvecs are on an arm
    /// whose grid-y token axis computes each column exactly as the one-token launch
    /// does (Q5_K, Q6_K, F32, BF16 -- the same set `encode_shared_expert_n` admits).
    /// `DS4_V41_Q5K_TOK=1` swaps Q5_K's N > 1 launch for a different kernel, so it
    /// is excluded rather than assumed identical.
    fn chain_b_shexp_n_applies(slots: &[(&[f32], Option<MoeTail<'_>>)]) -> bool {
        if slots.len() < 2 {
            return false;
        }
        if std::env::var("DS4_V41_Q5K_TOK").as_deref() == Ok("1") {
            return false;
        }
        let Some(t0) = slots[0].1 else { return false };
        let has_axis = |k: PlainWeight| {
            matches!(
                k,
                PlainWeight::Q5_K | PlainWeight::Q6_K | PlainWeight::F32 | PlainWeight::BF16
            )
        };
        let w0 = t0.shexp;
        if t0.n_hc != 4
            || !(has_axis(w0.gate_kind) && has_axis(w0.up_kind) && has_axis(w0.down_kind))
        {
            return false;
        }
        let same = |a: &[u8], b: &[u8]| a.as_ptr() == b.as_ptr() && a.len() == b.len();
        let in_dim = slots[0].0.len();
        slots.iter().all(|(x, t)| match t {
            None => false,
            Some(t) => {
                x.len() == in_dim
                    && t.n_hc == t0.n_hc
                    && t.n_ff == t0.n_ff
                    && t.shexp_clamp.to_bits() == t0.shexp_clamp.to_bits()
                    && same(t.shexp.gate, w0.gate)
                    && same(t.shexp.up, w0.up)
                    && same(t.shexp.down, w0.down)
                    && t.shexp.gate_kind == w0.gate_kind
                    && t.shexp.up_kind == w0.up_kind
                    && t.shexp.down_kind == w0.down_kind
            }
        })
    }

    /// `router_then_routed_moe_n` with the shared expert and the MoE tail
    /// encoded ONCE for all N slots (`DS4_V41_CHAIN_B_SHEXP_N=1`).
    ///
    /// Per slot it still encodes the router and the routed MoE exactly as the
    /// per-slot arm does, but with no tail. Then, in the same command buffer:
    ///
    /// - the shared expert over the N `ffn_norm` rows stacked in slot order,
    ///   through `encode_shared_expert_n` -- the encoder the old batched path's
    ///   `shared_expert_n` uses. Its matvecs are the per-slot arm's kernels with
    ///   the token on grid y: each threadgroup reads only its own column's input
    ///   slice and writes only its own output row, so every column's reduction
    ///   order is the one-token launch's (gated bit-for-bit in
    ///   `tests/v41_shexp_token_axis.rs`, `v41_q5k_matvec_token_axis.rs` and
    ///   `v41_f32_matvec_token_axis.rs`). The SwiGLU and BF16 rounds are flat.
    /// - one `kernel_add2_f32` per slot (routed + shared into a stacked block),
    ///   bound at that slot's offset: the same elementwise add.
    /// - one BF16 round over the N blocks and one `kernel_dsv4_hc_expand4` with
    ///   `n_tokens = N` over stacked residuals and splits, as
    ///   `round_then_expand_n` does (gated in `tests/v41_hc_expand_token_axis.rs`).
    #[allow(clippy::too_many_arguments)]
    fn router_then_routed_moe_n_wide(
        &self,
        slots: Vec<(&[f32], Option<MoeTail<'_>>)>,
        gate_inp: &[u8],
        gate_kind: PlainWeight,
        n_expert: u32,
        bias: &[f32],
        n_expert_used: u32,
        expert_weight_scale: f32,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        layer: u32,
        mid_dim: u32,
        out_dim: u32,
        clamp: f32,
    ) -> Result<Vec<(RouterSelection, RoutedMoe)>> {
        let n_slots = slots.len();
        let t0 = slots[0].1.expect("chain_b_shexp_n_applies checked every tail");
        let n_hc = t0.n_hc;
        let d = out_dim as usize;
        let hc_values = (n_hc * out_dim) as usize;
        let mix_hc = 2 * n_hc as usize + (n_hc * n_hc) as usize;
        let in_dim = slots[0].0.len();
        let mut x_all: Vec<f32> = Vec::with_capacity(n_slots * in_dim);
        let mut resid_all: Vec<f32> = Vec::with_capacity(n_slots * hc_values);
        let mut split_all: Vec<f32> = Vec::with_capacity(n_slots * mix_hc);
        for (x, t) in slots.iter() {
            let t = t.expect("chain_b_shexp_n_applies checked every tail");
            if t.after_attn.len() != hc_values {
                bail!("moe tail: {} residual floats for {n_hc} x {out_dim}", t.after_attn.len());
            }
            if t.ffn_split.len() != mix_hc {
                bail!("moe tail: {} split floats for a {mix_hc}-wide row", t.ffn_split.len());
            }
            x_all.extend_from_slice(x);
            resid_all.extend_from_slice(t.after_attn);
            split_all.extend_from_slice(t.ffn_split);
        }

        let cb_owned = self.command_buffer_at("routed_moe").to_owned();
        let cb: &metal::CommandBufferRef = &cb_owned;
        let mut bufs = Vec::with_capacity(n_slots);
        for (ffn_norm, _) in slots.iter() {
            let ffn_norm: &[f32] = ffn_norm;
            let rb = self.encode_router_select(
                cb,
                &[],
                bias,
                n_expert_used,
                expert_weight_scale,
                Some(RouterLogits {
                    weight: gate_inp,
                    kind: gate_kind,
                    in_dim: ffn_norm.len() as u32,
                    n_expert,
                    x: ffn_norm,
                    x_dev: None,
                }),
            )?;
            let ids = vec![0i32; n_expert_used as usize];
            let w = vec![0f32; n_expert_used as usize];
            let mb = self.encode_routed_moe_core(
                cb, quant, gate, up, down, &ids, layer, ffn_norm, &w, mid_dim, out_dim, n_expert,
                clamp, None, 1, Some((&rb.selected, &rb.weights)),
            )?;
            bufs.push((rb, mb));
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let mkf = |v: &[f32]| {
            self.counted_buffer_with_data(v.as_ptr() as *const _, (v.len() * 4) as u64, shared)
        };
        let xbuf = mkf(&x_all);
        let shbuf = self.encode_shared_expert_n(
            cb,
            &xbuf,
            x_all.len(),
            t0.shexp.gate,
            t0.shexp.gate_kind,
            t0.shexp.up,
            t0.shexp.up_kind,
            t0.shexp.down,
            t0.shexp.down_kind,
            out_dim,
            t0.n_ff,
            t0.shexp_clamp,
            n_slots as u32,
        )?;
        let blockbuf = self.out_buffer((n_slots * d * 4) as u64, shared);
        {
            // routed + shared -> block, per slot, at that slot's row of the
            // stacked shared output and block. `encode_add2`'s dispatch with
            // offsets on the bindings.
            let pso = self.pipeline("kernel_add2_f32")?;
            let width = pso.max_total_threads_per_threadgroup().min(256);
            let groups = (out_dim as u64 + width - 1) / width;
            for (i, (_, mb)) in bufs.iter().enumerate() {
                let off = (i * d * 4) as u64;
                let enc = cb.new_compute_command_encoder();
                self.set_pipeline(enc, &pso);
                enc.set_bytes(0, 4, &out_dim as *const u32 as *const _);
                enc.set_buffer(1, Some(&mb.out), 0);
                enc.set_buffer(2, Some(&shbuf), off);
                enc.set_buffer(3, Some(&blockbuf), off);
                self.counted_dispatch(enc, MTLSize::new(groups, 1, 1), MTLSize::new(width, 1, 1));
                enc.end_encoding();
            }
        }
        self.encode_bf16(cb, &blockbuf, (n_slots * d) as u64)?;
        let rbuf = mkf(&resid_all);
        let spbuf = mkf(&split_all);
        let residbuf = self.out_buffer((n_slots * hc_values * 4) as u64, shared);
        self.encode_hc_expand_n(
            cb, &blockbuf, 0, &rbuf, &spbuf, &residbuf, out_dim, n_hc, true, n_slots as u32,
        )?;
        cb.commit();
        self.wait_and_charge_gpu(cb);
        if cb.status() == metal::MTLCommandBufferStatus::Error {
            bail!("the batched router + routed MoE + wide shared expert command buffer failed (layer {layer})");
        }
        self.wait_deferred();
        let t0 = std::time::Instant::now();
        let read = |b: &metal::Buffer, off: usize, len: usize| {
            let mut v = vec![0.0f32; len];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (b.contents() as *const f32).add(off),
                    v.as_mut_ptr(),
                    len,
                );
            }
            v
        };
        let mut n = 0usize;
        let mut out = Vec::with_capacity(n_slots);
        for (i, (rb, mb)) in bufs.iter().enumerate() {
            let (sel, n1) = rb.read_back_counted();
            let (mut moe, n2) = mb.read_back_counted();
            moe.tail = Some((read(&blockbuf, i * d, d), read(&residbuf, i * hc_values, hc_values)));
            moe.shared = Some(read(&shbuf, i * d, d));
            n += n1 + n2 + (d + hc_values + d) * 4;
            out.push((sel, moe));
        }
        self.charge_readback(n, t0.elapsed().as_nanos() as u64);
        Ok(out)
    }

    fn encode_routed_moe_core_x(
        &self,
        cb: &metal::CommandBufferRef,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
        n_tokens: u32,
        // CRSI round 9 step 2: the router's own device buffers (selected ids,
        // route weights). With these the kernel reads the selection where the
        // router wrote it, so nothing crosses the host between router and MoE.
        // Only the no-copy arm can take them: the slab and the expert cache both
        // need the ids on the host to know what to copy.
        dev_route: Option<(&metal::Buffer, &metal::Buffer)>,
        // DS4_V41_CHAIN_B_DEVICE_IN: the activation already on the device (buffer,
        // float count), written earlier in this same command buffer. `x` is then
        // ignored entirely, contents and length.
        x_dev: Option<(&metal::Buffer, usize)>,
    ) -> Result<RoutedMoeBuffers> {
        let x_len = x_dev.map(|(_, n)| n).unwrap_or(x.len());
        let n_tokens = n_tokens as usize;
        if n_tokens == 0 {
            bail!("routed MoE: zero tokens");
        }
        if selected.len() % n_tokens != 0 {
            bail!(
                "routed ids: {} experts is not a whole number of tokens at {n_tokens}",
                selected.len()
            );
        }
        let used = selected.len() / n_tokens;
        if used == 0 || route_weights.len() != used * n_tokens {
            bail!(
                "routed ids: {n_tokens} tokens x {used} experts and {} weights",
                route_weights.len()
            );
        }
        if x_len % n_tokens != 0 {
            bail!("routed MoE: {} activations is not {n_tokens} whole tokens", x_len);
        }
        let in_dim = (x_len / n_tokens) as u32;
        // Per-layer, from the loader's block layout. UD-IQ1_S mixes IQ1_S
        // gate/up with an IQ2_XXS down inside one model, so neither the stride
        // nor the kernel can be a model-wide constant.
        let (pair_name, gate_row_bytes) = quant.pair_kernel(in_dim)?;
        let (sum6_name, down_row_bytes) = quant.sum6_kernel(mid_dim)?;
        let gate_expert_bytes = gate_row_bytes * mid_dim as u64;
        let down_expert_bytes = down_row_bytes * out_dim as u64;
        let gate_tensor_bytes = gate_expert_bytes * n_total_expert as u64;
        let down_tensor_bytes = down_expert_bytes * n_total_expert as u64;
        for (what, sp, len) in [
            ("gate", gate, gate_tensor_bytes),
            ("up", up, gate_tensor_bytes),
            ("down", down, down_tensor_bytes),
        ] {
            if sp.offset as u64 + len > sp.bytes.len() as u64 {
                bail!(
                    "routed ids: the {what} tensor needs {len} B at offset {} of a {} B \
                     mapping",
                    sp.offset,
                    sp.bytes.len()
                );
            }
        }

        // The two `_id_` kernels are swappable; ours bake NSG as a constexpr
        // rather than taking it as a function constant, so only his need
        // specialising.
        // Ours is the only source for a kernel his library does not define,
        // which is every IQ1_S arm.
        let pair_src = self.source_for_available(pair_name)?;
        let sum6_src = self.source_for_available(sum6_name)?;
        self.note(pair_name, pair_src);
        self.note(sum6_name, sum6_src);
        let pair = match pair_src {
            KernelSource::Antirez => {
                self.specialised_shorts(pair_name, &[(600, ROUTED_NSG as i16)], &[])?
            }
            KernelSource::Ours => self.ours_pipeline(pair_name)?,
        };
        let sum6 = match sum6_src {
            KernelSource::Antirez => {
                self.specialised_shorts(sum6_name, &[(600, ROUTED_NSG as i16)], &[])?
            }
            KernelSource::Ours => self.ours_pipeline(sum6_name)?,
        };

        let shared = MTLResourceOptions::StorageModeShared;
        // A page-aligned no-copy window, plus the inner offset the binding needs.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        // Per span, so the three may live in three different mappings.
        let wrap = |sp: ExpertSpan<'_>, len: u64| -> Result<(metal::Buffer, u64)> {
            let off = sp.offset;
            let base = off - (off % page);
            let span = (off - base) as u64 + len;
            let span = (span + page as u64 - 1) & !(page as u64 - 1);
            if base as u64 + span > sp.bytes.len() as u64 {
                bail!("the page-aligned window runs past the mapping");
            }
            // Through the SAME window cache `weight_buffer` uses. This used to
            // build a fresh no-copy buffer over the whole expert tensor on every
            // call -- three a layer, 120 a token, each over ~885 MB -- while the
            // non-routed weights had been cached all along. The cache keys on the
            // page-aligned base and span, so an expert tensor resolves to one
            // buffer for the life of the bridge.
            let fresh = || {
                self.device.new_buffer_with_bytes_no_copy(
                    unsafe { sp.bytes.as_ptr().add(base) } as *const _,
                    span,
                    shared,
                    None,
                )
            };
            // DS4_V41_MOE_WINDOW_CACHE=0 restores the uncached behaviour, so the
            // two arms run from ONE binary. Rebuilding between arms would make
            // the comparison a comparison of binaries.
            let buf = if std::env::var("DS4_V41_MOE_WINDOW_CACHE").as_deref() == Ok("0") {
                fresh()
            } else {
                let mut cache = self.windows.lock().unwrap();
                let key = (unsafe { sp.bytes.as_ptr().add(base) } as usize, span);
                if !cache.contains_key(&key) {
                    let win = fresh();
                    // CRSI round 15 (DS4_V41_PIN_EXPERTS=1): PIN_WINDOWS pins only the
                    // ~5 GiB of non-expert windows, so the 66 GB of routed-expert
                    // windows stay soft-faulted by the GPU and the wired set churns
                    // (row 219: file-backed 73 -> 20 GB with flat pageins). Pin each
                    // expert tensor's window into the same residency set when it is
                    // first built.
                    if std::env::var("DS4_V41_PIN_EXPERTS").as_deref() == Ok("1") {
                        self.pin_resident(&win);
                    }
                    cache.insert(key, win);
                }
                cache[&key].clone()
            };
            Ok((buf, (off - base) as u64))
        };
        // The experts the kernel will actually read, made resident FIRST.
        //
        // The whole tensor is bound no-copy over an mmap, so the kernel faults
        // the pages it touches -- and a page fault taken inside a GPU kernel is
        // the slowest way this machine can read a byte. Measured: the MoE is
        // 58.7% of a token's time at 0.53 GB/s, against 6.84 GB/s for the same
        // NVMe read sequentially by the host. Only 6 of 384 experts are read, and
        // the host knows which, so it can fault them in first.
        //
        // MEASURED AND OFF BY DEFAULT. The A/B says the hypothesis was wrong:
        //
        //   prefetch off   routed_moe 3430 ms   85.75 ms a layer
        //   prefetch on    routed_moe 3508 ms   87.71 ms a layer, + 239 ms of prefetch
        //
        // The prefetch itself reads 41.5 MB a layer in 5.98 ms -- about 6.9 GB/s,
        // the full sequential rate for this NVMe -- so the bytes ARE available at
        // speed and faulting them in first makes the kernel no faster. Whatever
        // the MoE's 85 ms a layer is, it is not waiting on page faults.
        //
        // Kept behind DS4_V41_MOE_PREFETCH=1 because it is the evidence for that
        // sentence, and a negative result deleted is a negative result someone
        // repeats.
        if std::env::var("DS4_V41_MOE_PREFETCH").as_deref() == Ok("1") {
            let started = std::time::Instant::now();
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let mut touched = 0u64;
            let mut acc = 0u64;
            for &e in selected {
                if e < 0 || e as u32 >= n_total_expert {
                    continue;
                }
                let e = e as u64;
                for (sp, per_expert) in [
                    (gate, gate_expert_bytes),
                    (up, gate_expert_bytes),
                    (down, down_expert_bytes),
                ] {
                    let from = sp.offset as u64 + e * per_expert;
                    let to = from + per_expert;
                    if to > sp.bytes.len() as u64 {
                        continue;
                    }
                    // One byte a page is enough to fault it in, and reading more
                    // would just move bytes the GPU is about to read anyway.
                    let mut at = from as usize;
                    while at < to as usize {
                        acc = acc.wrapping_add(sp.bytes[at] as u64);
                        at += page;
                    }
                    touched += per_expert;
                }
            }
            // `acc` must be observed or the loop is dead code and faults nothing.
            std::hint::black_box(acc);
            self.charge_host_site("moe_prefetch", started.elapsed().as_nanos() as u64);
            let _ = touched;
        }
        // Two ways to give the kernel its weights, and the question is which is
        // faster rather than which is tidier.
        //
        // The default binds a no-copy window over the whole expert tensor and
        // lets the kernel read the six it needs out of ~885 MB of file-backed
        // mapping. The slab path instead COPIES those six into an allocated
        // buffer and renumbers the ids to 0..5 -- which is what the reference's
        // own host does, filling a slab by `pread`. `nb02` is already the
        // per-expert stride, so a six-expert slab needs no kernel change.
        //
        // It costs a 41.5 MB memcpy a layer. Against 85 ms a layer at an
        // effective 0.49 GB/s, that is worth measuring: the prefetch showed the
        // bytes are available at 6.9 GB/s, so if binding the file is what is
        // slow, paying the copy wins easily.
        // DEFAULT ON, measured. A/B/B/A over 14 warm positions an arm, UD-IQ1_S:
        //
        //   slab=0   median 4.5 s a token   (4.4 - 4.9)
        //   slab=1   median 1.3 s a token   (1.3 - 1.4)   3.46x, arms disjoint
        //
        //   routed_moe   3425 ms -> 106 ms   85.6 -> 2.65 ms a layer
        //   the memcpy              401 ms   10.0 ms a layer
        //   argmaxes                identical
        //
        // slab=0 was slower in BOTH its positions, first and last, so the
        // difference is not the within-run drift that made the earlier
        // window-cache A/B need four arms to read.
        //
        // The trade is 0.30 -> 1.98 GiB uploaded a token, which is the copy, and
        // it is worth it by a factor of three.
        let slab = std::env::var("DS4_V41_MOE_SLAB").as_deref() != Ok("0");
        // DS4_V41_EXPERT_CACHE=<slots per layer> keys the pool by EXPERT ID instead of by
        // selection order, so a repeat costs nothing at all -- no bytes, no copy, just a
        // different slot index for the kernel.
        //
        // Default 72 slots/layer on the served path: measured 5.146 -> 6.852 tok/s
        // warm decode on UD-IQ1_S (16 generated after three 16-token warm-ups,
        // 5-token prompt), at ~18.5 GiB resident over the 40 layers, with the
        // output pool's idle window at 128 tokens and its cap at 1.5 GiB. 80 slots
        // and above regressed (96 slots is 24.7 GiB and thrashes the page cache),
        // so 72 is the measured knee. `DS4_V41_EXPERT_CACHE=0` disables it, 48 is
        // the cheaper ~15 GiB setting, and a smaller number is honoured.
        let env_slots = std::env::var("DS4_V41_EXPERT_CACHE").ok();
        // The pool has to hold every DISTINCT expert the call selects, not
        // `used` of them. With a token axis `selected` is `n_tokens * used`
        // long and the tokens are given disjoint sets, so a pool sized against
        // `used` alone would pass this filter and then evict experts WITHIN a
        // single call -- `slot_for` would hand back the slot it had just
        // overwritten, and token 0's gate would be read from token 3's weights.
        // The kernel would still run and still return numbers, which is why
        // this has to be a refusal and not a warning.
        let distinct = {
            let mut ids: Vec<i32> = selected.to_vec();
            ids.sort_unstable();
            ids.dedup();
            ids.len() as u32
        };
        let cache_slots: Option<u32> = env_slots
            .as_deref()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|s| *s >= distinct)
            .or_else(|| match env_slots.as_deref() {
                Some("0") | Some("off") | Some("none") => None,
                None => Some(72).filter(|s| *s >= distinct),
                Some(_) => None,
            });
        let mut slab_ids: Vec<i32> = Vec::new();
        let (gbuf_w, g_inner, ubuf_w, u_inner, dbuf_w, d_inner, src0_experts) =
            if let Some(slots) = cache_slots {
            // Say what this cache ACTUALLY costs, once per process.
            //
            // The knob names SLOTS PER LAYER, and the bytes behind a slot depend
            // on the export's per-layer expert types, so a slot count is not a
            // budget and cannot be compared with one. A paired measurement
            // against another engine states its cache in GiB; without this line
            // the two budgets can only be assumed equal, which is the assumption
            // that turns a cache comparison into an engine claim.
            {
                static REPORTED: std::sync::Once = std::sync::Once::new();
                REPORTED.call_once(|| {
                    let per_layer =
                        slots as u64 * (2 * gate_expert_bytes + down_expert_bytes);
                    let gib = (1u64 << 30) as f64;
                    eprintln!(
                        "ds4_metal: V4.1 expert cache {slots} slots/layer = {:.2} GiB a \
                         layer, {:.2} GiB over {} layers (owned and kept for the process); \
                         this layer's expert bytes gate/up {gate_expert_bytes} down \
                         {down_expert_bytes}",
                        per_layer as f64 / gib,
                        (per_layer * crate::v41_step::N_LAYER as u64) as f64 / gib,
                        crate::v41_step::N_LAYER,
                    );
                });
            }
            let started = std::time::Instant::now();
            let mut pools = self.expert_pool.lock().unwrap();
            let pool = pools.entry(layer).or_insert_with(|| LayerPool {
                bufs: [
                    // KEPT: the expert-id pool holds these for the life of the
                    // process, so they must never go on the scratch free list.
                    self.out_buffer_kept(
                        slots as u64 * gate_expert_bytes,
                        MTLResourceOptions::StorageModeShared,
                    ),
                    self.out_buffer_kept(
                        slots as u64 * gate_expert_bytes,
                        MTLResourceOptions::StorageModeShared,
                    ),
                    self.out_buffer_kept(
                        slots as u64 * down_expert_bytes,
                        MTLResourceOptions::StorageModeShared,
                    ),
                ],
                owner: vec![-1; slots as usize],
                used_at: vec![0; slots as usize],
                clock: 0,
                hits: 0,
                misses: 0,
            });
            // Slots first, then the copies, so the misses can run at depth exactly as the
            // slab's do. A hit contributes no unit at all, which is the whole mechanism.
            let roles: [(ExpertSpan<'_>, u64, usize); 3] = [
                (gate, gate_expert_bytes, 0),
                (up, gate_expert_bytes, 1),
                (down, down_expert_bytes, 2),
            ];
            let mut units: Vec<(usize, usize, usize)> = Vec::new();
            let mut copied = 0u64;
            for &e in selected {
                if e < 0 || e as u32 >= n_total_expert {
                    bail!("routed ids: expert {e} is outside 0..{n_total_expert}");
                }
                let (slotn, hit) = pool.slot_for(e);
                slab_ids.push(slotn as i32);
                // Charge the READ, not the copy: this expert's bytes go to the
                // kernel whether the slot was reused or freshly copied, so the
                // site's read total is what it actually streamed. Relaxed and
                // atomic for the same reason as the hit counter below -- this
                // runs inside the expert-pool lock. See
                // `BridgeCost::by_site_read_bytes`.
                {
                    let read = gate_expert_bytes + gate_expert_bytes + down_expert_bytes;
                    if let Some((site, _)) = *self.open_site.lock().unwrap() {
                        self.live_read_bytes[site]
                            .fetch_add(read, std::sync::atomic::Ordering::Relaxed);
                    }
                    // Per-layer read/copy totals. Expert shapes are uniform
                    // WITHIN a layer and not across layers, so the identity the
                    // mechanism predicts -- read/copy == ids/misses, exactly --
                    // holds per layer; over the whole step it holds only to the
                    // extent the layers' shapes agree. A probe checking it
                    // globally would be checking an average and would have to
                    // tolerate several percent; this makes the check exact.
                    let li = layer as usize;
                    self.live_lread[li].fetch_add(read, std::sync::atomic::Ordering::Relaxed);
                    if !hit {
                        self.live_lcopy[li].fetch_add(read, std::sync::atomic::Ordering::Relaxed);
                        self.live_lmiss[li].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.live_lids[li].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                // Relaxed, and NOT the cost mutex: this runs inside the
                // expert-pool lock, and taking `cost` under it would invent a
                // second lock order for a counter.
                self.live_expert[usize::from(hit)]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if hit {
                    continue;
                }
                for (sp, per, r) in roles.iter() {
                    let from = sp.offset + (e as u64 * *per) as usize;
                    if from + *per as usize > sp.bytes.len() {
                        bail!("routed ids: expert {e}'s slice runs past its mapping");
                    }
                    units.push((
                        sp.bytes.as_ptr() as usize + from,
                        pool.bufs[*r].contents() as usize + slotn * *per as usize,
                        *per as usize,
                    ));
                    copied += *per;
                }
            }
            let use_pread = std::env::var("DS4_V41_SLAB_PREAD").as_deref() != Ok("0");
            let copy_unit = move |&(src, dst, len): &(usize, usize, usize)| unsafe {
                if use_pread
                    && crate::quantized_experts::pread_span(
                        src as *const u8,
                        dst as *mut u8,
                        len,
                    )
                {
                    return;
                }
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
            };
            if units.len() > 1 {
                let per_thread = units.len().div_ceil(units.len().min(18));
                std::thread::scope(|sc| {
                    for chunk in units.chunks(per_thread) {
                        sc.spawn(move || chunk.iter().for_each(copy_unit));
                    }
                });
            } else {
                units.iter().for_each(copy_unit);
            }
            let (gb, ub, db) =
                (pool.bufs[0].clone(), pool.bufs[1].clone(), pool.bufs[2].clone());
            drop(pools);
            self.charge_up(copied);
            self.cost.lock().unwrap().slab_bytes += copied;
            self.charge_host_site("moe_slab", started.elapsed().as_nanos() as u64);
            (gb, 0u64, ub, 0u64, db, 0u64, slots)
        } else if slab {
            let started = std::time::Instant::now();
            // One slab slot per ENTRY of `selected`, which is `n_tokens * used`
            // when a token axis is in play -- NOT `used`. The loop below writes
            // slot `i` for the i-th entry, so sizing this at `used` would make
            // the second token's first expert overwrite the first token's first
            // expert, and every token would then read a neighbour's weights
            // while the kernel faithfully indexed the ids it was handed.
            let n_ids = selected.len() as u64;
            let gate_len = n_ids * gate_expert_bytes;
            let down_len = n_ids * down_expert_bytes;
            let gb = self.expert_slab(0, gate_len);
            let ub = self.expert_slab(1, gate_len);
            let db = self.expert_slab(2, down_len);
            // Straight from the mapping into the GPU buffer: one copy, not two,
            // and no allocation after the first layer.
            //
            // The three roles are copied CONCURRENTLY. 1.66 GB a token in 125 ms
            // is 13 GB/s, which is the page-cache read rate rather than memcpy's,
            // and the three destinations are disjoint buffers fed from disjoint
            // source ranges -- so there is nothing to serialise but the work
            // itself. DS4_V41_MOE_SLAB_THREADS=1 forces the serial path for the
            // A/B.
            for (slot, &e) in selected.iter().enumerate() {
                if e < 0 || e as u32 >= n_total_expert {
                    bail!("routed ids: expert {e} is outside 0..{n_total_expert}");
                }
                for (sp, per) in
                    [(gate, gate_expert_bytes), (up, gate_expert_bytes), (down, down_expert_bytes)]
                {
                    let from = sp.offset + (e as u64 * per) as usize;
                    if from + per as usize > sp.bytes.len() {
                        bail!("routed ids: expert {e}'s slice runs past its mapping");
                    }
                }
                slab_ids.push(slot as i32);
            }
            let roles: [(ExpertSpan<'_>, u64, usize); 3] = [
                (gate, gate_expert_bytes, gb.contents() as usize),
                (up, gate_expert_bytes, ub.contents() as usize),
                (down, down_expert_bytes, db.contents() as usize),
            ];
            // One unit per (role, expert): six experts x three roles is
            // EIGHTEEN independent copies a layer, and the shape before this
            // ran them at depth THREE -- one thread a role, copying its six
            // serially. At this block size the reads are latency-bound rather
            // than bandwidth-bound (3.3 MB a block, far under the device's
            // sequential rate), so the DEPTH is the lever and not the thread
            // count per se: the engram read in this same engine went 5.15 ms
            // serial to 0.82 ms at depth 16 for exactly this reason.
            //
            // SAFETY of the concurrency: every unit's destination is a distinct
            // byte range -- a role's buffer at `slot * per`, and the three
            // buffers are different allocations -- so no two units write the
            // same byte. The sources are read-only mappings. Nothing is shared
            // mutably, which is why the units can be split any way at all.
            let units: Vec<(usize, usize, usize)> = roles
                .iter()
                .flat_map(|(sp, per, dst)| {
                    selected.iter().enumerate().map(move |(slot, &e)| {
                        (
                            sp.bytes.as_ptr() as usize + sp.offset + (e as u64 * *per) as usize,
                            *dst + (slot as u64 * *per) as usize,
                            *per as usize,
                        )
                    })
                })
                .collect();
            // `DS4_V41_MOE_SLAB_THREADS=1` still forces the serial path, which
            // is what the existing A/B sets; any other number sets the depth,
            // and the default is one thread per unit.
            let depth = std::env::var("DS4_V41_MOE_SLAB_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(units.len())
                .clamp(1, units.len().max(1));
            // pread beats faulting cold mmap pages by ~3x at this shape
            // (quantized_experts.rs:990). It DECLINES for a pointer no registered span
            // contains, and the memcpy is then the fallback rather than an error -- so an
            // unarmed run is correct and merely slow, which is why the armed-path counter
            // has to be asserted by anything claiming to have measured the fast path.
            // DS4_V41_SLAB_PREAD=0 forces the memcpy for the A/B.
            let use_pread = std::env::var("DS4_V41_SLAB_PREAD").as_deref() != Ok("0");
            let copy_unit = move |&(src, dst, len): &(usize, usize, usize)| unsafe {
                if use_pread
                    && crate::quantized_experts::pread_span(
                        src as *const u8,
                        dst as *mut u8,
                        len,
                    )
                {
                    return;
                }
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
            };
            if depth <= 1 {
                units.iter().for_each(copy_unit);
            } else {
                let per_thread = units.len().div_ceil(depth);
                std::thread::scope(|sc| {
                    for chunk in units.chunks(per_thread) {
                        sc.spawn(move || chunk.iter().for_each(copy_unit));
                    }
                });
            }
            let slab_bytes = used as u64 * (2 * gate_expert_bytes + down_expert_bytes);
            self.charge_up(slab_bytes);
            self.cost.lock().unwrap().slab_bytes += slab_bytes;
            self.charge_host_site("moe_slab", started.elapsed().as_nanos() as u64);
            (gb, 0u64, ub, 0u64, db, 0u64, n_ids as u32)
        } else {
            let (gb, gi) = wrap(gate, gate_tensor_bytes)?;
            let (ub, ui) = wrap(up, gate_tensor_bytes)?;
            let (db, di) = wrap(down, down_tensor_bytes)?;
            (gb, gi, ub, ui, db, di, n_total_expert)
        };

        let xbuf = match x_dev {
            Some((b, _)) => b.clone(),
            None => self.counted_buffer_with_data(
                x.as_ptr() as *const _,
                (x.len() * 4) as u64,
                shared,
            ),
        };
        if dev_route.is_some() && (slab || cache_slots.is_some()) {
            bail!(
                "routed MoE: device-side route ids need the no-copy arm \
                 (DS4_V41_MOE_SLAB=0 and DS4_V41_EXPERT_CACHE=0)"
            );
        }
        let (wbuf, idbuf) = match dev_route {
            Some((ids, weights)) => (weights.clone(), ids.clone()),
            None => {
                let wbuf = self.counted_buffer_with_data(
                    route_weights.as_ptr() as *const _,
                    (route_weights.len() * 4) as u64,
                    shared,
                );
                let ids_for_kernel: &[i32] = if slab { &slab_ids } else { selected };
                let idbuf = self.counted_buffer_with_data(
                    ids_for_kernel.as_ptr() as *const _,
                    (ids_for_kernel.len() * 4) as u64,
                    shared,
                );
                (wbuf, idbuf)
            }
        };
        // `[token][expert][mid]` for gate/up/mid, `[token][out]` for the
        // projection. The kernels stride all of these by the token axis
        // themselves (`i12`/`token`), so only the ALLOCATION grows here.
        let act_len = used * n_tokens * mid_dim as usize;
        let gout = self.out_buffer((act_len * 4) as u64, shared);
        let uout = self.out_buffer((act_len * 4) as u64, shared);
        let mout = self.out_buffer((act_len * 4) as u64, shared);
        let obuf = self.out_buffer((out_dim as usize * n_tokens * 4) as u64, shared);

        let gate_args = MulMvIdArgs::routed(
            in_dim,
            mid_dim,
            src0_experts,
            gate_row_bytes,
            gate_expert_bytes,
            1,
            used as u32,
            n_tokens as u32,
            ROUTED_NR0,
        );
        let down_args = MulMvIdArgs::routed(
            mid_dim,
            out_dim,
            n_total_expert,
            down_row_bytes,
            down_expert_bytes,
            used as u32,
            used as u32,
            n_tokens as u32,
            ROUTED_NR0,
        );
        let act = MoeSwigluWeightArgs {
            width: mid_dim,
            rows: used as u32,
            gate_row_stride: mid_dim as u64 * 4,
            up_row_stride: mid_dim as u64 * 4,
            mid_row_stride: mid_dim as u64 * 4,
            weight_stride: 4,
            write_clamped: 0,
            clamp_value: clamp,
        };
        let rows_per_group = ROUTED_NR0 as u64 * ROUTED_NSG;
        let gate_groups = (mid_dim as u64 + rows_per_group - 1) / rows_per_group;
        let down_groups = (out_dim as u64 + rows_per_group - 1) / rows_per_group;

        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &pair);
            match pair_src {
                KernelSource::Antirez => {
                    enc.set_bytes(
                        0,
                        std::mem::size_of::<MulMvIdArgs>() as u64,
                        &gate_args as *const MulMvIdArgs as *const _,
                    );
                    enc.set_bytes(
                        1,
                        std::mem::size_of::<MoeSwigluWeightArgs>() as u64,
                        &act as *const MoeSwigluWeightArgs as *const _,
                    );
                    enc.set_buffer(2, Some(&gbuf_w), g_inner);
                    enc.set_buffer(3, Some(&ubuf_w), u_inner);
                    enc.set_buffer(4, Some(&xbuf), 0);
                    enc.set_buffer(5, Some(&gout), 0);
                    enc.set_buffer(6, Some(&uout), 0);
                    enc.set_buffer(7, Some(&mout), 0);
                    enc.set_buffer(8, Some(&idbuf), 0);
                    enc.set_buffer(9, Some(&wbuf), 0);
                    enc.set_threadgroup_memory_length(0, ROUTED_GATE_SMEM);
                }
                // Ours: the same eight buffers shifted to index 0, then the
                // argument struct's fields as fourteen separate `constant`
                // bindings. Only the fields the kernel reads are passed, and
                // they keep his values, so a field that disagrees is a field
                // our kernel does not use.
                KernelSource::Ours => {
                    enc.set_buffer(0, Some(&gbuf_w), g_inner);
                    enc.set_buffer(1, Some(&ubuf_w), u_inner);
                    enc.set_buffer(2, Some(&xbuf), 0);
                    enc.set_buffer(3, Some(&gout), 0);
                    enc.set_buffer(4, Some(&uout), 0);
                    enc.set_buffer(5, Some(&mout), 0);
                    enc.set_buffer(6, Some(&idbuf), 0);
                    enc.set_buffer(7, Some(&wbuf), 0);
                    let u32s: [(u64, u32); 13] = [
                        (8, gate_args.ne00 as u32),
                        (9, gate_args.ne01 as u32),
                        (10, gate_args.ne0 as u32),
                        (11, gate_args.ne1 as u32),
                        (12, gate_args.ne11 as u32),
                        (13, gate_args.nei0 as u32),
                        (14, gate_args.nbi1 as u32),
                        (15, gate_args.nb01 as u32),
                        (16, gate_args.nb02 as u32),
                        (17, gate_args.nb11 as u32),
                        (18, gate_args.nb12 as u32),
                        (19, act.mid_row_stride as u32),
                        (20, act.weight_stride as u32),
                    ];
                    for (i, v) in u32s {
                        enc.set_bytes(i, 4, &v as *const u32 as *const _);
                    }
                    enc.set_bytes(21, 4, &act.clamp_value as *const f32 as *const _);
                    // Ours declares its scratch as `threadgroup` arrays, so the
                    // host allocates none.
                }
            }
            self.counted_dispatch(enc, 
                // `z` spans the (token, slot) product: the kernel splits it as
                // `iid1 = z / nei0` (token), `idx = z % nei0` (slot), and reads
                // that token's id list at `ids + iid1 * nbi1`. At n_tokens = 1
                // this is the `used` it has always been.
                MTLSize::new(gate_groups, 1, (used * n_tokens) as u64),
                MTLSize::new(32, ROUTED_NSG, 1),
            );
            enc.end_encoding();
        }
        {
            let enc = cb.new_compute_command_encoder();
            self.set_pipeline(enc, &sum6);
            match sum6_src {
                KernelSource::Antirez => {
                    enc.set_bytes(
                        0,
                        std::mem::size_of::<MulMvIdArgs>() as u64,
                        &down_args as *const MulMvIdArgs as *const _,
                    );
                    enc.set_buffer(1, Some(&dbuf_w), d_inner);
                    enc.set_buffer(2, Some(&mout), 0);
                    enc.set_buffer(3, Some(&obuf), 0);
                    enc.set_buffer(4, Some(&idbuf), 0);
                    // His buffer 5 is `add_in ? add_in : dst`, self-aliased
                    // when there is no addend; `tp_addend` is 0 so the kernel
                    // ignores it.
                    enc.set_buffer(5, Some(&obuf), 0);
                }
                // Ours has no addend operand at all, and eight scalars rather
                // than the struct. It loops the six slots itself, so it needs
                // no `nei0`.
                KernelSource::Ours => {
                    enc.set_buffer(0, Some(&dbuf_w), d_inner);
                    enc.set_buffer(1, Some(&mout), 0);
                    enc.set_buffer(2, Some(&obuf), 0);
                    enc.set_buffer(3, Some(&idbuf), 0);
                    let u32s: [(u64, u32); 8] = [
                        (4, down_args.ne00 as u32),
                        (5, down_args.ne0 as u32),
                        (6, down_args.nbi1 as u32),
                        (7, down_args.nb01 as u32),
                        (8, down_args.nb02 as u32),
                        (9, down_args.nb11 as u32),
                        (10, down_args.nb12 as u32),
                        (11, down_args.nb1 as u32),
                    ];
                    for (i, v) in u32s {
                        enc.set_bytes(i, 4, &v as *const u32 as *const _);
                    }
                }
            }
            // His Q2_K six-expert sum declares `threadgroup char * shmem` and never
            // touches it, so nothing was ever bound here. His IQ2_XXS one has the
            // SAME signature and DOES use it -- it stages the iq2_xxs grid and sign
            // table there, exactly as his pair kernel does -- so with nothing bound
            // it read an unbacked `svalues` and wrote an all-zero row. Measured on
            // real layer-20 weights, which is the first time that kernel had been
            // reached: the 0731 recipe puts Q2_K in the down projection.
            //
            // Ours needs none of it either way: the emitted arms declare
            // `threadgroup ulong svalues[256]` as a static array, which Metal sizes
            // from the function's own budget rather than from the encoder. So this
            // is bound only for his, where it is the difference between a result
            // and a zero.
            if sum6_src == KernelSource::Antirez {
                enc.set_threadgroup_memory_length(0, ROUTED_GATE_SMEM);
            }
            self.counted_dispatch(enc, 
                // Unlike the pair kernel, the down/sum6 kernel puts the token on
                // `y` (`moe.metal:5917 const uint token = tgpig.y;`) and reads
                // its ids directly as `token_ids[expert_slot]`. So this axis is
                // the token itself, not a (token, slot) product.
                MTLSize::new(down_groups, n_tokens as u64, 1),
                MTLSize::new(32, ROUTED_NSG, 1),
            );
            enc.end_encoding();
        }
        // The after-MoE tail, in this same command buffer. `obuf` is the routed
        // sum the encoder above just wrote, so the add reads it on the device.
        let tail_bufs = match tail {
            None => None,
            Some(t) => {
                if t.n_hc != 4 {
                    bail!("moe tail: only the n_hc == 4 expand kernel is ported, not {}", t.n_hc);
                }
                let hc_values = (t.n_hc * out_dim) as usize;
                if t.after_attn.len() != hc_values {
                    bail!(
                        "moe tail: {} residual floats for {} x {out_dim}",
                        t.after_attn.len(),
                        t.n_hc
                    );
                }
                let mix_hc = 2 * t.n_hc as usize + (t.n_hc * t.n_hc) as usize;
                if t.ffn_split.len() != mix_hc {
                    bail!("moe tail: {} split floats for a {mix_hc}-wide row", t.ffn_split.len());
                }
                let mkf = |v: &[f32]| {
                    self.counted_buffer_with_data(
                        v.as_ptr() as *const _,
                        (v.len() * 4) as u64,
                        shared,
                    )
                };
                // The shared expert, off the same `xbuf` the routed experts
                // read. Its own encoders come first, so the implicit barrier
                // between encoders is what makes its output ready for the add.
                let shbuf = self.encode_shared_expert(
                    cb,
                    &xbuf,
                    x_len,
                    t.shexp.gate,
                    t.shexp.gate_kind,
                    t.shexp.up,
                    t.shexp.up_kind,
                    t.shexp.down,
                    t.shexp.down_kind,
                    out_dim,
                    t.n_ff,
                    t.shexp_clamp,
                )?;
                let rbuf = mkf(t.after_attn);
                let spbuf = mkf(t.ffn_split);
                let blockbuf =
                    self.out_buffer((out_dim as usize * 4) as u64, shared);
                let residbuf = self.out_buffer((hc_values * 4) as u64, shared);
                // routed + shared -> block, round it, then fold it in. The
                // round is in place on `blockbuf`, and each stage opens its own
                // encoder, which is what orders it against the one before.
                self.encode_add2(cb, &obuf, &shbuf, &blockbuf, out_dim)?;
                self.encode_bf16(cb, &blockbuf, out_dim as u64)?;
                // round = TRUE, matching `round_then_expand`. The first version
                // of this passed false and the real-model gate caught it: the
                // argmaxes moved to [201, 15, 201, 134] from [305, 305, 16, 145].
                // No shape or length check could have found it -- the buffers
                // are all the right size and the kernel runs happily either
                // way; only comparing the model's own output does.
                self.encode_hc_expand(
                    cb,
                    &blockbuf,
                    &rbuf,
                    &spbuf,
                    &residbuf,
                    out_dim,
                    t.n_hc,
                    true,
                )?;
                Some((blockbuf, residbuf, hc_values, shbuf))
            }
        };
        Ok(RoutedMoeBuffers {
            gate: gout,
            up: uout,
            mid: mout,
            out: obuf,
            act_len,
            out_dim,
            n_tokens,
            tail: tail_bufs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_routed_moe_core(
        &self,
        cb: &metal::CommandBufferRef,
        quant: MoeExpertQuant,
        gate: ExpertSpan<'_>,
        up: ExpertSpan<'_>,
        down: ExpertSpan<'_>,
        selected: &[i32],
        layer: u32,
        x: &[f32],
        route_weights: &[f32],
        mid_dim: u32,
        out_dim: u32,
        n_total_expert: u32,
        clamp: f32,
        tail: Option<MoeTail<'_>>,
        n_tokens: u32,
        // CRSI round 9 step 2: the router's own device buffers (selected ids,
        // route weights). With these the kernel reads the selection where the
        // router wrote it, so nothing crosses the host between router and MoE.
        // Only the no-copy arm can take them: the slab and the expert cache both
        // need the ids on the host to know what to copy.
        dev_route: Option<(&metal::Buffer, &metal::Buffer)>,
    ) -> Result<RoutedMoeBuffers> {
        self.encode_routed_moe_core_x(cb, quant, gate, up, down, selected, layer, x, route_weights, mid_dim, out_dim, n_total_expert, clamp, tail, n_tokens, dev_route, None)
    }
}

#[cfg(test)]
mod address_keyed_cache_tests {
    use super::*;

    /// An address-keyed cache entry must not survive the mapping it describes.
    ///
    /// Written because the pread span registry had exactly this defect and it shipped: a
    /// second export mmapped addresses the first had freed, every read matched by address
    /// containment, and 129280 of 129280 logits came out non-finite. `widened` is keyed on
    /// `(address, length)` by its own doc comment and was never invalidated, so it is the
    /// same defect in a cache that had not been reached yet.
    #[test]
    fn an_address_keyed_entry_does_not_survive_its_mapping() {
        let mut m: HashMap<(usize, usize), u32> = HashMap::new();
        let base = 0x1000_0000usize;
        let len = 0x1_0000usize;

        // Straddling the new mapping's start, and its end: both belonged to a mapping
        // that must already be gone, because a live one could not overlap.
        m.clear();
        m.insert((base - 16, 64), 1);
        m.insert((base + len - 16, 64), 2);
        assert_eq!(drop_overlapping_keyed(&mut m, base, len, |&(a, l)| (a, l)), 2);
        assert!(m.is_empty());

        // Wholly inside is this mapping's OWN content -- the thing the cache exists for.
        m.clear();
        m.insert((base + 32, 64), 3);
        assert_eq!(drop_overlapping_keyed(&mut m, base, len, |&(a, l)| (a, l)), 0);
        assert_eq!(m.len(), 1);

        // Wholly outside belongs to another live mapping -- a split export's other shard.
        m.clear();
        m.insert((base + len, 64), 4);
        m.insert((base - 64, 64), 5);
        assert_eq!(drop_overlapping_keyed(&mut m, base, len, |&(a, l)| (a, l)), 0);
        assert_eq!(m.len(), 2);

        // An entry that COVERS the whole new mapping is stale too: nothing live could.
        m.clear();
        m.insert((base - 16, len + 32), 6);
        assert_eq!(drop_overlapping_keyed(&mut m, base, len, |&(a, l)| (a, l)), 1);
        assert!(m.is_empty());

        // A zero base or length is "no mapping declared", and must not drop anything --
        // a cache emptied by a degenerate call would look exactly like a cold start.
        m.clear();
        m.insert((base, 64), 7);
        assert_eq!(drop_overlapping_keyed(&mut m, 0, len, |&(a, l)| (a, l)), 0);
        assert_eq!(drop_overlapping_keyed(&mut m, base, 0, |&(a, l)| (a, l)), 0);
        assert_eq!(m.len(), 1);

        // The SAME helper serves `windows`, whose key length is a u64 rather than a
        // usize. That type difference is the whole reason this was nearly missed: the
        // first version of the helper was typed to `widened`'s key alone, so the cache
        // holding device-visible aliases of the mapping could not have used it.
        let mut w: HashMap<(usize, u64), u32> = HashMap::new();
        w.insert((base - 16, 64), 1);
        w.insert((base + 32, 64), 2);
        assert_eq!(
            drop_overlapping_keyed(&mut w, base, len, |&(a, l)| (a, l as usize)),
            1,
            "the straddling window goes, the contained one stays"
        );
        assert_eq!(w.len(), 1);
        assert!(w.contains_key(&(base + 32, 64)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The struct is passed by `setBytes`, so a layout difference is read as
    /// garbage strides rather than reported. 144 bytes is what the C compiler
    /// gives his declaration: 2 i32, 3 u64, 1 f32, 9 i32, 9 u64, with the u64
    /// groups landing on 72 without padding.
    #[test]
    fn the_argument_struct_is_his_size() {
        assert_eq!(std::mem::size_of::<NormArgs>(), 144);
        assert_eq!(std::mem::align_of::<NormArgs>(), 8);
    }

    #[test]
    fn the_dispatch_width_is_his() {
        // The HC residual: 20480 floats, 5120 float4s, so 1024 threads.
        assert_eq!(rms_norm_threads(20480), 1024);
        // Below 32 float4s the width collapses to the row rather than padding.
        assert_eq!(rms_norm_threads(64), 16);
        assert_eq!(rms_norm_threads(128), 32);
        // 4096 floats is 1024 float4s, exactly the cap.
        assert_eq!(rms_norm_threads(4096), 1024);
    }

    #[test]
    fn args_refuse_a_width_the_kernel_cannot_type() {
        assert!(NormArgs::rows(5121, 1, 1e-20).is_err());
        assert!(NormArgs::rows(0, 1, 1e-20).is_err());
        let a = NormArgs::rows(20480, 1, 1e-20).unwrap();
        assert_eq!(a.ne00_t, 5120);
        assert_eq!(a.nb1, 81920);
        assert_eq!(a.nef1, [1, 1, 1]);
    }

    /// Same reason as the norm struct: `setBytes` reports nothing.
    #[test]
    fn the_matvec_struct_is_his_size() {
        assert_eq!(std::mem::size_of::<MatvecArgs>(), 112);
        assert_eq!(std::mem::align_of::<MatvecArgs>(), 8);
    }

    /// The HC mix's shape: 20480 in, 24 out, F16 weight, one token.
    #[test]
    fn the_hc_mix_takes_his_dispatch() {
        let (name, nsg, nr0, smem) = plain_mv_dispatch_f16(20480, 24);
        assert_eq!(name, "kernel_mul_mv_f16_f32_4", "20480 is a multiple of 4");
        assert_eq!(nsg, 8, "(20480 + 127) / 128 is 160, capped at 8");
        assert_eq!(nr0, 2, "the NR0=4 branch needs out_dim 512 or 1024, and this is 24");
        assert_eq!(smem, 256);
        // Below 32 inputs he switches kernel entirely.
        assert_eq!(plain_mv_dispatch_f16(16, 24).0, "kernel_mul_mv_f16_f32_short");
        // A non-multiple of 4 drops the _4 variant.
        assert_eq!(plain_mv_dispatch_f16(130, 24).0, "kernel_mul_mv_f16_f32");
        // The compressor shapes do take NR0=4.
        assert_eq!(plain_mv_dispatch_f16(8192, 512).2, 4);
    }

    #[test]
    fn the_hc_split_struct_is_his_size() {
        // i32, i32, i64, i64, u64, u64, f32: the f32 lands at 40 and the struct
        // pads to 48 for its 8-byte alignment.
        assert_eq!(std::mem::size_of::<HcSplitArgs>(), 48);
        assert_eq!(std::mem::align_of::<HcSplitArgs>(), 8);
    }

    /// Every one of these is read by a kernel that indexes fields past the
    /// ones this host fills, so a struct that is the wrong size does not fail
    /// to compile — it hands the kernel someone else's bytes.
    #[test]
    fn the_moe_argument_structs_are_his_sizes() {
        // 4 i32 + 4 u64 + 4 i32 + 4 u64 + 6 f32, aligned to 8.
        assert_eq!(std::mem::size_of::<UnaryArgs>(), 120);
        // the same twice over with a right-hand side, plus offs and o1[8].
        assert_eq!(std::mem::size_of::<BinArgs>(), 216);
        // i32, i32, 3 u64, i32 (padded), 3 u64, 3 u64.
        assert_eq!(std::mem::size_of::<GetRowsArgs>(), 88);
        assert_eq!(std::mem::size_of::<SumRowsArgs>(), 128);
        // 4 i32 + 4 u64 + 4 i32 + i32 + 2 u32, padded to 8.
        assert_eq!(std::mem::size_of::<ArgsortArgs>(), 80);
        assert_eq!(std::mem::size_of::<GluArgs>(), 64);
        for a in [
            std::mem::align_of::<UnaryArgs>(),
            std::mem::align_of::<BinArgs>(),
            std::mem::align_of::<GetRowsArgs>(),
            std::mem::align_of::<SumRowsArgs>(),
            std::mem::align_of::<ArgsortArgs>(),
            std::mem::align_of::<GluArgs>(),
        ] {
            assert_eq!(a, 8);
        }
    }

    /// The `_4` unary kernels take the QUARTERED width with unquartered
    /// strides. Getting this backwards reads four times the row.
    #[test]
    fn the_unary_args_quarter_only_the_width() {
        let q = UnaryArgs::rows(384, 1, true);
        assert_eq!(q.ne00, 96, "the float4 kernel sees 96 elements");
        assert_eq!(q.nb01, 384 * 4, "the row stride stays in bytes of the whole row");
        let p = UnaryArgs::rows(384, 1, false);
        assert_eq!(p.ne00, 384);
        assert_eq!(p.nb01, 384 * 4);
    }

    /// The router's F32 weight takes `kernel_mul_mv_f32_f32_4` at nsg 8, and
    /// NOT the NR0=4 branch, which only exists on the F16 path.
    #[test]
    fn the_router_matvec_dispatch_is_his() {
        if std::env::var("DS4_METAL_PLAIN_MV_NR0").is_ok() {
            eprintln!("SKIP the_router_matvec_dispatch_is_his: the nr0 override is set.");
            return;
        }
        let (name, nsg, nr0, smem) = plain_mv_dispatch_f32(5120);
        assert_eq!(name, "kernel_mul_mv_f32_f32_4");
        assert_eq!(nsg, 8, "(5120 + 127) / 128 is 41, capped at 8");
        assert_eq!(nr0, 2, "F32 has no out_dim 512/1024 NR0=4 branch");
        assert_eq!(smem, 256);
        let a = MatvecArgs::f32(5120, 384, nr0);
        assert_eq!(a.nb00, 4);
        assert_eq!(a.nb01, 5120 * 4);
        assert_eq!(a.nb02, 5120 * 4 * 384);
    }

    #[test]
    fn matvec_args_carry_the_f16_row_stride() {
        let a = MatvecArgs::f16(20480, 24, 2);
        assert_eq!(a.nb00, 2, "an F16 element");
        assert_eq!(a.nb01, 40960, "20480 halves a row");
        assert_eq!(a.nb02, 40960 * 24);
        assert_eq!(a.ne1, 1);
        assert_eq!(a.nr0, 2);
    }
}

/// How a routed-expert layer is quantised, and which kernels read it.
///
/// V4.1's routed MoE used to be one recipe: IQ2_XXS gate/up, Q2_K down, which
/// is what the 0731 and 1017 Q2-imatrix exports ship and what this bridge had
/// hardcoded in four places -- two kernel names and two block sizes.
///
/// Unsloth's UD-IQ1_S export is **mixed per layer**: IQ1_S gate/up with IQ1_S
/// down in layers 0-19, IQ1_S gate/up with IQ2_XXS down in 20-29 and 35-38, and
/// IQ2_XXS throughout in 30-34 and 39. A model-wide choice cannot express the
/// middle case, so the recipe has to travel with the layer.
///
/// Strides come from the loader's own `block_size`/`type_size` rather than
/// being written here. The numbers this replaced were literal `66` and `84`,
/// and the one time a block size was written down twice in this tree it was
/// wrong in one of the copies (IQ4_NL, 32 against the real 18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeExpertQuant {
    /// `ffn_gate_exps` and `ffn_up_exps`, which the fused pair kernel reads together.
    pub gate_up: GgmlType,
    /// `ffn_down_exps`, which the six-expert sum reads.
    pub down: GgmlType,
}

impl Default for MoeExpertQuant {
    /// The 0731 recipe, so a caller that does not care reads what it always read.
    fn default() -> Self {
        Self { gate_up: GgmlType::IQ2_XXS, down: GgmlType::Q2_K }
    }
}

impl MoeExpertQuant {
    /// Bytes per row of `n` weights, from the loader's block layout.
    pub fn row_bytes(ty: GgmlType, n: u32) -> Result<u64> {
        let bs = ty.block_size() as u64;
        let ts = ty.type_size() as u64;
        if bs == 0 || n as u64 % bs != 0 {
            bail!("a row of {n} weights is not a whole number of {ty:?} blocks of {bs}");
        }
        Ok(n as u64 / bs * ts)
    }

    /// Refuse a name the emitted library does not actually define.
    ///
    /// The two selectors below used to be pure name lookups: they mapped a
    /// `GgmlType` to a symbol and returned `Ok`, whether or not any kernel of
    /// that name existed. The failure then surfaced far away as
    ///
    ///     ds4_kernel_mul_mv_id_iq1_s_pair_swiglu_f32 is not in our emitted
    ///     library: Function '...' does not exist
    ///
    /// raised by `ours_pipeline` at load, after the layer had already been
    /// admitted. IQ1_S was in exactly that state: named since the emitter arm
    /// landed, defined nowhere. Checking here makes the same defect a load-time
    /// error with the offending symbol named, which is what the guard test
    /// `v41_moe_quant_table` asserts and what the bridge's own contract at
    /// `:2160` claims.
    ///
    /// The check is over the concatenated emitted source (`v41.metal` plus the
    /// handwritten `v41_ext.metal`), i.e. exactly what gets compiled, so it
    /// needs no GPU and no model file.
    fn require_defined(name: &str) -> Result<()> {
        let ours = ours_name(name);
        let needle = format!("kernel void {ours}(");
        if !crate::v41_source::v41_emitted_source().contains(&needle) {
            bail!(
                "the emitted library does not define {ours} -- {name} is named but \
                 unimplemented; add the kernel to \
                 benchmarks/ds4_msl/handwritten_v41/v41_ext.metal before admitting the type"
            );
        }
        Ok(())
    }

    /// The fused gate+up kernel for this layer, and its row stride.
    pub fn pair_kernel(&self, in_dim: u32) -> Result<(&'static str, u64)> {
        let name = match self.gate_up {
            GgmlType::IQ1_S => "kernel_mul_mv_id_iq1_s_pair_swiglu_f32",
            GgmlType::IQ1_M => "kernel_mul_mv_id_iq1_m_pair_swiglu_f32",
            GgmlType::IQ2_XS => "kernel_mul_mv_id_iq2_xs_pair_swiglu_f32",
            GgmlType::IQ2_XXS => "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32",
            other => bail!(
                "no fused gate/up kernel for {other:?} experts -- add the emitter arm \
                 before admitting the type, or the model loads and bails mid-decode"
            ),
        };
        Self::require_defined(name)?;
        Ok((name, Self::row_bytes(self.gate_up, in_dim)?))
    }

    /// The six-expert down kernel for this layer, and its row stride.
    pub fn sum6_kernel(&self, mid_dim: u32) -> Result<(&'static str, u64)> {
        let name = match self.down {
            GgmlType::IQ1_S => "kernel_mul_mv_id_iq1_s_sum6_f32",
            GgmlType::IQ1_M => "kernel_mul_mv_id_iq1_m_sum6_f32",
            GgmlType::IQ2_XS => "kernel_mul_mv_id_iq2_xs_sum6_f32",
            GgmlType::IQ2_XXS => "kernel_mul_mv_id_iq2_xxs_sum6_f32",
            GgmlType::Q2_K => "kernel_mul_mv_id_q2_K_sum6_f32",
            other => bail!(
                "no six-expert down kernel for {other:?} -- add the emitter arm before \
                 admitting the type"
            ),
        };
        Self::require_defined(name)?;
        Ok((name, Self::row_bytes(self.down, mid_dim)?))
    }
}

/// One routed-expert tensor: the mapping that holds it, and its offset there.
///
/// `routed_moe_ids` used to take one `model: &[u8]` and three offsets into it,
/// which is fine for a single-file export and wrong for a split one. The reason
/// is not hypothetical: in DeepSeek-V4.1-Flash-1017-UD-IQ1_S, **layer 32's three
/// expert tensors straddle shards 2 and 3** -- 39 of 40 layers keep all three in
/// one shard and that one does not, so no choice of a single mapping can address
/// it. The kernel never needed them together: `wrap` already builds a separate
/// page-aligned no-copy `MTLBuffer` per tensor, and only `model.as_ptr()` and
/// `model.len()` tied them to one slice.
#[derive(Clone, Copy)]
pub struct ExpertSpan<'a> {
    /// The mapping holding this tensor -- one shard of a split export, or the
    /// whole file of a single one.
    pub bytes: &'a [u8],
    /// The tensor's offset within `bytes`.
    pub offset: usize,
}

/// Widen a BF16 weight tensor to F32 bytes.
///
/// BF16 to F32 is exact -- the 16 bits ARE the top half of the f32 -- so this
/// loses nothing and the `matmul_f32` result is the same number a BF16 matvec
/// would produce, assuming it accumulated in f32 as ours do.
fn bf16_bytes_to_f32_bytes(weight: &[u8], in_dim: u32, out_dim: u32) -> Result<Vec<u8>> {
    let n = in_dim as usize * out_dim as usize;
    if weight.len() != n * 2 {
        bail!("bf16 matvec: {} weight bytes for {in_dim}x{out_dim}, want {}", weight.len(), n * 2);
    }
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let bits = u16::from_le_bytes([weight[2 * i], weight[2 * i + 1]]);
        out[4 * i..4 * i + 4].copy_from_slice(&((bits as u32) << 16).to_le_bytes());
    }
    Ok(out)
}


/// The command buffer's NSError as text (domain, code, description), so a failed
/// buffer says WHY it failed -- out of memory, a timeout, a page fault -- rather
/// than only that it did (round 15 saw a bare failure after pinning 66 GiB).
pub(crate) fn cb_error_text(cb: &metal::CommandBufferRef) -> String {
    use metal::foreign_types::ForeignTypeRef;
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
    unsafe {
        let cbp = cb.as_ptr() as *mut Object;
        let err: *mut Object = msg_send![cbp, error];
        if err.is_null() {
            return "no NSError".into();
        }
        let code: isize = msg_send![err, code];
        let desc: *mut Object = msg_send![err, description];
        let s = if desc.is_null() {
            String::new()
        } else {
            let c: *const std::os::raw::c_char = msg_send![desc, UTF8String];
            if c.is_null() { String::new() } else { std::ffi::CStr::from_ptr(c).to_string_lossy().into_owned() }
        };
        format!("code {code}: {s}")
    }
}
