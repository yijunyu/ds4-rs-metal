//! The served Inkling-2 decode graph on Metal.
//!
//! One token at a time, carrying the reference session's state: the per-layer
//! K/V cache, the four pre-convolution histories (K, V, the attention output and
//! the FFN output), the current token's block snapshots, and the absolute
//! position that drives tau and the sliding-window cut. The math is the graph
//! `inkling2_probe --metal-session` verified in round 18 (12/12 positions,
//! relative max 2.467e-6 against `InklingSession::decode`), moved here so the
//! server can drive it: the probe and the server compile the same MSL
//! (`crate::inkling2_msl::MATVEC_MSL`).
//!
//! The expert path reads each routed expert's two tensors per token per layer
//! (3.85 GB/token at zero cache hits, round 9's census). That is the measured
//! cost, not a defect of this module: a layer-resident prefill and a per-layer
//! expert cache are the next round's work.

use anyhow::{anyhow, bail, ensure, Result};
use ds4_engine::gguf::GgmlType;
use metal::{Buffer, CommandQueue, ComputePipelineState, Device};
use std::path::Path;

use crate::inkling2::{InklingModel, InklingShape};
use crate::inkling2_msl::MATVEC_MSL;

struct SessionProj {
    buf: Buffer,
    rows: usize,
    cols: usize,
    bpr: u32,
    q6: bool,
}

struct SessionLayer {
    q: SessionProj,
    k: SessionProj,
    v: SessionProj,
    rel: SessionProj,
    out: SessionProj,
    gate: SessionProj,
    attn_norm: Option<Vec<f32>>,
    q_inp: Option<Vec<f32>>,
    k_inp: Option<Vec<f32>>,
    v_inp: Option<Vec<f32>>,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    rel_bias: Vec<f32>,
    sink: Vec<f32>,
    kconv: Vec<f32>,
    vconv: Vec<f32>,
    kproj: Option<Vec<f32>>,
    vproj: Option<Vec<f32>>,
    attn_post: Vec<f32>,
    attn_query: Vec<f32>,
    ffn_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    bias: Vec<f32>,
    ffn_post: Vec<f32>,
}

struct SessionState {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    k_hist: Vec<Vec<f32>>,
    v_hist: Vec<Vec<f32>>,
    a_hist: Vec<Vec<f32>>,
    f_hist: Vec<Vec<f32>>,
}

struct Pipeline {
    mixw: ComputePipelineState,
    mixa: ComputePipelineState,
    rms: ComputePipelineState,
    q6: ComputePipelineState,
    q8: ComputePipelineState,
    /// Round 46: eight-way row split for the dense projections and f32 taps.
    q6x8: ComputePipelineState,
    q8x8: ComputePipelineState,
    tapx8: ComputePipelineState,
    q4k: ComputePipelineState,
    conv: ComputePipelineState,
    conv_dyn: ComputePipelineState,
    tap: ComputePipelineState,
    clip: ComputePipelineState,
    vnorm: ComputePipelineState,
    sig: ComputePipelineState,
    mv2: ComputePipelineState,
    mv2s: ComputePipelineState,
    mv3: ComputePipelineState,
    mv4: ComputePipelineState,
    situ: ComputePipelineState,
    mv2t: ComputePipelineState,
    mv2st: ComputePipelineState,
    mv3t: ComputePipelineState,
    mv4t: ComputePipelineState,
    /// Round 42: eight-way row split for the decode-only expert matvecs.
    mv2x8: ComputePipelineState,
    mv3x8: ComputePipelineState,
    situ_t: ComputePipelineState,
    attn: ComputePipelineState,
    attn_split: ComputePipelineState,
    attn_merge: ComputePipelineState,
}

/// Bytes of the drawn expert set materialised into anonymous Metal memory and
/// kept for the life of the process. Round 36 put this on the session and it was
/// rebuilt per HTTP request, paying every copy again; the runner outlives
/// requests, so this is the only place `INKLING_EXPERT_PIN_GB` can mean "once".
/// Round 62: a hit has to move its key to the back or the order is FIFO and a
/// working set that does not fit degenerates to cyclic misses.
impl PinTier {
    fn touch(&mut self, key: (usize, usize)) {
        if let Some(i) = self.order.iter().position(|k| *k == key) {
            self.order.remove(i);
            self.order.push_back(key);
        }
    }
}

struct PinTier {
    budget: usize,
    bytes: usize,
    /// Round 58: bytes wired with `mlock`, and the budget for it. The tier is
    /// anonymous memory, so it is exactly the kind macOS compresses and swaps.
    /// Round 55 sampled residency of the *model file* pages before the cache
    /// lookup and reported 15.7%; that number was read as the tier's, and the
    /// tier's own residency was never measured.
    wire_budget: usize,
    wired: usize,
    wire_fails: usize,
    /// (pages sampled, pages resident) of wired and unwired tier entries,
    /// probed at draw time with `mincore`.
    wired_sampled: usize,
    wired_resident: usize,
    loose_sampled: usize,
    loose_resident: usize,
    /// Round 61: the share of `budget` the prefill may fill, so the decode
    /// always has room to admit what it actually draws, and the order in which
    /// entries were admitted, so a decode insert that does not fit can reclaim
    /// a prefill entry instead of falling back to the volume.
    prefill_budget: usize,
    /// The share of `wire_budget` the prefill may `mlock`, proportional to its
    /// share of the total budget, so the decode is never left with unwired
    /// entries on a machine with no free pages.
    prefill_wire_budget: usize,
    prefill_bytes: usize,
    tier_evictions: usize,
    order: std::collections::VecDeque<(usize, usize)>,
    /// Whether each entry is wired, so the draw can be attributed.
    map: std::collections::HashMap<(usize, usize), (Buffer, Buffer, GgmlType, GgmlType, bool)>,
}

/// Round 69: the phases of one decode `feed`, contiguous in program order so
/// their walls cover the token and their nested counter deltas reconcile with
/// the server's decode line.
#[derive(Clone, Copy)]
#[repr(usize)]
enum HostPhase {
    Embed = 0,
    AttnMix,
    AttnNorm,
    AttnProj4,
    AttnKvPrep,
    AttnClip3,
    AttnVnorm,
    AttnTau,
    AttnKvCache,
    AttnSink,
    AttnDecode,
    AttnGate,
    AttnSigmul,
    AttnOut,
    AttnPost,
    Residual,
    FfnMixNorm,
    FfnRouter,
    ExpertPrep,
    ExpertDraw,
    ExpertEncode,
    ExpertSubmit,
    FfnPost,
    Head,
}

const HOST_PHASE_NAMES: [&str; 24] = [
    "embed",
    "attn_mix",
    "attn_norm",
    "attn_proj4",
    "attn_kv_prep",
    "attn_clip3",
    "attn_vnorm",
    "attn_tau",
    "attn_kv_cache",
    "attn_sink",
    "attn_decode",
    "attn_gate",
    "attn_sigmul",
    "attn_out",
    "attn_post",
    "residual",
    "ffn_mix_norm",
    "ffn_router",
    "expert_prep",
    "expert_draw",
    "expert_encode",
    "expert_submit",
    "ffn_post",
    "head",
];

#[derive(Clone, Default)]
struct PhaseStat {
    calls: usize,
    wall_s: f64,
    wait_s: f64,
    act_s: f64,
    read_s: f64,
    wup_s: f64,
}

struct PhaseMark {
    t0: std::time::Instant,
    wait_s: f64,
    act_s: f64,
    read_s: f64,
    wup_s: f64,
}

/// One row of the round-69 host phase table, sorted by its caller.
#[derive(Clone)]
pub struct HostPhaseRow {
    pub name: &'static str,
    pub calls: usize,
    pub wall_s: f64,
    pub wait_s: f64,
    pub act_s: f64,
    pub read_s: f64,
    pub wup_s: f64,
}

impl HostPhaseRow {
    /// Wall left after the nested upload, wait and readback counters.
    pub fn rest_s(&self) -> f64 {
        self.wall_s - self.wait_s - self.act_s - self.read_s - self.wup_s
    }
}

/// Everything a session needs that does not change per token: the model, the
/// device, the compiled kernels, the quantised projections bound once per layer,
/// and the head.
pub struct Inkling2DecodeRunner {
    model: InklingModel,
    device: Device,
    queue: CommandQueue,
    pso: Pipeline,
    g2_buf: Buffer,
    s2_buf: Buffer,
    g3_buf: Buffer,
    g2s_buf: Buffer,
    iq4v_buf: Buffer,
    layers: Vec<SessionLayer>,
    tok_norm: Vec<f32>,
    head_buf: Buffer,
    head_rows: usize,
    head_bpr: u32,
    head_norm: Vec<f32>,
    head_query: Vec<f32>,
    emb_off_per_token: usize,
    emb_bytes_per_token: usize,
    pub vocab_size: usize,
    /// The per-layer sliding-window extent (1,024 on the subject model). The
    /// cache cut uses this, independently of the decode capacity.
    pub window: usize,
    /// Highest position the session can decode. Bounded by the attention
    /// kernel's 2,048-row threadgroup table, not by the model's 32,768-token
    /// context: the frozen protocol needs 1,150 (1,019 content tokens + the
    /// three frame tokens + 128 generated), and every visible row is a row the
    /// kernel holds in its table.
    pub max_pos: usize,
    /// Round 37: the expert pin tier, owned by the runner so it survives the
    /// per-request `DecodeSession` that round 36 mistakenly scoped it to.
    pin: std::cell::RefCell<PinTier>,
    /// Round 60: static weight slices, memoised by (pointer, length) for the
    /// runner's life. Every `densify`/`norm`/`conv`/`clip`/`attn` used to copy
    /// its weights into a fresh Metal buffer on every token; the arguments are
    /// fields of the layer structs, which never move or change, so the copy is
    /// pure repetition. Activations go through `act_buf` and are never cached.
    weight_cache: std::cell::RefCell<std::collections::HashMap<(usize, usize), Buffer>>,
    weight_hits: std::cell::Cell<usize>,
    weight_misses: std::cell::Cell<usize>,
    weight_upload_s: std::cell::Cell<f64>,
    act_upload_s: std::cell::Cell<f64>,
    act_upload_calls: std::cell::Cell<usize>,
    read_s: std::cell::Cell<f64>,
    read_calls: std::cell::Cell<usize>,
    /// Sum of command-buffer waits (seconds) over this runner's life. Each
    /// `run` commits and waits, so this is the synchronisation cost.
    dispatch_s: std::cell::Cell<f64>,
    dispatches: std::cell::Cell<usize>,
    /// GPU dispatches encoded, counted separately from `dispatches` (command
    /// buffers): batching N kernels into one commit leaves this at N while the
    /// commit count falls, so the two together say whether a wall change is
    /// fewer round trips or less work.
    kernels: std::cell::Cell<usize>,
    /// Per-kernel command-buffer waits, keyed by the pipeline's own pointer, so
    /// that the 1,188 single-kernel round trips a token makes can be priced per
    /// call site instead of as one aggregate. OFF unless `INKLING_SITE_STATS=1`:
    /// a map insert is ~50 ns against a 2.85 ms round trip, but round 35's A/B
    /// must run on an unperturbed path.
    site_stats: std::cell::RefCell<std::collections::HashMap<usize, (usize, f64)>>,
    site_stats_on: bool,
    /// Round 69: opt-in per-phase host accounting around `feed`, with nested
    /// deltas of the existing wait/upload/readback counters. OFF by default.
    host_stats_on: bool,
    phase_stats: std::cell::RefCell<Vec<PhaseStat>>,
    /// Round 46: route `project`/`densify` through the eight-way row split.
    /// `INKLING_DENSE_SPLIT=0` keeps round 44's one-thread-per-row path as the
    /// A/B; ON by default because the round's prediction is about the split.
    dense_split: bool,
    /// How many chunks `attn_decode` splits the visible window into.
    /// `INKLING_ATTN_SPLIT`; 1 (the DEFAULT) is round 33's
    /// single-threadgroup-per-head kernel, so the split is opt-in.
    attn_split: usize,
    /// Round 68: command buffers in this path that did NOT reach
    /// `Completed`. Every `wait_until_completed` here ignored the status
    /// through round 67, and `deferred::cb_error_info`'s own comment records
    /// what that costs: an errored command buffer leaves its output buffers
    /// ZERO, and the first consumer that normalises by that zero produces a
    /// non-finite value. Round 67's run 2 faulted with `prefill: non-finite
    /// logits` under a full 80 GB tier and no instrument could say whether a
    /// command buffer had errored, so this counts them and keeps the first.
    cb_faults: std::cell::Cell<usize>,
    cb_first_fault: std::cell::RefCell<Option<String>>,
    /// Round 68: Metal allocations on this path that came back SHORT. A
    /// failed allocation returns nil, objc answers nil with zeros, and the
    /// kernel then reads an unbound slot: the output is zeros, the same
    /// symptom an errored command buffer leaves, and `cb_check` cannot see it
    /// because no command buffer ever errored. One `length()` per allocation
    /// against the bytes it covers.
    alloc_fails: std::cell::Cell<usize>,
    alloc_first: std::cell::RefCell<Option<String>>,
    /// Round 68: command buffers whose status was actually READ. This is the
    /// instrument's positive control: without it, `0 faults` cannot be told
    /// apart from a check that never ran. A round that reports zero faults
    /// over 884 buffers a token must also report 884 status reads a token.
    cb_checked: std::cell::Cell<usize>,
    /// Round 68: route `mix` through the retained two-command-buffer oracle in
    /// PRODUCTION, not just in the selftest (`INKLING_MIX_ORACLE=1`). The
    /// chained form is the one thing that changed between round 65 (three clean
    /// runs) and round 67 (run 2 faulted), so the A/B has to be one env var on
    /// one build, not two builds.
    mix_oracle: bool,
}

/// A fresh decode state: empty caches, position 0.
pub struct Inkling2DecodeSession<'r> {
    runner: &'r Inkling2DecodeRunner,
    states: Vec<SessionState>,
    pos: usize,
    last_logits: Vec<f32>,
    /// Exact expert buffers, keyed by (layer, expert). A hit reuses the same
    /// quantised bytes; a miss builds the buffers as before. This is the
    /// prefill I/O cut: the bytes are content-addressed by the expert itself.
    expert_cache: std::collections::HashMap<(usize, usize), (Buffer, Buffer, GgmlType, GgmlType)>,
    expert_order: std::collections::VecDeque<(usize, usize)>,
    expert_cap: usize,
    expert_hits: usize,
    expert_misses: usize,
    /// Evilitions are the difference between "the cap was too small" and
    /// "the routing does not reuse": a run with zero evictions and a low hit
    /// rate says the draws never recur, whatever the capacity.
    expert_evictions: usize,
    prefill_reads: usize,
    /// Bytes the layer-major prefill bound for the GPU this session (round 43:
    /// the copy arm wrote each drawn slice into anonymous pages - 13,232 slices,
    /// ~139 GB per request - while 69 GB of pinned copies already filled memory).
    prefill_bind_bytes: usize,
    /// Page-cache residency of the selected expert slices, sampled every 8th
    /// draw: (pages sampled, pages resident). With the cache holding copies,
    /// this says how much of the miss traffic was already in the OS cache.
    res_pages_sampled: usize,
    res_pages_resident: usize,
    draws: usize,
    /// When to ask the kernel to start a drawn slice's read (MADV_WILLNEED):
    /// never, on the calling thread (round 29), or - the default - queued to a
    /// prefetch thread, because the call costs ~3.5 ms of issue and round 30
    /// showed that deciding about it on the hot path costs more still.
    /// `INKLING_EXPERT_PREFETCH=0|sync|async`.
    prefetch: PrefetchPolicy,
    /// Diagnostic stopwatch: with no expert selected the layer keeps its dense
    /// graph (attention, router, norms, LM head) and drops every expert slice
    /// read. The token stream is garbage by construction; the step is the
    /// reading. `INKLING_EXPERT_PROBE=dense`.
    probe_dense: bool,
    /// Queue to the prefetch thread; `try_send`, so a full queue drops the
    /// hint and leaves the GPU's own fault path as the fallback.
    prefetch_tx: Option<std::sync::mpsc::SyncSender<(usize, usize)>>,
    /// Slice reads asked for (MADV_WILLNEED issued), so the stats line can say
    /// what the policy actually did.
    advises: usize,
    /// How a drawn slice is bound for the GPU: `copy` materialises it into a
    /// fresh Metal buffer on the host (a memcpy out of the page cache), `nocopy`
    /// wraps the model mmap and lets the GPU's page faults map it. Round 32
    /// showed the wait is flat while misses fall 3.5x; round 33 then showed it
    /// is flat when the bytes are pre-faulted too, so the wait is neither the
    /// bytes NOR the fault service on the bind.
    /// `INKLING_EXPERT_BIND=copy|nocopy`, default `nocopy`.
    bind: BindPolicy,
}


fn f32_buf(device: &Device, v: &[f32]) -> Buffer {
    unsafe {
        device.new_buffer_with_data(
            v.as_ptr() as *const _,
            (v.len() * 4) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }
}

/// What the decode session does about a drawn expert slice's read.
#[derive(Clone, Copy, PartialEq)]
enum PrefetchPolicy {
    Off,
    Sync,
    Async,
}

impl PrefetchPolicy {
    fn from_env() -> Self {
        match std::env::var("INKLING_EXPERT_PREFETCH").ok().as_deref() {
            Some("0") => Self::Off,
            Some("sync") => Self::Sync,
            _ => Self::Async,
        }
    }
}

/// What the decode session does with a drawn slice's bytes at bind time.
#[derive(Clone, Copy, PartialEq)]
enum BindPolicy {
    /// Host memcpy into a fresh buffer: the GPU reads a pre-faulted copy.
    Copy,
    /// Wrap the model's mmap; the GPU faults the pages in as it reads.
    NoCopy,
}

impl BindPolicy {
    fn from_env() -> Self {
        // Round 33 measured the copy arm and it is 2x WORSE: pre-faulting the
        // bytes took the command-buffer wait from 3.83 to 3.13 s per token
        // (-18%) while the host memcpy went from 0.25 to 5.04 s per token
        // (+20x), for a step of 8,170 ms against nocopy's 4,077 ms. The wait is
        // therefore NOT per-page fault service on the bind. `nocopy` is the
        // default again; `INKLING_EXPERT_BIND=copy` restores round 33.
        match std::env::var("INKLING_EXPERT_BIND").ok().as_deref() {
            Some("copy") => Self::Copy,
            _ => Self::NoCopy,
        }
    }
}

/// Bind a drawn expert slice for the GPU under `policy`.
fn bind_slice(device: &Device, ptr: *const u8, len: usize, policy: BindPolicy) -> Buffer {
    match policy {
        BindPolicy::Copy => {
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
            device.new_buffer_with_data(
                bytes.as_ptr() as *const _,
                len as u64,
                metal::MTLResourceOptions::StorageModeShared,
            )
        }
        BindPolicy::NoCopy => unsafe {
            device.new_buffer_with_bytes_no_copy(
                ptr as *const std::ffi::c_void,
                len as u64,
                metal::MTLResourceOptions::StorageModeShared,
                None,
            )
        },
    }
}

/// The most rows one `attn_decode_split` threadgroup may hold, set by that
/// kernel's `threadgroup float w[256]`. The scratch is sized to the chunk
/// rather than to the window so that six threadgroups fit a core's 32 KB; the
/// host must not launch a chunk past it, and falls back to `attn_decode` when
/// `ceil(n_vis / nsplit)` would exceed it.
const ATTN_SPLIT_CHUNK_MAX: usize = 256;

/// (pages probed, pages resident) for a byte range inside the model mmap, by
/// `mincore`-ing `samples` single pages spread over it. Walking the whole range
/// costs 3.9-6.3 ms per 10 MB slice - round 30 paid 74,876 of those per request
/// - so the instrument probes instead of scanning.
fn sampled_resident_pages(ptr: *const u8, len: usize, samples: usize) -> (usize, usize) {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    if page == 0 || len < page || samples == 0 {
        return (0, 0);
    }
    let pages = len / page;
    let n = samples.min(pages);
    let mut resident = 0;
    let mut v = [0u8; 1];
    for i in 0..n {
        let addr = (ptr as usize + (i * pages / n) * page) & !(page - 1);
        let rc = unsafe {
            libc::mincore(
                addr as *mut libc::c_void,
                page,
                v.as_mut_ptr() as *mut libc::c_char,
            )
        };
        if rc == 0 && v[0] & 1 != 0 {
            resident += 1;
        }
    }
    (n, resident)
}

impl Inkling2DecodeRunner {
    pub fn open(path: &Path) -> Result<Self> {
        let model = InklingModel::open(path)?;
        let s: &InklingShape = model.shape();
        let d = s.d_embd as usize;
        let n_layer = s.n_layer as usize;
        let n_head = s.n_head as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let dq = s.d_q() as usize;
        let dkv = s.d_kv() as usize;
        let n_rel = s.d_rel as usize;
        let extent = s.rel_extent as usize;
        let eps = s.rms_eps;
        let kk = s.shortconv_kernel as usize;
        let ne = s.n_expert as usize;
        ensure!(hd == 128, "the decode-attention kernel is written for hd 128, got {hd}");
        ensure!(eps > 0.0, "rms eps");

        let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
        let options = metal::CompileOptions::new();
        let lib = device
            .new_library_with_source(MATVEC_MSL, &options)
            .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
        let pso = |name: &str| -> Result<ComputePipelineState> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| anyhow!("{name} lookup: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("{name} pso: {e}"))
        };
        let pipelines = Pipeline {
            mixw: pso("mix_weights")?,
            mixa: pso("mix_apply")?,
            rms: pso("rms_norm_w_rows")?,
            q6: pso("dense_matvec_q6k")?,
            q8: pso("dense_matvec_q8_0")?,
            q6x8: pso("dense_matvec_q6k_x8")?,
            q8x8: pso("dense_matvec_q8_0_x8")?,
            tapx8: pso("router_matvec_f32_x8")?,
            q4k: pso("dequant_q4k")?,
            conv: pso("conv_taps")?,
            conv_dyn: pso("conv_taps_dynamic")?,
            tap: pso("router_matvec_f32")?,
            clip: pso("scale_clip_rows")?,
            vnorm: pso("vnorm_heads")?,
            sig: pso("sigmoid_mul")?,
            mv2: pso("expert_matvec_iq2xxs")?,
            mv2s: pso("expert_matvec_iq2s")?,
            mv3: pso("expert_matvec_iq3xxs")?,
            mv4: pso("expert_matvec_iq4xs")?,
            situ: pso("situ_pair")?,
            mv2t: pso("expert_matvec_iq2xxs_t")?,
            mv2st: pso("expert_matvec_iq2s_t")?,
            mv3t: pso("expert_matvec_iq3xxs_t")?,
            mv4t: pso("expert_matvec_iq4xs_t")?,
            mv2x8: pso("expert_matvec_iq2xxs_s8")?,
            mv3x8: pso("expert_matvec_iq3xxs_s8")?,
            situ_t: pso("situ_pair_t")?,
            attn: pso("attn_decode")?,
            attn_split: pso("attn_decode_split")?,
            attn_merge: pso("attn_decode_merge")?,
        };
        let shared = metal::MTLResourceOptions::StorageModeShared;
        let queue = device.new_command_queue();
        let f32t = |name: &str| -> Result<Vec<f32>> {
            let (b, t, n) = model.shards().raw_handle(name)?;
            ds4_engine::glm5_stream::dequant_blocks(t, b, n)
        };

        let (g2, s2) = ds4_engine::glm5_stream::iq2xxs_tables();
        let g2_buf = unsafe {
            device.new_buffer_with_data(
                g2.as_ptr() as *const _,
                (g2.len() * std::mem::size_of::<u64>()) as u64,
                shared,
            )
        };
        let s2_buf = unsafe {
            device.new_buffer_with_data(s2.as_ptr() as *const _, s2.len() as u64, shared)
        };
        let g3 = ds4_engine::glm5_stream::iq3xxs_grid();
        let g3_buf = unsafe {
            device.new_buffer_with_data(
                g3.as_ptr() as *const _,
                (g3.len() * std::mem::size_of::<u32>()) as u64,
                shared,
            )
        };
        let g2s = ds4_engine::glm5_stream::iq2s_grid();
        let g2s_buf = unsafe {
            device.new_buffer_with_data(
                g2s.as_ptr() as *const _,
                (g2s.len() * std::mem::size_of::<u64>()) as u64,
                shared,
            )
        };
        let iq4v: Vec<f32> = ds4_engine::glm5_stream::iq4nl_values()
            .iter()
            .map(|&v| v as f32)
            .collect();
        let iq4v_buf = f32_buf(&device, &iq4v);

        // ---- the head, bound once.
        let (ob, ott, on) = model.shards().raw_handle("output.weight")?;
        ensure!(ott == GgmlType::Q6_K, "output.weight is {ott:?}; the head expects Q6_K");
        let head_rows = on / d;
        ensure!(head_rows == s.vocab_size as usize, "output.weight rows");
        let head_bpr = d / 256;
        ensure!(on == head_rows * d && ob.len() == head_rows * head_bpr * 210, "output.weight bytes");
        let head_buf = unsafe {
            device.new_buffer_with_data(ob.as_ptr() as *const _, ob.len() as u64, shared)
        };
        let head_norm = f32t("output_norm.weight")?;
        ensure!(head_norm.len() == d, "output_norm");
        let head_query = f32t("output_res_query.weight")?;

        // ---- per-layer weights, bound once.
        let mut layers: Vec<SessionLayer> = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let global = s.is_global(il);
            let nm = |suffix: &str| format!("blk.{il}.{suffix}");
            let mk = |name: &str, rows: usize, cols: usize| -> Result<SessionProj> {
                let (bytes, tt, n) = model.shards().raw_handle(name)?;
                ensure!(n == rows * cols, "{name}: {n} values != {rows} x {cols}");
                let (blk, vpb, q6) = match tt {
                    GgmlType::Q6_K => (210usize, 256usize, true),
                    GgmlType::Q8_0 => (34usize, 32usize, false),
                    other => bail!("{name} is {other:?}; the session ports Q6_K and Q8_0"),
                };
                ensure!(cols % vpb == 0, "{name}: {cols} columns is not a {vpb}-value block multiple");
                let bpr = cols / vpb;
                ensure!(bytes.len() == rows * bpr * blk, "{name}: {} B is not {rows} x {bpr} x {blk}", bytes.len());
                let buf = unsafe {
                    device.new_buffer_with_data(bytes.as_ptr() as *const _, bytes.len() as u64, shared)
                };
                Ok(SessionProj { buf, rows, cols, bpr: bpr as u32, q6 })
            };
            let attn_query = if il == 0 {
                Vec::new()
            } else {
                let q = f32t(&nm("attn_res_query.weight"))?;
                let nq = if global { 3 } else { 1 };
                ensure!(q.len() == nq * d, "{}: {} != {nq} x {d}", nm("attn_res_query.weight"), q.len());
                q
            };
            let (attn_norm, q_inp, k_inp, v_inp) = if global {
                (
                    None,
                    Some(f32t(&nm("attn_q_inp_norm.weight"))?),
                    Some(f32t(&nm("attn_k_inp_norm.weight"))?),
                    Some(f32t(&nm("attn_v_inp_norm.weight"))?),
                )
            } else {
                (Some(f32t(&nm("attn_norm.weight"))?), None, None, None)
            };
            let (kproj, vproj) = if global {
                let kp = f32t(&nm("attn_k_conv_proj.weight"))?;
                let vp = f32t(&nm("attn_v_conv_proj.weight"))?;
                ensure!(kp.len() == kk * n_kv * d, "attn_k_conv_proj");
                ensure!(vp.len() == kk * n_kv * d, "attn_v_conv_proj");
                (Some(kp), Some(vp))
            } else {
                (None, None)
            };
            let rel_bias = f32t(&nm("attn_rel_bias.weight"))?;
            ensure!(rel_bias.len() == extent * n_rel, "attn_rel_bias");
            let kconv = f32t(&nm("attn_k_conv.weight"))?;
            let vconv = f32t(&nm("attn_v_conv.weight"))?;
            ensure!(kconv.len() == kk * dkv, "attn_k_conv");
            ensure!(vconv.len() == kk * dkv, "attn_v_conv");
            let attn_post = f32t(&nm("attn_post_conv.weight"))?;
            let ffn_post = f32t(&nm("ffn_post_conv.weight"))?;
            ensure!(attn_post.len() == kk * d, "attn_post_conv");
            ensure!(ffn_post.len() == kk * d, "ffn_post_conv");
            let router = f32t(&nm("ffn_gate_inp.weight"))?;
            ensure!(router.len() == ne * d, "ffn_gate_inp");
            let bias = f32t(&nm("exp_probs_b.bias"))?;
            ensure!(bias.len() == ne, "exp_probs_b");
            layers.push(SessionLayer {
                q: mk(&nm("attn_q.weight"), dq, d)?,
                k: mk(&nm("attn_k.weight"), dkv, d)?,
                v: mk(&nm("attn_v.weight"), dkv, d)?,
                rel: mk(&nm("attn_rel.weight"), n_head * n_rel, d)?,
                out: mk(&nm("attn_output.weight"), d, dq)?,
                gate: mk(&nm("attn_gate.weight"), dq, d)?,
                attn_norm,
                q_inp,
                k_inp,
                v_inp,
                q_clip: f32t(&nm("attn_q_clip.weight"))?,
                rel_clip: f32t(&nm("attn_rel_clip.weight"))?,
                rel_bias,
                sink: f32t(&nm("attn_sink_proj.weight"))?,
                kconv,
                vconv,
                kproj,
                vproj,
                attn_post,
                attn_query,
                ffn_query: f32t(&nm("ffn_res_query.weight"))?,
                ffn_norm: f32t(&nm("ffn_norm.weight"))?,
                router,
                bias,
                ffn_post,
            });
        }

        // ---- the embedding row: Q4_K, one row per token.
        let (eb, ett, en) = model.shards().raw_handle("token_embd.weight")?;
        ensure!(ett == GgmlType::Q4_K, "token_embd.weight is {ett:?}; the session starts from Q4_K");
        let ebs = ett.block_size() as usize;
        let ets = ett.type_size() as usize;
        ensure!(ebs == 256 && ets == 144, "Q4_K is {ebs}/{ets}");
        ensure!(d % ebs == 0, "d {d} is not a Q4_K block multiple");
        let ebpr = d / ebs;
        ensure!(en == s.vocab_size as usize * d, "token_embd: {en} elems");
        let tok_norm = f32t("token_embd_norm.weight")?;
        ensure!(tok_norm.len() == d, "token_embd_norm");

        let sess = Self {
            window: s.sliding_window as usize,
            max_pos: (s.context_length as usize).min(2048),
            vocab_size: s.vocab_size as usize,
            model,
            device,
            queue,
            pso: pipelines,
            g2_buf,
            s2_buf,
            g3_buf,
            g2s_buf,
            iq4v_buf,
            layers,
            tok_norm,
            head_buf,
            head_rows,
            head_bpr: head_bpr as u32,
            head_norm,
            head_query,
            emb_off_per_token: ebpr * ets,
            emb_bytes_per_token: ebpr * ets,
            dispatch_s: std::cell::Cell::new(0.0),
            dispatches: std::cell::Cell::new(0),
            kernels: std::cell::Cell::new(0),
            site_stats: std::cell::RefCell::new(std::collections::HashMap::new()),
            weight_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
            weight_hits: std::cell::Cell::new(0),
            weight_misses: std::cell::Cell::new(0),
            weight_upload_s: std::cell::Cell::new(0.0),
            act_upload_s: std::cell::Cell::new(0.0),
            act_upload_calls: std::cell::Cell::new(0),
            read_s: std::cell::Cell::new(0.0),
            read_calls: std::cell::Cell::new(0),
            pin: std::cell::RefCell::new(PinTier {
                budget: std::env::var("INKLING_EXPERT_PIN_GB")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .map(|gb| (gb * 1e9) as usize)
                    .unwrap_or(0),
                bytes: 0,
                wire_budget: std::env::var("INKLING_WIRE_GB")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .map(|gb| (gb * 1e9) as usize)
                    .unwrap_or(0),
                prefill_budget: std::env::var("INKLING_PREFILL_PIN_GB")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .map(|gb| (gb * 1e9) as usize)
                    .unwrap_or(0),
                prefill_wire_budget: {
                    // Round 61: the prefill's proportional share of the wire
                    // budget, so the decode is never left with unwired entries
                    // on a machine with no free pages.
                    let g = |k: &str| {
                        std::env::var(k)
                            .ok()
                            .and_then(|v| v.parse::<f64>().ok())
                            .map(|gb| (gb * 1e9) as usize)
                            .unwrap_or(0)
                    };
                    let (b, pb, w) = (
                        g("INKLING_EXPERT_PIN_GB"),
                        g("INKLING_PREFILL_PIN_GB"),
                        g("INKLING_WIRE_GB"),
                    );
                    if b > 0 && pb > 0 {
                        w * pb / b
                    } else {
                        0
                    }
                },
                prefill_bytes: 0,
                tier_evictions: 0,
                order: std::collections::VecDeque::new(),
                wired: 0,
                wire_fails: 0,
                wired_sampled: 0,
                wired_resident: 0,
                loose_sampled: 0,
                loose_resident: 0,
                map: std::collections::HashMap::new(),
            }),
            // Round 44: `decode` additionally clears the table after prefill (see
            // `reset_sites`), so a request's printed rows cover its decode only.
            site_stats_on: matches!(
                std::env::var("INKLING_SITE_STATS").ok().as_deref(),
                Some("1") | Some("decode")
            ),
            host_stats_on: std::env::var("INKLING_HOST_STATS").ok().as_deref() == Some("1"),
            phase_stats: std::cell::RefCell::new(
                (0..HOST_PHASE_NAMES.len()).map(|_| PhaseStat::default()).collect(),
            ),
            dense_split: std::env::var("INKLING_DENSE_SPLIT").as_deref() != Ok("0"),
            // Default 1 = OFF = `attn_decode`, round 33's measured path. Round
            // 35's prediction named 8 as the default; it is 1 instead because a
            // parallel writer shares this worktree and its rounds launch this
            // same binary, so an ON-by-default kernel would silently change a
            // baseline nobody asked to change. The A/B arms are unaffected:
            // round 35 measures INKLING_ATTN_SPLIT=1 against =8 explicitly.
            attn_split: std::env::var("INKLING_ATTN_SPLIT")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| *v >= 1 && *v <= 64)
                .unwrap_or(1),
            cb_faults: std::cell::Cell::new(0),
            cb_first_fault: std::cell::RefCell::new(None),
            cb_checked: std::cell::Cell::new(0),
            alloc_fails: std::cell::Cell::new(0),
            alloc_first: std::cell::RefCell::new(None),
            mix_oracle: std::env::var("INKLING_MIX_ORACLE").ok().as_deref() == Some("1"),
        };
        if std::env::var("INKLING_BATCH_SELFTEST").ok().as_deref() == Some("1") {
            sess.batch_selftest();
        }
        Ok(sess)
    }

    /// Round 62: three independent kernels share one command encoder. That is
    /// the one thing this round changes about how the GPU is driven, so it is
    /// checked before the prefill rather than after: the same three dispatches,
    /// once as three encoders and once inside one, on fixed data. A wrong
    /// encoder sharing shows up as a relative error near 1, not near 1e-7.
    fn batch_selftest(&self) {
        let d = 256usize;
        let mk = |seed: u64| -> Vec<f32> {
            let mut z = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (0..d)
                .map(|_| {
                    z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((z >> 33) as f32 / (1u32 << 31) as f32) - 0.5
                })
                .collect()
        };
        let (x1, x2, x3) = (mk(1), mk(2), mk(3));
        let (w1, w2, w3) = (mk(4), mk(5), mk(6));
        let serial = [
            self.norm(&w1, &x1),
            self.norm(&w2, &x2),
            self.norm(&w3, &x3),
        ];
        let batched = self.norm3([&w1, &w2, &w3], [&x1, &x2, &x3]);
        let mut worst = 0.0f64;
        for i in 0..3 {
            for k in 0..d {
                let a = serial[i][k];
                let b = batched[i][k];
                let rel = ((a - b).abs() as f64) / (a.abs().max(1e-6) as f64);
                if rel > worst {
                    worst = rel;
                }
            }
        }
        eprintln!(
            "ds4-server: batch selftest - 3 rms norms: one encoder vs three, worst relative {:.3e}",
            worst
        );
        assert!(
            worst < 1e-6,
            "round 62 batch selftest: one encoder does not reproduce three ({worst:.3e})"
        );

        // Round 66: `mix`'s two dependent kernels now share one command buffer
        // and one encoder with an explicit barrier. Check it against the
        // two-command-buffer oracle, which is correct by construction because
        // each buffer completes before the next is committed. `run_chained`'s
        // comment records that two separate ENCODERS diverged on 4 of 10 runs
        // here, so this is the one new thing being asked of the GPU.
        let nq = 1usize;
        let states: Vec<Vec<f32>> = (0..3).map(|i| mk(10 + i)).collect();
        let cur = mk(20);
        let query = mk(21);
        // Round 67: mix_weights reads nq*d floats per query row (qv = query +
        // tgid*d, then c < d), and production checks attn_query is nq*d at
        // weight load. Round 66's selftest sliced this to nq*(states.len()+1)
        // = 4 floats, so both arms read 240 floats past a 16-byte buffer and
        // the falsifier fired on the test's own input, not on the change.
        let query = query[..nq * d].to_vec();
        let chained = self.mix(&states, &cur, &query, nq);
        let oracle = self.mix_two_buffers(&states, &cur, &query, nq);
        assert_eq!(chained.len(), oracle.len());
        let mut mworst = 0.0f64;
        for k in 0..chained.len() {
            let (a, b) = (oracle[k], chained[k]);
            let rel = ((a - b).abs() as f64) / (a.abs().max(1e-6) as f64);
            if rel > mworst {
                mworst = rel;
            }
        }
        eprintln!(
            "ds4-server: batch selftest - mix chained vs two command buffers: worst relative {mworst:.3e}"
        );
        assert!(
            mworst < 1e-6,
            "round 66 batch selftest: one command buffer does not reproduce two ({mworst:.3e})"
        );

        // Round 68: the arm above is nq=1. PRODUCTION calls `mix` with nq=3 on
        // every global layer (`let nq = if global { 3 } else { 1 }`), so the
        // multi-row query - three threadgroups in `mixw`, three rows of `wb`
        // and `ib` under one barrier - has never been compared against the
        // oracle. nq is the one dimension the chained form's dispatch sizing
        // depends on, so it is the arm that can distinguish it.
        let nq3 = 3usize;
        let q3: Vec<f32> = (0..nq3).flat_map(|i| mk(30 + i as u64)).collect();
        let chained3 = self.mix(&states, &cur, &q3, nq3);
        let oracle3 = self.mix_two_buffers(&states, &cur, &q3, nq3);
        assert_eq!(chained3.len(), oracle3.len());
        let mut m3 = 0.0f64;
        for k in 0..chained3.len() {
            let (a, b) = (oracle3[k], chained3[k]);
            let rel = ((a - b).abs() as f64) / (a.abs().max(1e-6) as f64);
            if rel > m3 {
                m3 = rel;
            }
        }
        eprintln!(
            "ds4-server: batch selftest - mix chained vs two command buffers, nq=3: worst relative {m3:.3e}"
        );
        assert!(
            m3 < 1e-6,
            "round 68 batch selftest: the chained form does not reproduce two buffers at nq=3 ({m3:.3e})"
        );
        let (nchk, nf, na, first) = self.cb_fault_stats();
        eprintln!(
            "ds4-server: batch selftest - {nchk} command buffer status reads, {nf} fault(s), \
             {na} refused allocation(s){}",
            first.map(|s| format!(", first {s}")).unwrap_or_default()
        );
    }

    /// (waits, seconds) accumulated over every dispatched command buffer.
    pub fn dispatch_stats(&self) -> (usize, f64) {
        (self.dispatches.get(), self.dispatch_s.get())
    }

    fn phase_begin(&self) -> Option<PhaseMark> {
        if !self.host_stats_on {
            return None;
        }
        Some(PhaseMark {
            t0: std::time::Instant::now(),
            wait_s: self.dispatch_s.get(),
            act_s: self.act_upload_s.get(),
            read_s: self.read_s.get(),
            wup_s: self.weight_upload_s.get(),
        })
    }

    fn phase_end(&self, phase: HostPhase, mark: Option<PhaseMark>) {
        let Some(m) = mark else { return };
        let wall_s = m.t0.elapsed().as_secs_f64();
        let wait_s = self.dispatch_s.get() - m.wait_s;
        let act_s = self.act_upload_s.get() - m.act_s;
        let read_s = self.read_s.get() - m.read_s;
        let wup_s = self.weight_upload_s.get() - m.wup_s;
        let mut table = self.phase_stats.borrow_mut();
        let e = &mut table[phase as usize];
        e.calls += 1;
        e.wall_s += wall_s;
        e.wait_s += wait_s;
        e.act_s += act_s;
        e.read_s += read_s;
        e.wup_s += wup_s;
    }

    pub fn reset_host_phases(&self) {
        if !self.host_stats_on {
            return;
        }
        for e in self.phase_stats.borrow_mut().iter_mut() {
            *e = PhaseStat::default();
        }
    }

    pub fn host_phases_enabled(&self) -> bool {
        self.host_stats_on
    }

    pub fn host_phases(&self) -> Vec<HostPhaseRow> {
        self.phase_stats
            .borrow()
            .iter()
            .enumerate()
            .map(|(i, e)| HostPhaseRow {
                name: HOST_PHASE_NAMES[i],
                calls: e.calls,
                wall_s: e.wall_s,
                wait_s: e.wait_s,
                act_s: e.act_s,
                read_s: e.read_s,
                wup_s: e.wup_s,
            })
            .collect()
    }

    /// GPU dispatches encoded (kernels), independent of how many command
    /// buffers carried them.
    pub fn kernel_count(&self) -> usize {
        self.kernels.get()
    }

    fn record_dispatch(&self, secs: f64) {
        self.dispatch_s.set(self.dispatch_s.get() + secs);
        self.dispatches.set(self.dispatches.get() + 1);
        // The expert half commits its own command buffer per token-layer, so it
        // never passes through `run_groups` and would otherwise be the one
        // bucket missing from the split. Key 0 is a sentinel: no pipeline
        // pointer is null.
        if self.site_stats_on {
            let mut m = self.site_stats.borrow_mut();
            let e = m.entry(0usize).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += secs;
        }
    }

    /// Encode one dispatch into a caller-owned encoder, without committing.
    /// Several of these on one encoder share a single commit+wait.
    fn encode(
        &self,
        pso: &ComputePipelineState,
        setup: &dyn Fn(&metal::ComputeCommandEncoderRef),
        threads: usize,
        enc: &metal::ComputeCommandEncoderRef,
    ) {
        enc.set_compute_pipeline_state(pso);
        setup(enc);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(((threads + 255) / 256) as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        self.kernels.set(self.kernels.get() + 1);
    }

    /// Round 61: take one expert slice pair into the tier, copying it out of
    /// the model file's mapping into anonymous memory and wiring it when the
    /// wire budget allows. `prefill` marks a call made from the layer-major
    /// prefill, which may only fill `prefill_budget` and whose entries the
    /// decode may reclaim. Returns the two buffers when the tier took the pair;
    /// the caller then hands the GPU the copy instead of the mapped slice.
    fn pin_materialise(
        &self,
        key: (usize, usize),
        gb: &[u8],
        db: &[u8],
        gt: GgmlType,
        dt: GgmlType,
        prefill: bool,
    ) -> Option<(Buffer, Buffer)> {
        let need = gb.len() + db.len();
        let mut tier = self.pin.borrow_mut();
        if let Some((pg, pd, _, _, _)) = tier.map.get(&key) {
            // Already admitted (a second prefill over the same fixture): hand
            // back the copy rather than re-binding the mapped slice.
            return Some((pg.clone(), pd.clone()));
        }
        if prefill {
            if tier.prefill_budget == 0 || tier.prefill_bytes + need > tier.prefill_budget {
                return None;
            }
        } else {
            if tier.budget == 0 {
                return None;
            }
            // Round 62: eviction is OFF unless the prefill is asked for. Round
            // 61 turned it on unconditionally and the tier, whose working set
            // fits only because admission refuses, degenerated into a cyclic
            // miss cache: 3,998 -> 15,396 -> 28,894 evictions over three runs.
            //
            // Round 64: and when eviction is off the budget must still REFUSE.
            // Round 62 folded the capacity check into the eviction loop, so
            // with `prefill_budget == 0` the loop never ran and every insert
            // was admitted: round 63's 60 GB budget grew a 74.0 GB tier, 14 GB
            // of it outside mlock, 69% of that swapped out, and the fill run
            // cost 9.3 s a token.
            while tier.bytes + need > tier.budget {
                if tier.prefill_budget == 0 {
                    return None;
                }
                match tier.order.pop_front() {
                    Some(old) => {
                        if let Some((pg, pd, _, _, wired)) = tier.map.remove(&old) {
                            if wired {
                                unsafe {
                                    libc::munlock(pg.contents(), pg.length() as libc::size_t);
                                    libc::munlock(pd.contents(), pd.length() as libc::size_t);
                                }
                            }
                            let freed = pg.length() as usize + pd.length() as usize;
                            tier.bytes -= freed;
                            if wired {
                                tier.wired = tier.wired.saturating_sub(freed);
                            }
                            tier.prefill_bytes = tier.prefill_bytes.saturating_sub(freed);
                            tier.tier_evictions += 1;
                        }
                    }
                    None => return None,
                }
            }
        }
        let pg = self.device.new_buffer_with_data(
            gb.as_ptr() as *const std::ffi::c_void,
            gb.len() as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let pd = self.device.new_buffer_with_data(
            db.as_ptr() as *const std::ffi::c_void,
            db.len() as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let mut is_wired = false;
        let wire_cap = if prefill { tier.prefill_wire_budget } else { tier.wire_budget };
        if wire_cap > 0 && tier.wired + need <= wire_cap {
            let a = unsafe { libc::mlock(pg.contents(), pg.length() as libc::size_t) };
            let b = unsafe { libc::mlock(pd.contents(), pd.length() as libc::size_t) };
            if a == 0 && b == 0 {
                tier.wired += need;
                is_wired = true;
            } else {
                tier.wire_fails += 1;
            }
        }
        tier.map.insert(key, (pg.clone(), pd.clone(), gt, dt, is_wired));
        tier.bytes += need;
        if prefill {
            tier.prefill_bytes += need;
        }
        tier.order.push_back(key);
        Some((pg, pd))
    }

    pub fn shape(&self) -> &InklingShape {
        self.model.shape()
    }

    pub fn n_layer(&self) -> usize {
        self.model.shape().n_layer as usize
    }

    fn run_groups(
        &self,
        pso: &ComputePipelineState,
        setup: &dyn Fn(&metal::ComputeCommandEncoderRef),
        groups: usize,
        tg: usize,
    ) -> f64 {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        setup(enc);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(groups as u64, 1, 1),
            metal::MTLSize::new(tg as u64, 1, 1),
        );
        self.kernels.set(self.kernels.get() + 1);
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.cb_check(cmd, "run_groups");
        let dt = t0.elapsed().as_secs_f64();
        self.dispatch_s.set(self.dispatch_s.get() + dt);
        self.dispatches.set(self.dispatches.get() + 1);
        self.record_site(pso, dt);
        dt
    }

    /// Round 68: the status of a command buffer this path waited on. Call it
    /// after EVERY `wait_until_completed`; it never panics, because a server
    /// request that dies at the first fault cannot say whether the fault is a
    /// one-off or every buffer from that point on. The first fault is kept
    /// with its site and its NSError code, which is what names the cause:
    /// 2 = Timeout, 3 = PageFault, 5 = InnocentVictim (another buffer's reset
    /// discarded this one), 8 = OutOfMemory.
    fn cb_check(&self, cmd: &metal::CommandBufferRef, site: &str) {
        self.cb_checked.set(self.cb_checked.get() + 1);
        let st = cmd.status();
        if st == metal::MTLCommandBufferStatus::Completed {
            return;
        }
        let n = self.cb_faults.get() + 1;
        self.cb_faults.set(n);
        let detail = match crate::deferred::cb_error_info(cmd) {
            Some((code, desc)) => format!("code={code}: {desc}"),
            None => format!("status={st:?}, no NSError"),
        };
        let msg = format!("{site} ({detail})");
        let first = self.cb_first_fault.borrow().is_some();
        if !first {
            eprintln!("ds4-server: inkling2 COMMAND BUFFER FAULT #{n} at {msg}");
            *self.cb_first_fault.borrow_mut() = Some(msg);
        } else if n % 64 == 0 {
            eprintln!("ds4-server: inkling2 command buffer faults now {n}, latest at {msg}");
        }
    }

    /// Round 68: did this allocation come back with the bytes it asked for?
    /// A nil Metal object answers `length` with 0, so a short or zero length
    /// is how a refused allocation shows itself from Rust.
    fn alloc_check(&self, b: &metal::BufferRef, want: usize, what: &str) {
        if b.length() as usize >= want && !b.contents().is_null() {
            return;
        }
        let n = self.alloc_fails.get() + 1;
        self.alloc_fails.set(n);
        let msg = format!(
            "{what}: asked {want} B, got {} B{}",
            b.length(),
            if b.contents().is_null() { ", contents null" } else { "" }
        );
        if self.alloc_first.borrow().is_none() {
            eprintln!("ds4-server: inkling2 ALLOCATION REFUSED #{n} {msg}");
            *self.alloc_first.borrow_mut() = Some(msg);
        } else if n % 64 == 0 {
            eprintln!("ds4-server: inkling2 allocations refused now {n}, latest {msg}");
        }
    }

    /// Round 68: (status reads, command-buffer faults, refused allocations,
    /// the first failure of either kind). The first number is the control: it
    /// must track the command-buffer count, or a zero fault count means only
    /// that nothing was checked.
    pub fn cb_fault_stats(&self) -> (usize, usize, usize, Option<String>) {
        let first = match (
            self.cb_first_fault.borrow().clone(),
            self.alloc_first.borrow().clone(),
        ) {
            (Some(c), _) => Some(format!("cb {c}")),
            (None, Some(a)) => Some(format!("alloc {a}")),
            (None, None) => None,
        };
        (
            self.cb_checked.get(),
            self.cb_faults.get(),
            self.alloc_fails.get(),
            first,
        )
    }

    /// Attribute one command buffer's wait to the pipeline that was dispatched.
    fn record_site(&self, pso: &ComputePipelineState, dt: f64) {
        if !self.site_stats_on {
            return;
        }
        use metal::foreign_types::ForeignType;
        let key = pso.as_ptr() as usize;
        let mut m = self.site_stats.borrow_mut();
        let e = m.entry(key).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += dt;
    }

    /// Round 62: encode one dispatch into an encoder the caller owns, without
    /// committing it, so several independent kernels can share one command
    /// buffer and the host pays one commit-to-wait latency instead of one each.
    fn encode_into(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        setup: &dyn Fn(&metal::ComputeCommandEncoderRef),
        groups: usize,
        tg: usize,
    ) {
        enc.set_compute_pipeline_state(pso);
        setup(enc);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(groups as u64, 1, 1),
            metal::MTLSize::new(tg as u64, 1, 1),
        );
        self.kernels.set(self.kernels.get() + 1);
    }

    /// Round 62: one command buffer, one commit, one wait, whatever `f`
    /// encodes. The wait is charged to `label_pso` in the site table, so a
    /// batched row reads as 1/N the buffers carrying N dispatches each.
    fn run_batch(
        &self,
        label_pso: &ComputePipelineState,
        f: impl FnOnce(&metal::ComputeCommandEncoderRef),
    ) -> f64 {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        f(enc);
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.cb_check(cmd, "run_batch");
        let dt = t0.elapsed().as_secs_f64();
        self.dispatch_s.set(self.dispatch_s.get() + dt);
        self.dispatches.set(self.dispatches.get() + 1);
        self.record_site(label_pso, dt);
        dt
    }

    /// Three independent row norms in one command buffer. They are the same
    /// kernel on three slices of one activation, so nothing orders them.
    fn norm3(&self, w: [&[f32]; 3], x: [&[f32]; 3]) -> [Vec<f32>; 3] {
        let d = x[0].len();
        let xb: Vec<Buffer> = x.iter().map(|v| self.act_buf(v)).collect();
        let wb: Vec<Buffer> = w.iter().map(|v| self.wbuf(v)).collect();
        let ob: Vec<Buffer> = (0..3).map(|_| self.new_f32(d)).collect();
        let eps = self.model.shape().rms_eps;
        self.run_batch(&self.pso.rms, |enc| {
            for i in 0..3 {
                self.encode_into(
                    enc,
                    &self.pso.rms,
                    &|e| {
                        e.set_buffer(0, Some(&xb[i]), 0);
                        e.set_buffer(1, Some(&wb[i]), 0);
                        e.set_buffer(2, Some(&ob[i]), 0);
                        e.set_bytes(3, 4, &(d as u32) as *const u32 as *const _);
                        e.set_bytes(4, 4, &eps as *const f32 as *const _);
                    },
                    1,
                    256,
                );
            }
        });
        [
            self.read(&ob[0], d),
            self.read(&ob[1], d),
            self.read(&ob[2], d),
        ]
    }

    /// The attention block's four projections - q, k, v and the relative
    /// position projection - in one command buffer. Each is one dispatch on a
    /// distinct weight and output, so nothing orders them.
    fn project4(&self, w: [&SessionProj; 4], xs: [&[f32]; 4]) -> [Vec<f32>; 4] {
        let xb: Vec<Buffer> = xs.iter().map(|x| self.act_buf(x)).collect();
        let ob: Vec<Buffer> = w.iter().map(|p| self.new_f32(p.rows)).collect();
        let lp = if self.dense_split {
            if w[0].q6 {
                &self.pso.q6x8
            } else {
                &self.pso.q8x8
            }
        } else if w[0].q6 {
            &self.pso.q6
        } else {
            &self.pso.q8
        };
        self.run_batch(lp, |enc| {
            for i in 0..4 {
                let p = w[i];
                let pso = if self.dense_split {
                    if p.q6 {
                        &self.pso.q6x8
                    } else {
                        &self.pso.q8x8
                    }
                } else if p.q6 {
                    &self.pso.q6
                } else {
                    &self.pso.q8
                };
                let threads = if self.dense_split { p.rows * 8 } else { p.rows };
                self.encode_into(
                    enc,
                    pso,
                    &|e| {
                        e.set_buffer(0, Some(&p.buf), 0);
                        e.set_buffer(1, Some(&xb[i]), 0);
                        e.set_buffer(2, Some(&ob[i]), 0);
                        e.set_bytes(3, 4, &(p.rows as u32) as *const u32 as *const _);
                        e.set_bytes(4, 4, &p.bpr as *const u32 as *const _);
                    },
                    (threads + 255) / 256,
                    256,
                );
            }
        });
        [
            self.read(&ob[0], w[0].rows),
            self.read(&ob[1], w[1].rows),
            self.read(&ob[2], w[2].rows),
            self.read(&ob[3], w[3].rows),
        ]
    }

    /// The three attention clips - q, k and the relative bias - in one command
    /// buffer. `cached` selects the memoised upload for a layer weight and a
    /// fresh one for a per-token vector, because the cache is keyed by the
    /// slice's address.
    fn clip3(
        &self,
        x: [&[f32]; 3],
        sw: [&[f32]; 3],
        cached: [bool; 3],
        rows: [usize; 3],
        rowlen: [usize; 3],
        thr: [f32; 3],
    ) -> [Vec<f32>; 3] {
        let xb: Vec<Buffer> = x.iter().map(|v| self.act_buf(v)).collect();
        let sb: Vec<Buffer> = (0..3)
            .map(|i| {
                if cached[i] {
                    self.wbuf(sw[i])
                } else {
                    self.act_buf(sw[i])
                }
            })
            .collect();
        let ob: Vec<Buffer> = (0..3).map(|i| self.new_f32(rows[i] * rowlen[i])).collect();
        self.run_batch(&self.pso.clip, |enc| {
            for i in 0..3 {
                let (r, rl) = (rows[i], rowlen[i]);
                let t = thr[i];
                self.encode_into(
                    enc,
                    &self.pso.clip,
                    &|e| {
                        e.set_buffer(0, Some(&xb[i]), 0);
                        e.set_buffer(1, Some(&sb[i]), 0);
                        e.set_buffer(2, Some(&ob[i]), 0);
                        e.set_bytes(3, 4, &1u32 as *const u32 as *const _);
                        e.set_bytes(4, 4, &(r as u32) as *const u32 as *const _);
                        e.set_bytes(5, 4, &(rl as u32) as *const u32 as *const _);
                        e.set_bytes(6, 4, &t as *const f32 as *const _);
                    },
                    r,
                    256,
                );
            }
        });
        [
            self.read(&ob[0], rows[0] * rowlen[0]),
            self.read(&ob[1], rows[1] * rowlen[1]),
            self.read(&ob[2], rows[2] * rowlen[2]),
        ]
    }

    /// Round 44: clear every per-kernel row. A prefill is 1,343,892 dispatches
    /// against a decode's 299,520, so a decode-scoped table must start empty.
    pub fn reset_sites(&self) {
        self.site_stats.borrow_mut().clear();
    }

    /// (kernel name, command buffers, seconds waited), heaviest first. Empty
    /// unless `INKLING_SITE_STATS=1` was set for this process.
    pub fn dispatch_by_kernel(&self) -> Vec<(&'static str, usize, f64)> {
        use metal::foreign_types::ForeignType;
        let named: [(&'static str, &ComputePipelineState); 26] = [
            ("mix_weights", &self.pso.mixw),
            ("mix_apply", &self.pso.mixa),
            ("conv_taps", &self.pso.conv),
            ("conv_taps_dynamic", &self.pso.conv_dyn),
            ("router_matvec_f32", &self.pso.tap),
            ("scale_clip_rows", &self.pso.clip),
            ("vnorm_heads", &self.pso.vnorm),
            ("sigmoid_mul", &self.pso.sig),
            ("rms", &self.pso.rms),
            ("q8_matvec", &self.pso.q8),
            ("q6_matvec", &self.pso.q6),
            ("q8_matvec_x8", &self.pso.q8x8),
            ("q6_matvec_x8", &self.pso.q6x8),
            ("router_matvec_f32_x8", &self.pso.tapx8),
            ("attn_decode", &self.pso.attn),
            ("attn_decode_split(+merge)", &self.pso.attn_split),
            ("attn_decode_merge", &self.pso.attn_merge),
            ("expert_matvec_iq2xxs", &self.pso.mv2),
            ("expert_matvec_iq2s", &self.pso.mv2s),
            ("expert_matvec_iq3xxs", &self.pso.mv3),
            ("expert_matvec_iq4xs", &self.pso.mv4),
            ("situ_pair", &self.pso.situ),
            ("expert_matvec_iq2xxs_s8", &self.pso.mv2x8),
            ("expert_matvec_iq3xxs_s8", &self.pso.mv3x8),
            ("expert_matvec_iq2xxs_t", &self.pso.mv2t),
            ("situ_pair_t", &self.pso.situ_t),
        ];
        let m = self.site_stats.borrow();
        let mut out: Vec<(&'static str, usize, f64)> = Vec::new();
        if let Some((n, secs)) = m.get(&0usize) {
            out.push(("expert encoder (per token-layer)", *n, *secs));
        }
        out.extend(named
            .iter()
            .filter_map(|(name, pso)| {
                m.get(&(pso.as_ptr() as usize)).map(|(n, s)| (*name, *n, *s))
            }));
        // Anything dispatched but not in the table above, so a kernel added
        // later cannot vanish from the accounting without saying so.
        let listed: f64 = out.iter().map(|(_, _, s)| *s).sum();
        let total: f64 = m.values().map(|(_, s)| *s).sum();
        let unlisted = total - listed;
        if unlisted > 1e-9 {
            out.push(("(unnamed pipelines)", 0, unlisted));
        }
        out.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    fn run(&self, pso: &ComputePipelineState, setup: &dyn Fn(&metal::ComputeCommandEncoderRef), threads: usize) -> f64 {
        self.run_groups(pso, setup, (threads + 255) / 256, 256)
    }

    /// Two dependent dispatches in ONE command buffer and ONE encoder, with an
    /// explicit `memoryBarrierWithResources` on the buffers the second reads
    /// from the first. Two separate ENCODERS were tried first and are wrong:
    /// over ten runs of the same fixed inputs, the split/merge pair agreed with
    /// the single-kernel reference six times and diverged on four
    /// (relative max 1.0063, 0.5037, 0.0070), so the second encoder was reading
    /// partials the first had not finished writing. One command buffer keeps
    /// the per-token round-trip count fixed, which is what round 35's P4 holds;
    /// counts as one dispatch and two kernels, as the expert encoder already
    /// does for its 24.
    #[allow(clippy::too_many_arguments)]
    fn run_chained(
        &self,
        pso_a: &ComputePipelineState,
        setup_a: &dyn Fn(&metal::ComputeCommandEncoderRef),
        groups_a: usize,
        tg_a: usize,
        barrier: &[&metal::ResourceRef],
        pso_b: &ComputePipelineState,
        setup_b: &dyn Fn(&metal::ComputeCommandEncoderRef),
        groups_b: usize,
        tg_b: usize,
    ) -> f64 {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso_a);
        setup_a(enc);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(groups_a as u64, 1, 1),
            metal::MTLSize::new(tg_a as u64, 1, 1),
        );
        enc.memory_barrier_with_resources(barrier);
        enc.set_compute_pipeline_state(pso_b);
        setup_b(enc);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(groups_b as u64, 1, 1),
            metal::MTLSize::new(tg_b as u64, 1, 1),
        );
        self.kernels.set(self.kernels.get() + 2);
        enc.end_encoding();
        let t0 = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        self.cb_check(cmd, "run_chained");
        let dt = t0.elapsed().as_secs_f64();
        self.dispatch_s.set(self.dispatch_s.get() + dt);
        self.dispatches.set(self.dispatches.get() + 1);
        // One command buffer carries both kernels, so the wait is attributed to
        // the first; `attn_decode_merge` never appears with a count of its own.
        self.record_site(pso_a, dt);
        dt
    }

    fn read(&self, buf: &metal::BufferRef, n: usize) -> Vec<f32> {
        let t = std::time::Instant::now();
        let v = unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, n) }.to_vec();
        self.read_s.set(self.read_s.get() + t.elapsed().as_secs_f64());
        self.read_calls.set(self.read_calls.get() + 1);
        v
    }

    /// Round 60: a weight slice, uploaded once. Only call this with a slice that
    /// outlives the runner - a layer field or a norm vector - because the key is
    /// the pointer and a freed allocation's address can be handed to a different
    /// vector of the same length.
    fn wbuf(&self, w: &[f32]) -> Buffer {
        let key = (w.as_ptr() as usize, w.len());
        if let Some(b) = self.weight_cache.borrow().get(&key) {
            self.weight_hits.set(self.weight_hits.get() + 1);
            return b.clone();
        }
        let t = std::time::Instant::now();
        let b = f32_buf(&self.device, w);
        self.alloc_check(&b, w.len() * 4, "wbuf");
        self.weight_upload_s
            .set(self.weight_upload_s.get() + t.elapsed().as_secs_f64());
        self.weight_misses.set(self.weight_misses.get() + 1);
        self.weight_cache.borrow_mut().insert(key, b.clone());
        b
    }

    /// An activation: uploaded every time, and timed, so the host side of a token
    /// can be attributed instead of inferred.
    fn act_buf(&self, v: &[f32]) -> Buffer {
        let t = std::time::Instant::now();
        let b = f32_buf(&self.device, v);
        self.alloc_check(&b, v.len() * 4, "act_buf");
        self.act_upload_s
            .set(self.act_upload_s.get() + t.elapsed().as_secs_f64());
        self.act_upload_calls.set(self.act_upload_calls.get() + 1);
        b
    }

    fn new_f32(&self, n: usize) -> Buffer {
        let b = self
            .device
            .new_buffer((n * 4) as u64, metal::MTLResourceOptions::StorageModeShared);
        self.alloc_check(&b, n * 4, "new_f32");
        b
    }

    fn project(&self, w: &SessionProj, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), w.cols);
        let xb = self.act_buf(x);
        let ob = self.new_f32(w.rows);
        let p = if self.dense_split {
            if w.q6 { &self.pso.q6x8 } else { &self.pso.q8x8 }
        } else if w.q6 {
            &self.pso.q6
        } else {
            &self.pso.q8
        };
        self.run(
            p,
            &|enc| {
                enc.set_buffer(0, Some(&w.buf), 0);
                enc.set_buffer(1, Some(&xb), 0);
                enc.set_buffer(2, Some(&ob), 0);
                enc.set_bytes(3, 4, &(w.rows as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &w.bpr as *const u32 as *const _);
            },
            if self.dense_split { w.rows * 8 } else { w.rows },
        );
        self.read(&ob, w.rows)
    }

    fn densify(&self, w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        assert_eq!(w.len(), rows * cols);
        assert_eq!(x.len(), cols);
        let wb = self.wbuf(w);
        let xb = self.act_buf(x);
        let ob = self.new_f32(rows);
        self.run(
            if self.dense_split { &self.pso.tapx8 } else { &self.pso.tap },
            &|enc| {
                enc.set_buffer(0, Some(&wb), 0);
                enc.set_buffer(1, Some(&xb), 0);
                enc.set_buffer(2, Some(&ob), 0);
                enc.set_bytes(3, 4, &(rows as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &(cols as u32) as *const u32 as *const _);
            },
            if self.dense_split { rows * 8 } else { rows },
        );
        self.read(&ob, rows)
    }

    fn norm(&self, w: &[f32], x: &[f32]) -> Vec<f32> {
        let d = x.len();
        assert_eq!(w.len(), d);
        let wb = self.wbuf(w);
        let xb = self.act_buf(x);
        let ob = self.new_f32(d);
        self.run_groups(
            &self.pso.rms,
            &|enc| {
                enc.set_buffer(0, Some(&xb), 0);
                enc.set_buffer(1, Some(&wb), 0);
                enc.set_buffer(2, Some(&ob), 0);
                enc.set_bytes(3, 4, &(d as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &self.model.shape().rms_eps as *const f32 as *const _);
            },
            1,
            256,
        );
        self.read(&ob, d)
    }

    /// Round 66: `mixw` and `mixa` in ONE command buffer and ONE encoder, with
    /// an explicit barrier on the two buffers `mixa` reads from `mixw`. They are
    /// dependent, which is precisely what `run_chained` is for; two separate
    /// ENCODERS are wrong here for the reason its comment records. This removes
    /// one command buffer per call - 2 calls a layer x 48 layers = 96 a token -
    /// and changes nothing about the arithmetic, which `batch_selftest` checks
    /// against `mix_two_buffers` at 1e-6.
    fn mix(&self, states: &[Vec<f32>], cur: &[f32], query: &[f32], nq: usize) -> Vec<f32> {
        // Round 68: `INKLING_MIX_ORACLE=1` serves with the two-command-buffer
        // form, so round 67's fault can be A/B'd against the chained form on
        // ONE build. Off by default: the chained form is what round 67
        // measured and what this round is asking about.
        if self.mix_oracle {
            return self.mix_two_buffers(states, cur, query, nq);
        }
        let d = cur.len();
        // Round 67: the kernel reads nq*d query floats and d floats per state;
        // assert it here so a malformed selftest or call site cannot reach the
        // GPU as out-of-bounds reads again.
        assert_eq!(
            query.len(), nq * d,
            "mix: query is {} floats, expected nq*d = {}", query.len(), nq * d
        );
        for st in states {
            assert_eq!(st.len(), d, "mix: state is {} floats, expected d = {}", st.len(), d);
        }
        let ns = states.len() + 1;
        let mut sf: Vec<f32> = Vec::with_capacity(ns * d);
        for st in states {
            sf.extend_from_slice(st);
        }
        sf.extend_from_slice(cur);
        let sb = self.act_buf(&sf);
        let qb = self.act_buf(query);
        let wb = self.new_f32(nq * ns);
        let ib = self.new_f32(nq);
        let ob = self.new_f32(nq * d);
        let mix_scale = 1.0f32 / (d as f32).sqrt();
        self.run_chained(
            &self.pso.mixw,
            &|enc| {
                enc.set_buffer(0, Some(&sb), 0);
                enc.set_buffer(1, Some(&qb), 0);
                enc.set_buffer(2, Some(&wb), 0);
                enc.set_buffer(3, Some(&ib), 0);
                enc.set_bytes(4, 4, &(ns as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &(nq as u32) as *const u32 as *const _);
                enc.set_bytes(6, 4, &(d as u32) as *const u32 as *const _);
                enc.set_bytes(7, 4, &1e-6f32 as *const f32 as *const _);
                enc.set_bytes(8, 4, &mix_scale as *const f32 as *const _);
            },
            nq,
            256,
            &[&wb, &ib],
            &self.pso.mixa,
            &|enc| {
                enc.set_buffer(0, Some(&sb), 0);
                enc.set_buffer(1, Some(&wb), 0);
                enc.set_buffer(2, Some(&ib), 0);
                enc.set_buffer(3, Some(&ob), 0);
                enc.set_bytes(4, 4, &(ns as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &(nq as u32) as *const u32 as *const _);
                enc.set_bytes(6, 4, &(d as u32) as *const u32 as *const _);
            },
            (nq * d + 255) / 256,
            256,
        );
        self.read(&ob, nq * d)
    }

    /// Round 66's ORACLE, retained on purpose: the two-command-buffer form
    /// `mix` used through round 65. Each buffer completes before the next is
    /// committed, so this is correct by construction and is what
    /// `batch_selftest` measures the chained form against. Not dead code - a
    /// reference path with no oracle is how round 44's dead experts went
    /// unnoticed.
    fn mix_two_buffers(&self, states: &[Vec<f32>], cur: &[f32], query: &[f32], nq: usize) -> Vec<f32> {
        let d = cur.len();
        let ns = states.len() + 1;
        let mut sf: Vec<f32> = Vec::with_capacity(ns * d);
        for st in states {
            sf.extend_from_slice(st);
        }
        sf.extend_from_slice(cur);
        let sb = self.act_buf(&sf);
        let qb = self.act_buf(query);
        let wb = self.new_f32(nq * ns);
        let ib = self.new_f32(nq);
        let ob = self.new_f32(nq * d);
        let mix_scale = 1.0f32 / (d as f32).sqrt();
        self.run_groups(
            &self.pso.mixw,
            &|enc| {
                enc.set_buffer(0, Some(&sb), 0);
                enc.set_buffer(1, Some(&qb), 0);
                enc.set_buffer(2, Some(&wb), 0);
                enc.set_buffer(3, Some(&ib), 0);
                enc.set_bytes(4, 4, &(ns as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &(nq as u32) as *const u32 as *const _);
                enc.set_bytes(6, 4, &(d as u32) as *const u32 as *const _);
                enc.set_bytes(7, 4, &1e-6f32 as *const f32 as *const _);
                enc.set_bytes(8, 4, &mix_scale as *const f32 as *const _);
            },
            nq,
            256,
        );
        self.run(
            &self.pso.mixa,
            &|enc| {
                enc.set_buffer(0, Some(&sb), 0);
                enc.set_buffer(1, Some(&wb), 0);
                enc.set_buffer(2, Some(&ib), 0);
                enc.set_buffer(3, Some(&ob), 0);
                enc.set_bytes(4, 4, &(ns as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &(nq as u32) as *const u32 as *const _);
                enc.set_bytes(6, 4, &(d as u32) as *const u32 as *const _);
            },
            nq * d,
        );
        self.read(&ob, nq * d)
    }

    fn conv_step(
        &self,
        x: &[f32],
        w: &[f32],
        channels: usize,
        dynv: Option<&[f32]>,
        hist: &[Vec<f32>],
    ) -> Vec<f32> {
        let s = self.model.shape();
        let kk = s.shortconv_kernel as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        assert_eq!(x.len(), channels);
        assert_eq!(w.len(), kk * channels);
        let conv_static = 1.0f32 / ((kk as f32) + 1.0).sqrt();
        let conv_dynamic = 1.0f32 / ((2 * kk) as f32 + 1.0).sqrt();
        let mut all: Vec<f32> = Vec::new();
        let pad = (kk - 1).saturating_sub(hist.len());
        all.resize(pad * channels, 0.0);
        for h in hist {
            assert_eq!(h.len(), channels);
            all.extend_from_slice(h);
        }
        all.extend_from_slice(x);
        assert_eq!(all.len(), kk * channels);
        let xb = self.act_buf(&all);
        let wb = self.wbuf(w);
        let ob = self.new_f32(kk * channels);
        if let Some(dt) = dynv {
            assert_eq!(dt.len(), kk * n_kv);
            let mut db = vec![0.0f32; kk * kk * n_kv];
            db[(kk - 1) * kk * n_kv..].copy_from_slice(dt);
            let dbb = self.act_buf(&db);
            self.run(
                &self.pso.conv_dyn,
                &|enc| {
                    enc.set_buffer(0, Some(&xb), 0);
                    enc.set_buffer(1, Some(&wb), 0);
                    enc.set_buffer(2, Some(&dbb), 0);
                    enc.set_buffer(3, Some(&ob), 0);
                    enc.set_bytes(4, 4, &(kk as u32) as *const u32 as *const _);
                    enc.set_bytes(5, 4, &(channels as u32) as *const u32 as *const _);
                    enc.set_bytes(6, 4, &(kk as u32) as *const u32 as *const _);
                    enc.set_bytes(7, 4, &(n_kv as u32) as *const u32 as *const _);
                    enc.set_bytes(8, 4, &(hd as u32) as *const u32 as *const _);
                    enc.set_bytes(9, 4, &conv_dynamic as *const f32 as *const _);
                },
                kk * channels,
            );
        } else {
            self.run(
                &self.pso.conv,
                &|enc| {
                    enc.set_buffer(0, Some(&xb), 0);
                    enc.set_buffer(1, Some(&wb), 0);
                    enc.set_buffer(2, Some(&ob), 0);
                    enc.set_bytes(3, 4, &(kk as u32) as *const u32 as *const _);
                    enc.set_bytes(4, 4, &(channels as u32) as *const u32 as *const _);
                    enc.set_bytes(5, 4, &(kk as u32) as *const u32 as *const _);
                    enc.set_bytes(6, 4, &conv_static as *const f32 as *const _);
                },
                kk * channels,
            );
        }
        let out = self.read(&ob, kk * channels);
        out[(kk - 1) * channels..].to_vec()
    }

    fn clip(&self, x: &[f32], sw: &[f32], rows: usize, rowlen: usize, thr: f32) -> Vec<f32> {
        assert_eq!(x.len(), rows * rowlen);
        assert_eq!(sw.len(), rows * rowlen);
        let xb = self.act_buf(x);
        let sb = self.wbuf(sw);
        let ob = self.new_f32(rows * rowlen);
        self.run(
            &self.pso.clip,
            &|enc| {
                enc.set_buffer(0, Some(&xb), 0);
                enc.set_buffer(1, Some(&sb), 0);
                enc.set_buffer(2, Some(&ob), 0);
                enc.set_bytes(3, 4, &1u32 as *const u32 as *const _);
                enc.set_bytes(4, 4, &(rows as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &(rowlen as u32) as *const u32 as *const _);
                enc.set_bytes(6, 4, &thr as *const f32 as *const _);
            },
            rows,
        );
        self.read(&ob, rows * rowlen)
    }

    fn vnorm(&self, x: &[f32]) -> Vec<f32> {
        let s = self.model.shape();
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let dkv = n_kv * hd;
        assert_eq!(x.len(), dkv);
        let xb = self.act_buf(x);
        let ob = self.new_f32(dkv);
        self.run(
            &self.pso.vnorm,
            &|enc| {
                enc.set_buffer(0, Some(&xb), 0);
                enc.set_buffer(1, Some(&ob), 0);
                enc.set_bytes(2, 4, &1u32 as *const u32 as *const _);
                enc.set_bytes(3, 4, &(n_kv as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &(hd as u32) as *const u32 as *const _);
                enc.set_bytes(5, 4, &s.rms_eps as *const f32 as *const _);
            },
            n_kv,
        );
        self.read(&ob, dkv)
    }

    fn sigmul(&self, attn: &[f32], gate: &[f32]) -> Vec<f32> {
        let dq = attn.len();
        assert_eq!(gate.len(), dq);
        let gb = self.act_buf(gate);
        let xb = self.act_buf(attn);
        self.run(
            &self.pso.sig,
            &|enc| {
                enc.set_buffer(0, Some(&gb), 0);
                enc.set_buffer(1, Some(&xb), 0);
                enc.set_bytes(2, 4, &(dq as u32) as *const u32 as *const _);
            },
            dq,
        );
        self.read(&xb, dq)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_decode(
        &self,
        q: &[f32],
        rel: &[f32],
        kc: &[f32],
        vc: &[f32],
        rel_bias: &[f32],
        sink: &[f32],
        n_vis: usize,
    ) -> Vec<f32> {
        let s = self.model.shape();
        let n_head = s.n_head as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let dq = n_head * hd;
        let dkv = n_kv * hd;
        let n_rel = s.d_rel as usize;
        let extent = s.rel_extent as usize;
        assert_eq!(q.len(), dq);
        assert_eq!(rel.len(), n_head * n_rel);
        assert_eq!(kc.len(), n_vis * dkv);
        assert_eq!(vc.len(), n_vis * dkv);
        assert_eq!(rel_bias.len(), extent * n_rel);
        assert_eq!(sink.len(), n_head);
        assert!(n_vis <= 2048, "decode attention n_vis {n_vis} > 2048");
        let qb = self.act_buf(q);
        let rb = self.act_buf(rel);
        let kb = self.act_buf(kc);
        let vb = self.act_buf(vc);
        let bb = self.wbuf(rel_bias);
        let sb = self.wbuf(sink);
        let ob = self.new_f32(dq);
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        // Round 35: split the key dimension when the chunk fits the split
        // kernel's 256-float scratch. `attn_decode` runs one threadgroup per
        // head and walks all n rows inside it, so its cost is linear in the
        // context with only 48 of 64 cores busy; `nsplit` chunks give
        // n_head * nsplit threadgroups and an n/nsplit serial walk.
        let nsplit = self.attn_split;
        if nsplit > 1 && n_vis.div_ceil(nsplit) <= ATTN_SPLIT_CHUNK_MAX {
            let slots = n_head * nsplit;
            let pm = self.new_f32(slots);
            let pl = self.new_f32(slots);
            let pacc = self.new_f32(slots * hd);
            let nsplit_u = nsplit as u32;
            self.run_chained(
                &self.pso.attn_split,
                &|enc| {
                    enc.set_buffer(0, Some(&qb), 0);
                    enc.set_buffer(1, Some(&rb), 0);
                    enc.set_buffer(2, Some(&kb), 0);
                    enc.set_buffer(3, Some(&vb), 0);
                    enc.set_buffer(4, Some(&bb), 0);
                    enc.set_buffer(5, Some(&pm), 0);
                    enc.set_buffer(6, Some(&pl), 0);
                    enc.set_buffer(7, Some(&pacc), 0);
                    enc.set_bytes(8, 4, &(n_head as u32) as *const u32 as *const _);
                    enc.set_bytes(9, 4, &(n_kv as u32) as *const u32 as *const _);
                    enc.set_bytes(10, 4, &(hd as u32) as *const u32 as *const _);
                    enc.set_bytes(11, 4, &(n_rel as u32) as *const u32 as *const _);
                    enc.set_bytes(12, 4, &(extent as u32) as *const u32 as *const _);
                    enc.set_bytes(13, 4, &((n_vis - 1) as u32) as *const u32 as *const _);
                    enc.set_bytes(14, 4, &0u32 as *const u32 as *const _);
                    enc.set_bytes(15, 4, &inv_sqrt_hd as *const f32 as *const _);
                    enc.set_bytes(16, 4, &nsplit_u as *const u32 as *const _);
                },
                slots,
                hd,
                &[&pm, &pl, &pacc],
                &self.pso.attn_merge,
                &|enc| {
                    enc.set_buffer(0, Some(&pm), 0);
                    enc.set_buffer(1, Some(&pl), 0);
                    enc.set_buffer(2, Some(&pacc), 0);
                    enc.set_buffer(3, Some(&sb), 0);
                    enc.set_buffer(4, Some(&ob), 0);
                    enc.set_bytes(5, 4, &(n_head as u32) as *const u32 as *const _);
                    enc.set_bytes(6, 4, &(hd as u32) as *const u32 as *const _);
                    enc.set_bytes(7, 4, &nsplit_u as *const u32 as *const _);
                },
                n_head,
                hd,
            );
            return self.read(&ob, dq);
        }
        self.run_groups(
            &self.pso.attn,
            &|enc| {
                enc.set_buffer(0, Some(&qb), 0);
                enc.set_buffer(1, Some(&rb), 0);
                enc.set_buffer(2, Some(&kb), 0);
                enc.set_buffer(3, Some(&vb), 0);
                enc.set_buffer(4, Some(&bb), 0);
                enc.set_buffer(5, Some(&sb), 0);
                enc.set_buffer(6, Some(&ob), 0);
                enc.set_bytes(7, 4, &(n_head as u32) as *const u32 as *const _);
                enc.set_bytes(8, 4, &(n_kv as u32) as *const u32 as *const _);
                enc.set_bytes(9, 4, &(hd as u32) as *const u32 as *const _);
                enc.set_bytes(10, 4, &(n_rel as u32) as *const u32 as *const _);
                enc.set_bytes(11, 4, &(extent as u32) as *const u32 as *const _);
                enc.set_bytes(12, 4, &((n_vis - 1) as u32) as *const u32 as *const _);
                enc.set_bytes(13, 4, &0u32 as *const u32 as *const _);
                enc.set_bytes(14, 4, &inv_sqrt_hd as *const f32 as *const _);
            },
            n_head,
            hd,
        );
        self.read(&ob, dq)
    }

    fn head_logits(&self, x: &[f32]) -> Vec<f32> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        assert_eq!(x.len(), d);
        let xb = self.act_buf(x);
        let ob = self.new_f32(self.head_rows);
        self.run(
            &self.pso.q6,
            &|enc| {
                enc.set_buffer(0, Some(&self.head_buf), 0);
                enc.set_buffer(1, Some(&xb), 0);
                enc.set_buffer(2, Some(&ob), 0);
                enc.set_bytes(3, 4, &(self.head_rows as u32) as *const u32 as *const _);
                enc.set_bytes(4, 4, &self.head_bpr as *const u32 as *const _);
            },
            self.head_rows,
        );
        let mut logits = self.read(&ob, self.head_rows);
        logits.truncate(s.unpadded_vocab_size as usize);
        let cap = s.final_logit_softcapping;
        if cap != 0.0 {
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
        logits
    }

    fn embed_norm(&self, tok: u32) -> Result<Vec<f32>> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        let (eb, ett, en) = self.model.shards().raw_handle("token_embd.weight")?;
        ensure!((tok as usize) < s.vocab_size as usize, "token {tok} outside the vocabulary");
        let ebbs = self.emb_bytes_per_token;
        let sure = en == s.vocab_size as usize * d;
        ensure!(sure, "token_embd: {en} elems");
        let off = tok as usize * ebbs;
        let row = &eb[off..off + ebbs];
        let ebuf = unsafe {
            self.device.new_buffer_with_data(
                row.as_ptr() as *const _,
                ebbs as u64,
                metal::MTLResourceOptions::StorageModeShared,
            )
        };
        let ef = self.new_f32(d);
        let ebs = ett.block_size() as usize;
        let ebpr = (d / ebs) as u32;
        self.run(
            &self.pso.q4k,
            &|enc| {
                enc.set_buffer(0, Some(&ebuf), 0);
                enc.set_buffer(1, Some(&ef), 0);
                enc.set_bytes(2, 4, &ebpr as *const u32 as *const _);
            },
            (ebpr as usize) * ebs,
        );
        let deq = self.read(&ef, d);
        Ok(self.norm(&self.tok_norm, &deq))
    }

    fn layer_weights(&self, il: usize) -> &SessionLayer {
        &self.layers[il]
    }
}

impl<'r> Inkling2DecodeSession<'r> {
    pub fn new(runner: &'r Inkling2DecodeRunner) -> Self {
        let states = (0..runner.n_layer())
            .map(|_| SessionState {
                k: Vec::new(),
                v: Vec::new(),
                k_hist: Vec::new(),
                v_hist: Vec::new(),
                a_hist: Vec::new(),
                f_hist: Vec::new(),
            })
            .collect();
        let policy = PrefetchPolicy::from_env();
        let prefetch_tx = if policy == PrefetchPolicy::Async {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, usize)>(256);
            std::thread::Builder::new()
                .name("inkling2-prefetch".into())
                .spawn(move || {
                    while let Ok((addr, len)) = rx.recv() {
                        unsafe {
                            libc::madvise(
                                addr as *mut libc::c_void,
                                len,
                                libc::MADV_WILLNEED,
                            );
                        }
                    }
                })
                .ok();
            Some(tx)
        } else {
            None
        };
        let expert_cap = std::env::var("INKLING_EXPERT_CACHE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            // Round 29's witnesses: a resident copy big enough to raise the hit
            // rate (3,072 slices, ~31 GB) costs more than it saves, because the
            // copy path runs at 0.17-0.24 GB/s against this volume's 0.40 GB/s
            // and displaces the page cache that was serving ~62% of the bytes.
            // The budget therefore stays at 384 (bindings are free here).
            .unwrap_or(384);
        Self {
            runner,
            states,
            pos: 0,
            last_logits: Vec::new(),
            expert_cache: std::collections::HashMap::new(),
            expert_order: std::collections::VecDeque::new(),
            expert_cap: expert_cap.max(1),
            expert_hits: 0,
            expert_misses: 0,
            expert_evictions: 0,
            prefill_reads: 0,
            prefill_bind_bytes: 0,
            res_pages_sampled: 0,
            res_pages_resident: 0,
            draws: 0,
            prefetch: policy,
            probe_dense: std::env::var("INKLING_EXPERT_PROBE").ok().as_deref() == Some("dense"),
            prefetch_tx,
            advises: 0,
            bind: BindPolicy::from_env(),
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// (hits, misses) of the expert-buffer cache. Exact reuse only.
    pub fn expert_stats(&self) -> (usize, usize) {
        (self.expert_hits, self.expert_misses)
    }

    /// Slice reads asked for (MADV_WILLNEED) since the session opened.
    pub fn expert_prefetch_calls(&self) -> usize {
        self.advises
    }

    /// (pages sampled, pages resident) of the selected expert slices.
    pub fn expert_residency(&self) -> (usize, usize) {
        (self.res_pages_sampled, self.res_pages_resident)
    }

    /// Bytes the cache currently holds as resident Metal buffers.
    /// Bytes materialised into the pinned tier and the tier's budget.
    pub fn expert_pin_stats(&self) -> (usize, usize) {
        let tier = self.runner.pin.borrow();
        (tier.bytes, tier.budget)
    }

    /// Round 60: (weight hits, weight misses, seconds in weight uploads, seconds
    /// in activation uploads, activation upload calls, seconds in readback,
    /// readback calls).
    pub fn host_stats(&self) -> (usize, usize, f64, f64, usize, f64, usize) {
        (
            self.runner.weight_hits.get(),
            self.runner.weight_misses.get(),
            self.runner.weight_upload_s.get(),
            self.runner.act_upload_s.get(),
            self.runner.act_upload_calls.get(),
            self.runner.read_s.get(),
            self.runner.read_calls.get(),
        )
    }

    /// Round 61: (prefill-pinned bytes, prefill budget, tier bytes, tier
    /// evictions) - how much of the tier the prefill filled and how much of it
    /// the decode had to reclaim.
    pub fn tier_admission(&self) -> (usize, usize, usize, usize) {
        let t = self.runner.pin.borrow();
        (t.prefill_bytes, t.prefill_budget, t.bytes, t.tier_evictions)
    }

    /// Round 58: (wired bytes, wire budget, mlock failures, wired pages sampled,
    /// wired pages resident, loose pages sampled, loose pages resident) of the
    /// tier's own anonymous buffers.
    pub fn expert_tier_residency(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let tier = self.runner.pin.borrow();
        (
            tier.wired,
            tier.wire_budget,
            tier.wire_fails,
            tier.wired_sampled,
            tier.wired_resident,
            tier.loose_sampled,
            tier.loose_resident,
        )
    }

    /// Evictions from the expert cache since the session opened.
    pub fn expert_evictions(&self) -> usize {
        self.expert_evictions
    }

    pub fn expert_cached_bytes(&self) -> usize {
        self.expert_cache
            .values()
            .map(|(g, d, _, _)| (g.length() + d.length()) as usize)
            .sum()
    }

    /// Expert-slice reads the layer-major prefill performed (one per selected
    /// union member per layer).
    pub fn prefill_reads(&self) -> usize {
        self.prefill_reads
    }

    /// Bytes the prefill bound (not copied) for the GPU this session.
    pub fn prefill_bind_bytes(&self) -> usize {
        self.prefill_bind_bytes
    }

    /// Round 44: drop every recorded per-kernel row. The table is cumulative by
    /// construction, and a prefill is 1,343,892 dispatches against a decode's
    /// 299,520, so a decode-scoped read has to start from empty.
    pub fn reset_runner_sites(&self) {
        self.runner.reset_sites();
    }

    /// Round 69: clear the per-phase host table for this request's decode.
    pub fn reset_host_phases(&self) {
        self.runner.reset_host_phases();
    }

    pub fn host_phases_enabled(&self) -> bool {
        self.runner.host_phases_enabled()
    }

    pub fn host_phases(&self) -> Vec<HostPhaseRow> {
        self.runner.host_phases()
    }

    /// (waits, seconds) of command-buffer synchronisation on the runner.
    pub fn runner_dispatch_stats(&self) -> (usize, f64) {
        self.runner.dispatch_stats()
    }

    /// (kernel, command buffers, seconds) heaviest first; empty unless
    /// `INKLING_SITE_STATS=1`. Answers which of a token's ~1,236 round trips the
    /// wait actually sits in - the question `runner_dispatch_stats` aggregates
    /// away.
    pub fn runner_dispatch_by_kernel(&self) -> Vec<(&'static str, usize, f64)> {
        self.runner.dispatch_by_kernel()
    }

    /// GPU dispatches encoded by the runner (kernels, not command buffers).
    pub fn runner_kernel_count(&self) -> usize {
        self.runner.kernel_count()
    }

    /// Round 68: (status reads, faults, the first fault's site) for this
    /// session's runner.
    pub fn runner_cb_fault_stats(&self) -> (usize, usize, usize, Option<String>) {
        self.runner.cb_fault_stats()
    }

    pub fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    /// Prefill the prompt layer-major; after this, [`Self::logits`] holds the
    /// distribution for the next token. The single-token `step` keeps the
    /// token-major path.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<()> {
        self.prefill_batched(tokens)
    }

    /// Layer-major prefill: for each layer the attention half runs token by
    /// token (ascending, so the KV caches, the four convolution histories and
    /// the block snapshots keep their sequential meaning), then the FFN half
    /// runs for every token with the layer's **union of selected experts**
    /// loaded once. The token-major order draws each (layer, expert) pair ~7x
    /// at 350 tokens; this schedule reads each once per layer.
    pub fn prefill_batched(&mut self, tokens: &[i32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "prefill: empty prompt");
        ensure!(
            tokens.len() <= self.runner.max_pos,
            "prefill: {} tokens exceed the {} position decode capacity",
            tokens.len(),
            self.runner.max_pos
        );
        let r = self.runner;
        let s = r.shape();
        let d = s.d_embd as usize;
        let n_layer = s.n_layer as usize;
        let n_head = s.n_head as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let dq = s.d_q() as usize;
        let dkv = s.d_kv() as usize;
        let n_rel = s.d_rel as usize;
        let extent = s.rel_extent as usize;
        let window = s.sliding_window as usize;
        let block_size = s.attn_res_block_size as usize;
        let ne = s.n_expert as usize;
        let top = s.n_expert_used as usize;
        let dexp = s.d_expert_ff as usize;
        let beta = s.situ_beta;
        let lb = s.situ_linear_beta;
        let kk = s.shortconv_kernel as usize;
        let t_len = tokens.len();
        // Round 43: the layer-major loader binds under the same policy the decode
        // path uses. `copy` here is 13,232 slices and ~139 GB of anonymous pages
        // per request; `nocopy` (the default, round 33's measured winner) reads
        // the model mmap. `INKLING_EXPERT_BIND=copy` restores the old arm.
        let bind = BindPolicy::from_env();
        let mut x: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        for &t in tokens {
            x.push(r.embed_norm(t as u32)?);
        }
        let mut snaps: Vec<Vec<Vec<f32>>> = (0..n_layer).map(|_| Vec::new()).collect();
        for il in 0..n_layer {
            let global = s.is_global(il);
            let w = r.layer_weights(il);
            let mut ffn_inp: Vec<Vec<f32>> = Vec::with_capacity(t_len);
            let mut ffn_rows: Vec<Vec<f32>> = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let pos = t;
                let st = &mut self.states[il];
                let mut cur = x[t].clone();
                let inp_sa = cur.clone();
                let mut blocks: Vec<Vec<f32>> = (0..il)
                    .step_by(block_size)
                    .map(|b| snaps[b][t].clone())
                    .collect();
                let (mut in_q, mut in_k, mut in_v) = if il == 0 {
                    (cur.clone(), cur.clone(), cur.clone())
                } else {
                    let nq = if global { 3usize } else { 1usize };
                    let mixed = r.mix(&blocks, &cur, &w.attn_query, nq);
                    if global {
                        (
                            mixed[0..d].to_vec(),
                            mixed[d..2 * d].to_vec(),
                            mixed[2 * d..3 * d].to_vec(),
                        )
                    } else {
                        (mixed.clone(), mixed.clone(), mixed)
                    }
                };
                if global {
                    in_q = r.norm(w.q_inp.as_ref().unwrap(), &in_q);
                    in_k = r.norm(w.k_inp.as_ref().unwrap(), &in_k);
                    in_v = r.norm(w.v_inp.as_ref().unwrap(), &in_v);
                } else {
                    in_q = r.norm(w.attn_norm.as_ref().unwrap(), &in_q);
                    in_k = in_q.clone();
                    in_v = in_q.clone();
                }
                let q0 = r.project(&w.q, &in_q);
                let k0 = r.project(&w.k, &in_k);
                let v0 = r.project(&w.v, &in_v);
                let rel0 = r.project(&w.rel, &in_q);
                let (kdyn, vdyn) = if global {
                    (
                        Some(r.densify(w.kproj.as_ref().unwrap(), kk * n_kv, d, &in_k)),
                        Some(r.densify(w.vproj.as_ref().unwrap(), kk * n_kv, d, &in_v)),
                    )
                } else {
                    (None, None)
                };
                let k = r.conv_step(&k0, &w.kconv, dkv, kdyn.as_deref(), &st.k_hist);
                let v = r.conv_step(&v0, &w.vconv, dkv, vdyn.as_deref(), &st.v_hist);
                st.k_hist.push(k0);
                if st.k_hist.len() > kk - 1 {
                    st.k_hist.remove(0);
                }
                st.v_hist.push(v0);
                if st.v_hist.len() > kk - 1 {
                    st.v_hist.remove(0);
                }
                let qcl = r.clip(&q0, &w.q_clip, n_head, hd, s.qk_clip_threshold);
                let ones = vec![1.0f32; dkv];
                let kcl = r.clip(&k, &ones, n_kv, hd, s.qk_clip_threshold);
                let vn = r.vnorm(&v);
                let rcl = r.clip(&rel0, &w.rel_clip, n_head, n_rel, s.rel_clip_threshold);
                let mut q = qcl;
                let mut rel = rcl;
                if global {
                    let tau = 1.0
                        + s.log_scaling_alpha
                            * (((pos as f32 + 1.0) / s.log_scaling_n_floor as f32).max(1.0)).ln();
                    for xx in q.iter_mut() {
                        *xx *= tau;
                    }
                    for xx in rel.iter_mut() {
                        *xx *= tau;
                    }
                }
                st.k.push(kcl);
                st.v.push(vn);
                ensure!(st.k.len() == pos + 1, "layer {il} cache {} != pos+1 {}", st.k.len(), pos + 1);
                let kmin = if s.sliding_window_pattern[il] {
                    pos.saturating_sub(window - 1)
                } else {
                    0
                };
                let n_vis = pos - kmin + 1;
                ensure!(n_vis <= 2048, "layer {il} visible rows {n_vis} > 2048");
                let kc: Vec<f32> = st.k[kmin..=pos].concat();
                let vc: Vec<f32> = st.v[kmin..=pos].concat();
                let sink = r.densify(&w.sink, n_head, d, &in_q);
                let attn = r.attn_decode(&q, &rel, &kc, &vc, &w.rel_bias, &sink, n_vis);
                let gate = r.project(&w.gate, &in_q);
                let gated = r.sigmul(&attn, &gate);
                let wo = r.project(&w.out, &gated);
                let a = r.conv_step(&wo, &w.attn_post, d, None, &st.a_hist);
                st.a_hist.push(wo);
                if st.a_hist.len() > kk - 1 {
                    st.a_hist.remove(0);
                }
                cur = a;
                if il % block_size == 0 {
                    blocks.push(inp_sa.clone());
                    snaps[il].push(inp_sa);
                } else {
                    for i in 0..d {
                        cur[i] += inp_sa[i];
                    }
                }
                ffn_inp.push(cur.clone());
                let mixed_f = r.mix(&blocks, &cur, &w.ffn_query, 1);
                ffn_rows.push(r.norm(&w.ffn_norm, &mixed_f));
            }
            // ---- FFN, layer-major with per-expert batching: for each expert in
            // the union, every token that selected it is one dispatch (gid decodes
            // to token,row), so the MoE's 24 dispatches per token-layer become
            // 3 x |union| per layer, on one command buffer.
            let mut probs_all: Vec<Vec<f32>> = Vec::with_capacity(t_len);
            let mut sels: Vec<Vec<usize>> = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let logits = r.densify(&w.router, ne, d, &ffn_rows[t]);
                let probs: Vec<f32> = logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut sel: Vec<usize> = (0..ne).collect();
                sel.sort_by(|&a, &b| {
                    (probs[b] + w.bias[b])
                        .partial_cmp(&(probs[a] + w.bias[a]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
                sel.truncate(top);
                probs_all.push(probs);
                sels.push(sel);
            }
            let mut by_expert: Vec<Vec<usize>> = vec![Vec::new(); ne];
            for t in 0..t_len {
                for &e in &sels[t] {
                    by_expert[e].push(t);
                }
            }
            let union: Vec<usize> = (0..ne).filter(|&e| !by_expert[e].is_empty()).collect();
            self.prefill_reads += union.len();
            let gu_name = format!("blk.{il}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{il}.ffn_down_exps.weight");
            let mut loaded: Vec<(usize, Buffer, Buffer, GgmlType, GgmlType)> = Vec::with_capacity(union.len());
            for &e in &union {
                let (gb, gt, _) = r.model.shards().raw_expert(&gu_name, e, ne)?;
                let (db, dt, _) = r.model.shards().raw_expert(&dn_name, e, ne)?;
                // Round 61: the prefill draws about 73 GB of slices over the
                // same fixture the decode then draws from, and used to bind
                // them without ever admitting them, so the decode re-read them
                // from the volume inside its measured tokens. This path fills
                // the tier's prefill share; the decode may reclaim it.
                let (gub, dnb) = match r.pin_materialise((il, e), &gb, &db, gt, dt, true) {
                    Some((pg, pd)) => (pg, pd),
                    None => (
                        bind_slice(&r.device, gb.as_ptr(), gb.len(), bind),
                        bind_slice(&r.device, db.as_ptr(), db.len(), bind),
                    ),
                };
                // Round 68: the prefill binds ~134 GB of these over the model
                // mmap with no copy. A refusal here hands the kernel an
                // unbound slot, whose zeros read exactly like an errored
                // command buffer and are invisible to `cb_check`.
                r.alloc_check(&gub, gb.len(), "prefill expert gate_up");
                r.alloc_check(&dnb, db.len(), "prefill expert down");
                self.prefill_bind_bytes += gb.len() + db.len();
                loaded.push((e, gub, dnb, gt, dt));
            }
            let wscales: Vec<f32> = (0..t_len)
                .map(|t| {
                    s.expert_weights_scale
                        / (sels[t].iter().map(|&e| probs_all[t][e]).sum::<f32>() + 1e-20)
                })
                .collect();
            let cmd = r.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            let mut outs: Vec<(usize, Buffer, usize)> = Vec::with_capacity(union.len());
            let mut keep: Vec<Buffer> = Vec::new();
            for &e in &union {
                let ts = &by_expert[e];
                let k = ts.len();
                let mut xcat = Vec::with_capacity(k * d);
                for &t in ts {
                    xcat.extend_from_slice(&ffn_rows[t]);
                }
                let x_buf = f32_buf(&r.device, &xcat);
                let g_buf = r.new_f32(k * 2 * dexp);
                let h_buf = r.new_f32(k * dexp);
                let y_buf = r.new_f32(k * d);
                let gu_rows = (2 * dexp) as u32;
                let gu_bpr = (d / 256) as u32;
                let ktok = k as u32;
                let (_, gub, dnb, gt, dt) = loaded
                    .iter()
                    .find(|(x, _, _, _, _)| *x == e)
                    .expect("selected expert was loaded");
                match gt {
                    GgmlType::IQ2_XXS => r.encode(
                        &r.pso.mv2t,
                        &|enc| {
                            enc.set_buffer(0, Some(gub), 0);
                            enc.set_buffer(1, Some(&x_buf), 0);
                            enc.set_buffer(2, Some(&r.g2_buf), 0);
                            enc.set_buffer(3, Some(&r.s2_buf), 0);
                            enc.set_buffer(4, Some(&g_buf), 0);
                            enc.set_bytes(5, 4, &gu_rows as *const u32 as *const _);
                            enc.set_bytes(6, 4, &gu_bpr as *const u32 as *const _);
                            enc.set_bytes(7, 4, &ktok as *const u32 as *const _);
                        },
                        k * 2 * dexp,
                        enc,
                    ),
                    GgmlType::IQ2_S => r.encode(
                        &r.pso.mv2st,
                        &|enc| {
                            enc.set_buffer(0, Some(gub), 0);
                            enc.set_buffer(1, Some(&x_buf), 0);
                            enc.set_buffer(2, Some(&r.g2s_buf), 0);
                            enc.set_buffer(3, Some(&g_buf), 0);
                            enc.set_bytes(4, 4, &gu_rows as *const u32 as *const _);
                            enc.set_bytes(5, 4, &gu_bpr as *const u32 as *const _);
                            enc.set_bytes(6, 4, &ktok as *const u32 as *const _);
                        },
                        k * 2 * dexp,
                        enc,
                    ),
                    other => bail!("{gu_name}: expert {e} is {other:?}"),
                }
                r.encode(
                    &r.pso.situ_t,
                    &|enc| {
                        enc.set_buffer(0, Some(&g_buf), 0);
                        enc.set_buffer(1, Some(&h_buf), 0);
                        enc.set_bytes(2, 4, &beta as *const f32 as *const _);
                        enc.set_bytes(3, 4, &lb as *const f32 as *const _);
                        enc.set_bytes(4, 4, &(dexp as u32) as *const u32 as *const _);
                        enc.set_bytes(5, 4, &ktok as *const u32 as *const _);
                    },
                    k * dexp,
                    enc,
                );
                let dn_bs = dt.block_size() as usize;
                ensure!(dexp % dn_bs == 0, "down block {dn_bs}");
                let dn_bpr = (dexp / dn_bs) as u32;
                let dn_rows = d as u32;
                match dt {
                    GgmlType::IQ3_XXS => r.encode(
                        &r.pso.mv3t,
                        &|enc| {
                            enc.set_buffer(0, Some(dnb), 0);
                            enc.set_buffer(1, Some(&h_buf), 0);
                            enc.set_buffer(2, Some(&r.g3_buf), 0);
                            enc.set_buffer(3, Some(&r.s2_buf), 0);
                            enc.set_buffer(4, Some(&y_buf), 0);
                            enc.set_bytes(5, 4, &dn_rows as *const u32 as *const _);
                            enc.set_bytes(6, 4, &dn_bpr as *const u32 as *const _);
                            enc.set_bytes(7, 4, &ktok as *const u32 as *const _);
                        },
                        k * d,
                        enc,
                    ),
                    GgmlType::IQ4_XS => r.encode(
                        &r.pso.mv4t,
                        &|enc| {
                            enc.set_buffer(0, Some(dnb), 0);
                            enc.set_buffer(1, Some(&h_buf), 0);
                            enc.set_buffer(2, Some(&r.iq4v_buf), 0);
                            enc.set_buffer(3, Some(&y_buf), 0);
                            enc.set_bytes(4, 4, &dn_rows as *const u32 as *const _);
                            enc.set_bytes(5, 4, &dn_bpr as *const u32 as *const _);
                            enc.set_bytes(6, 4, &ktok as *const u32 as *const _);
                        },
                        k * d,
                        enc,
                    ),
                    other => bail!("{dn_name}: expert {e} is {other:?}"),
                }
                keep.push(x_buf);
                keep.push(g_buf);
                keep.push(h_buf);
                outs.push((e, y_buf, k));
            }
            enc.end_encoding();
            let tw = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            r.cb_check(cmd, "prefill expert encoder");
            r.record_dispatch(tw.elapsed().as_secs_f64());
            let mut y_acc: Vec<Vec<f32>> = vec![vec![0.0f32; d]; t_len];
            for (e, y_buf, k) in &outs {
                let y = r.read(y_buf, *k * d);
                for (idx, &t) in by_expert[*e].iter().enumerate() {
                    let wgt = probs_all[t][*e] * wscales[t];
                    for j in 0..d {
                        y_acc[t][j] += wgt * y[idx * d + j];
                    }
                }
            }
            drop(keep);
            for t in 0..t_len {
                let st = &mut self.states[il];
                let ffn_conv = r.conv_step(&y_acc[t], &w.ffn_post, d, None, &st.f_hist);
                let acc_t = y_acc[t].clone();
                st.f_hist.push(acc_t);
                if st.f_hist.len() > kk - 1 {
                    st.f_hist.remove(0);
                }
                for i in 0..d {
                    x[t][i] = ffn_inp[t][i] + ffn_conv[i];
                }
            }
            // Round 68: localise a non-finite activation to the LAYER that
            // produced it. Through round 67 the only witness was the final
            // `prefill: non-finite logits`, which cannot distinguish a fault
            // in layer 3 from one in the head. One d-float scan a layer against
            // a multi-second layer is free.
            let lastt = t_len - 1;
            if !x[lastt].iter().all(|v| v.is_finite()) {
                let (nchk, nf, na, first) = r.cb_fault_stats();
                let bad = x[lastt].iter().filter(|v| !v.is_finite()).count();
                bail!(
                    "prefill: non-finite activation first seen after layer {il} \
                     ({bad} of {d} floats on the last prompt token), after {nf} \
                     fault(s) over {nchk} command buffer status read(s) and {na} \
                     refused allocation(s){}",
                    first.map(|s| format!("; first {s}")).unwrap_or_default()
                );
            }
        }
        // ---- head on the last prompt token.
        let last = t_len - 1;
        let blocks: Vec<Vec<f32>> = (0..n_layer)
            .step_by(block_size)
            .filter(|&b| b < snaps.len() && !snaps[b].is_empty())
            .map(|b| snaps[b][last].clone())
            .collect();
        // Round 68: the head is three stages - mix, norm, logits - and the old
        // check could only say that their composition was non-finite. Name the
        // stage, and say how many command buffers faulted on the way here.
        let head_mix = r.mix(&blocks, &x[last], &r.head_query, 1);
        let head_row = r.norm(&r.head_norm, &head_mix);
        let logits = r.head_logits(&head_row);
        let stage = if !head_mix.iter().all(|v| v.is_finite()) {
            Some("head mix")
        } else if !head_row.iter().all(|v| v.is_finite()) {
            Some("head norm")
        } else if !logits.iter().all(|v| v.is_finite()) {
            Some("head logits")
        } else {
            None
        };
        if let Some(stage) = stage {
            let (nchk, nf, na, first) = r.cb_fault_stats();
            bail!(
                "prefill: non-finite logits, first at {stage} (blocks {}, after {nf} \
                 fault(s) over {nchk} command buffer status read(s) and {na} refused \
                 allocation(s){})",
                blocks.len(),
                first.map(|s| format!("; first {s}")).unwrap_or_default()
            );
        }
        self.last_logits = logits;
        self.pos += t_len;
        Ok(())
    }


    pub fn step(&mut self, tok: i32) -> Result<()> {
        ensure!(
            self.pos + 1 <= self.runner.max_pos,
            "step: position {} beyond the {} position decode capacity",
            self.pos + 1,
            self.runner.max_pos
        );
        self.feed(tok)
    }

    fn feed(&mut self, tok: i32) -> Result<()> {
        let r = self.runner;
        let s = r.shape();
        let d = s.d_embd as usize;
        let n_layer = s.n_layer as usize;
        let n_head = s.n_head as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let dq = s.d_q() as usize;
        let dkv = s.d_kv() as usize;
        let extent = s.rel_extent as usize;
        let window = s.sliding_window as usize;
        let block_size = s.attn_res_block_size as usize;
        let ne = s.n_expert as usize;
        let top = s.n_expert_used as usize;
        let dexp = s.d_expert_ff as usize;
        let beta = s.situ_beta;
        let lb = s.situ_linear_beta;
        let pos = self.pos;

        let phase = r.phase_begin();
        let mut cur = r.embed_norm(tok as u32)?;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        r.phase_end(HostPhase::Embed, phase);

        for il in 0..n_layer {
            let phase = r.phase_begin();
            let global = s.is_global(il);
            let w = r.layer_weights(il);
            let st = &mut self.states[il];
            let inp_sa = cur.clone();
            let (mut in_q, mut in_k, mut in_v) = if il == 0 {
                (cur.clone(), cur.clone(), cur.clone())
            } else {
                let nq = if global { 3usize } else { 1usize };
                let mixed = r.mix(&blocks, &cur, &w.attn_query, nq);
                if global {
                    (
                        mixed[0..d].to_vec(),
                        mixed[d..2 * d].to_vec(),
                        mixed[2 * d..3 * d].to_vec(),
                    )
                } else {
                    (mixed.clone(), mixed.clone(), mixed)
                }
            };
            r.phase_end(HostPhase::AttnMix, phase);

            let phase = r.phase_begin();
            if global {
                // Round 62: the three input norms are independent, so they share
                // one command buffer and one commit-to-wait.
                let [a, b, c] = r.norm3(
                    [
                        w.q_inp.as_ref().unwrap(),
                        w.k_inp.as_ref().unwrap(),
                        w.v_inp.as_ref().unwrap(),
                    ],
                    [&in_q, &in_k, &in_v],
                );
                in_q = a;
                in_k = b;
                in_v = c;
            } else {
                in_q = r.norm(w.attn_norm.as_ref().unwrap(), &in_q);
                in_k = in_q.clone();
                in_v = in_q.clone();
            }
            r.phase_end(HostPhase::AttnNorm, phase);

            let phase = r.phase_begin();
            // Round 62: four independent projections, one command buffer.
            let [q0, k0, v0, rel0] =
                r.project4([&w.q, &w.k, &w.v, &w.rel], [&in_q, &in_k, &in_v, &in_q]);
            let (kdyn, vdyn) = if global {
                (
                    Some(r.densify(w.kproj.as_ref().unwrap(), (s.shortconv_kernel as usize) * n_kv, d, &in_k)),
                    Some(r.densify(w.vproj.as_ref().unwrap(), (s.shortconv_kernel as usize) * n_kv, d, &in_v)),
                )
            } else {
                (None, None)
            };
            r.phase_end(HostPhase::AttnProj4, phase);

            let phase = r.phase_begin();
            let kk = s.shortconv_kernel as usize;
            let mut k = r.conv_step(&k0, &w.kconv, dkv, kdyn.as_deref(), &st.k_hist);
            let v = r.conv_step(&v0, &w.vconv, dkv, vdyn.as_deref(), &st.v_hist);
            st.k_hist.push(k0);
            if st.k_hist.len() > kk - 1 {
                st.k_hist.remove(0);
            }
            st.v_hist.push(v0);
            if st.v_hist.len() > kk - 1 {
                st.v_hist.remove(0);
            }
            r.phase_end(HostPhase::AttnKvPrep, phase);

            let phase = r.phase_begin();
            let ones = vec![1.0f32; dkv];
            // Round 62: the three clips are independent, so they share one
            // command buffer. `ones` is a per-token vector, never memoised.
            let [qcl, kcl, rcl] = r.clip3(
                [&q0, &k, &rel0],
                [&w.q_clip, &ones, &w.rel_clip],
                [true, false, true],
                [n_head, n_kv, n_head],
                [hd, hd, s.d_rel as usize],
                [
                    s.qk_clip_threshold,
                    s.qk_clip_threshold,
                    s.rel_clip_threshold,
                ],
            );
            r.phase_end(HostPhase::AttnClip3, phase);

            let phase = r.phase_begin();
            let vn = r.vnorm(&v);
            r.phase_end(HostPhase::AttnVnorm, phase);

            let phase = r.phase_begin();
            let mut q = qcl;
            let mut rel = rcl;
            if global {
                let tau = 1.0
                    + s.log_scaling_alpha
                        * (((pos as f32 + 1.0) / s.log_scaling_n_floor as f32).max(1.0)).ln();
                for x in q.iter_mut() {
                    *x *= tau;
                }
                for x in rel.iter_mut() {
                    *x *= tau;
                }
            }
            st.k.push(kcl);
            st.v.push(vn);
            r.phase_end(HostPhase::AttnTau, phase);

            let phase = r.phase_begin();
            ensure!(st.k.len() == pos + 1, "layer {il} cache {} != pos+1 {}", st.k.len(), pos + 1);
            let kmin = if s.sliding_window_pattern[il] {
                pos.saturating_sub(window - 1)
            } else {
                0
            };
            let n_vis = pos - kmin + 1;
            ensure!(n_vis <= 2048, "layer {il} visible rows {n_vis} > 2048");
            let kc: Vec<f32> = st.k[kmin..=pos].concat();
            let vc: Vec<f32> = st.v[kmin..=pos].concat();
            r.phase_end(HostPhase::AttnKvCache, phase);

            let phase = r.phase_begin();
            let sink = r.densify(&w.sink, n_head, d, &in_q);
            r.phase_end(HostPhase::AttnSink, phase);

            let phase = r.phase_begin();
            let attn = r.attn_decode(&q, &rel, &kc, &vc, &w.rel_bias, &sink, n_vis);
            r.phase_end(HostPhase::AttnDecode, phase);

            let phase = r.phase_begin();
            let gate = r.project(&w.gate, &in_q);
            r.phase_end(HostPhase::AttnGate, phase);

            let phase = r.phase_begin();
            let gated = r.sigmul(&attn, &gate);
            r.phase_end(HostPhase::AttnSigmul, phase);

            let phase = r.phase_begin();
            let wo = r.project(&w.out, &gated);
            r.phase_end(HostPhase::AttnOut, phase);

            let phase = r.phase_begin();
            let a = r.conv_step(&wo, &w.attn_post, d, None, &st.a_hist);
            st.a_hist.push(wo);
            if st.a_hist.len() > kk - 1 {
                st.a_hist.remove(0);
            }
            r.phase_end(HostPhase::AttnPost, phase);

            let phase = r.phase_begin();
            cur = a;
            if il % block_size == 0 {
                blocks.push(inp_sa);
            } else {
                for i in 0..d {
                    cur[i] += inp_sa[i];
                }
            }
            r.phase_end(HostPhase::Residual, phase);

            let phase = r.phase_begin();
            let ffn_inp = cur.clone();
            let mixed_f = r.mix(&blocks, &cur, &w.ffn_query, 1);
            let ffn_row = r.norm(&w.ffn_norm, &mixed_f);
            r.phase_end(HostPhase::FfnMixNorm, phase);

            let phase = r.phase_begin();
            let router_logits = r.densify(&w.router, ne, d, &ffn_row);
            let probs: Vec<f32> = router_logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut sel: Vec<usize> = (0..ne).collect();
            sel.sort_by(|&a, &b| {
                (probs[b] + w.bias[b])
                    .partial_cmp(&(probs[a] + w.bias[a]))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            sel.truncate(top);
            if self.probe_dense {
                // Round 35: price the dense graph alone at the protocol's own
                // context. No expert is drawn, bound or read; the layer's
                // residual still runs.
                sel.clear();
            }
            let sum: f32 = sel.iter().map(|&e| probs[e]).sum();
            let wscale = s.expert_weights_scale / (sum + 1e-20);
            r.phase_end(HostPhase::FfnRouter, phase);

            let phase = r.phase_begin();
            let mut y_acc = vec![0.0f32; d];
            let gu_name = format!("blk.{il}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{il}.ffn_down_exps.weight");
            let xb = f32_buf(&r.device, &ffn_row);
            // The expert half is one command buffer per layer: the eight
            // experts' 24 kernels are encoded back to back and waited once,
            // instead of 24 commit+wait round trips. The weight slices are
            // bound with `new_buffer_with_bytes_no_copy` over the model mmap
            // (the same binding the GLM5 expert path uses): the bytes already
            // live in the model's mapping, so the per-expert 10.5 MB copy into
            // a fresh Metal buffer was pure host work.
            let cmd = r.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            let mut keep: Vec<Buffer> = Vec::with_capacity(2 * sel.len());
            let mut outs: Vec<(Buffer, f32)> = Vec::with_capacity(sel.len());
            r.phase_end(HostPhase::ExpertPrep, phase);

            for &e in &sel {
                let phase = r.phase_begin();
                // Residency sample before the cache lookup: what the OS page
                // cache happened to hold for the slice we are about to draw.
                self.draws += 1;
                if self.draws % 8 == 0 {
                    let (gb, _, _) = r.model.shards().raw_expert(&gu_name, e, ne)?;
                    let (db, _, _) = r.model.shards().raw_expert(&dn_name, e, ne)?;
                    let (n1, r1) = sampled_resident_pages(gb.as_ptr(), gb.len(), 8);
                    let (n2, r2) = sampled_resident_pages(db.as_ptr(), db.len(), 8);
                    self.res_pages_sampled += n1 + n2;
                    self.res_pages_resident += r1 + r2;
                }
                let key = (il, e);
                // Round 62: a hit touches the order, so eviction is LRU.
                // Round 62: a hit touches the order only when eviction can run,
                // so the default path costs nothing; a scan of an 8,000-entry
                // deque on every hit would be 2.7 M comparisons per token.
                let pinned = if r.pin.borrow().map.contains_key(&key) {
                    let v = r.pin.borrow().map.get(&key).cloned();
                    if r.pin.borrow().prefill_budget > 0 {
                        r.pin.borrow_mut().touch(key);
                    }
                    v
                } else {
                    None
                };
                let (gub, dnb, gt, dt) = match pinned {
                    Some((g, dn, gt, dt, is_wired)) => {
                        self.expert_hits += 1;
                        // Round 58: what the tier itself costs. An anonymous page
                        // the compressor has taken must be decompressed before the
                        // GPU can read it, and that happens inside the command
                        // buffer's wait, so it looks like a slow kernel.
                        if self.draws % 8 == 0 {
                            let (n1, r1) =
                                sampled_resident_pages(g.contents() as *const u8, g.length() as usize, 6);
                            let (n2, r2) = sampled_resident_pages(
                                dn.contents() as *const u8,
                                dn.length() as usize,
                                6,
                            );
                            let mut tier = r.pin.borrow_mut();
                            if is_wired {
                                tier.wired_sampled += n1 + n2;
                                tier.wired_resident += r1 + r2;
                            } else {
                                tier.loose_sampled += n1 + n2;
                                tier.loose_resident += r1 + r2;
                            }
                        }
                        (g, dn, gt, dt)
                    }
                    None => {
                        self.expert_misses += 1;
                        let (gb, gt, _) = r.model.shards().raw_expert(&gu_name, e, ne)?;
                        let (db, dt, _) = r.model.shards().raw_expert(&dn_name, e, ne)?;
                        // No-copy binding again: the copy path measured
                        // 0.17 GB/s serial and 0.24 GB/s on 12 threads against
                        // this volume's own 0.40 GB/s, so a resident copy costs
                        // more than the page cache it displaces. What the copy
                        // was buying is residency, so ask the kernel for it
                        // instead: MADV_WILLNEED starts the read while this
                        // layer's non-expert kernels are still on the GPU.
                        match self.prefetch {
                            PrefetchPolicy::Off => {}
                            PrefetchPolicy::Sync => {
                                self.advises += 1;
                                unsafe {
                                    libc::madvise(
                                        gb.as_ptr() as *mut libc::c_void,
                                        gb.len(),
                                        libc::MADV_WILLNEED,
                                    );
                                    libc::madvise(
                                        db.as_ptr() as *mut libc::c_void,
                                        db.len(),
                                        libc::MADV_WILLNEED,
                                    );
                                }
                            }
                            PrefetchPolicy::Async => {
                                let tx = self.prefetch_tx.clone();
                                if let Some(tx) = tx {
                                    let sent = tx
                                        .try_send((gb.as_ptr() as usize, gb.len()))
                                        .is_ok()
                                        && tx
                                            .try_send((db.as_ptr() as usize, db.len()))
                                            .is_ok();
                                    if sent {
                                        self.advises += 1;
                                    }
                                }
                            }
                        }
                        let gub = bind_slice(&r.device, gb.as_ptr(), gb.len(), self.bind);
                        let dnb = bind_slice(&r.device, db.as_ptr(), db.len(), self.bind);
                        r.alloc_check(&gub, gb.len(), "decode expert gate_up");
                        r.alloc_check(&dnb, db.len(), "decode expert down");
                        // Round 40: cap 0 turns the LRU off (the pin tier
                        // serves every draw). The guard must test emptiness as
                        // well - `while len >= 0` with an empty order never
                        // terminates.
                        while !self.expert_order.is_empty()
                            && self.expert_order.len() >= self.expert_cap
                        {
                            if let Some(old) = self.expert_order.pop_front() {
                                self.expert_cache.remove(&old);
                                self.expert_evictions += 1;
                            }
                        }
                        self.expert_cache.insert(key, (gub.clone(), dnb.clone(), gt, dt));
                        self.expert_order.push_back(key);
                        // Round 36: materialise the slice into anonymous memory
                        // on its first draw, while the budget lasts. Owned bytes
                        // cannot be evicted by the file cache, so every later
                        // draw of this key costs no read at all - the
                        // difference between paying ~0.87 GB/token from the
                        // volume and paying the drawn set once per process.
                        match r.pin_materialise(key, &gb, &db, gt, dt, false) {
                            Some((pg, pd)) => (pg, pd, gt, dt),
                            None => (gub, dnb, gt, dt),
                        }
                    }
                };
                r.phase_end(HostPhase::ExpertDraw, phase);

                let phase = r.phase_begin();
                let g_buf = r.new_f32(2 * dexp);
                let h_buf = r.new_f32(dexp);
                let y_buf = r.new_f32(d);
                let gu_rows = (2 * dexp) as u32;
                let gu_bpr = (d / 256) as u32;
                match gt {
                    // Round 42: 8 threads per row (gid decodes to row, segment).
                    GgmlType::IQ2_XXS => r.encode(
                        &r.pso.mv2x8,
                        &|e| {
                            e.set_buffer(0, Some(&gub), 0);
                            e.set_buffer(1, Some(&xb), 0);
                            e.set_buffer(2, Some(&r.g2_buf), 0);
                            e.set_buffer(3, Some(&r.s2_buf), 0);
                            e.set_buffer(4, Some(&g_buf), 0);
                            e.set_bytes(5, 4, &gu_rows as *const u32 as *const _);
                            e.set_bytes(6, 4, &gu_bpr as *const u32 as *const _);
                        },
                        8 * 2 * dexp,
                        enc,
                    ),
                    GgmlType::IQ2_S => r.encode(
                        &r.pso.mv2s,
                        &|e| {
                            e.set_buffer(0, Some(&gub), 0);
                            e.set_buffer(1, Some(&xb), 0);
                            e.set_buffer(2, Some(&r.g2s_buf), 0);
                            e.set_buffer(3, Some(&g_buf), 0);
                            e.set_bytes(4, 4, &gu_rows as *const u32 as *const _);
                            e.set_bytes(5, 4, &gu_bpr as *const u32 as *const _);
                        },
                        2 * dexp,
                        enc,
                    ),
                    other => bail!("{gu_name}: expert {e} is {other:?}"),
                };
                r.encode(
                    &r.pso.situ,
                    &|e| {
                        e.set_buffer(0, Some(&g_buf), 0);
                        e.set_buffer(1, Some(&h_buf), 0);
                        e.set_bytes(2, 4, &beta as *const f32 as *const _);
                        e.set_bytes(3, 4, &lb as *const f32 as *const _);
                        e.set_bytes(4, 4, &(dexp as u32) as *const u32 as *const _);
                    },
                    dexp,
                    enc,
                );
                let dn_bs = dt.block_size() as usize;
                ensure!(dexp % dn_bs == 0, "down block {dn_bs}");
                let dn_bpr = (dexp / dn_bs) as u32;
                let dn_rows = d as u32;
                match dt {
                    GgmlType::IQ3_XXS => r.encode(
                        &r.pso.mv3x8,
                        &|e| {
                            e.set_buffer(0, Some(&dnb), 0);
                            e.set_buffer(1, Some(&h_buf), 0);
                            e.set_buffer(2, Some(&r.g3_buf), 0);
                            e.set_buffer(3, Some(&r.s2_buf), 0);
                            e.set_buffer(4, Some(&y_buf), 0);
                            e.set_bytes(5, 4, &dn_rows as *const u32 as *const _);
                            e.set_bytes(6, 4, &dn_bpr as *const u32 as *const _);
                        },
                        8 * d,
                        enc,
                    ),
                    GgmlType::IQ4_XS => r.encode(
                        &r.pso.mv4,
                        &|e| {
                            e.set_buffer(0, Some(&dnb), 0);
                            e.set_buffer(1, Some(&h_buf), 0);
                            e.set_buffer(2, Some(&r.iq4v_buf), 0);
                            e.set_buffer(3, Some(&y_buf), 0);
                            e.set_bytes(4, 4, &dn_rows as *const u32 as *const _);
                            e.set_bytes(5, 4, &dn_bpr as *const u32 as *const _);
                        },
                        d,
                        enc,
                    ),
                    other => bail!("{dn_name}: expert {e} is {other:?}"),
                };
                keep.push(g_buf);
                keep.push(h_buf);
                outs.push((y_buf, probs[e] * wscale));
                r.phase_end(HostPhase::ExpertEncode, phase);
            }
            let phase = r.phase_begin();
            enc.end_encoding();
            let tw = std::time::Instant::now();
            cmd.commit();
            cmd.wait_until_completed();
            r.cb_check(cmd, "decode expert encoder");
            r.record_dispatch(tw.elapsed().as_secs_f64());
            for (y_buf, wgt) in &outs {
                let y = r.read(y_buf, d);
                for i in 0..d {
                    y_acc[i] += wgt * y[i];
                }
            }
            r.phase_end(HostPhase::ExpertSubmit, phase);

            let phase = r.phase_begin();
            let ffn_conv = r.conv_step(&y_acc, &w.ffn_post, d, None, &st.f_hist);
            st.f_hist.push(y_acc);
            if st.f_hist.len() > kk - 1 {
                st.f_hist.remove(0);
            }
            for i in 0..d {
                cur[i] = ffn_inp[i] + ffn_conv[i];
            }
            r.phase_end(HostPhase::FfnPost, phase);
        }
        let phase = r.phase_begin();
        let head_row = r.norm(&r.head_norm, &r.mix(&blocks, &cur, &r.head_query, 1));
        let logits = r.head_logits(&head_row);
        ensure!(logits.iter().all(|v| v.is_finite()), "pos {pos}: non-finite logits");
        self.last_logits = logits;
        self.pos += 1;
        r.phase_end(HostPhase::Head, phase);
        Ok(())
    }
}

// The runner owns Metal buffers and drives one command queue; the server keeps
// it on a single worker thread, so moving it between threads is sound.
unsafe impl Send for Inkling2DecodeRunner {}
