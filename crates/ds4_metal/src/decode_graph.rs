//! Deterministic decode-graph planner — a Rust port of llama.cpp's ggml-metal
//! concurrency planner (`ggml-metal-common.cpp` mem-ranges + `ggml-metal-ops.cpp`
//! `concurrency_check`).
//!
//! ## What it is
//!
//! A decode step is a fixed list of primitive ops (per layer: rms, q/k/v matvec,
//! rope, kv-store, attention, o-proj, residual, rms, gate/up, swiglu, down,
//! residual; ×L; + embed, final norm, lm_head). The imperative driver
//! (`qwen2_decode_step_fast_kv`) re-decides op ordering and barriers every token
//! by hand: it emits a full buffer-scope barrier at *every* op-group boundary
//! because it has no global view of which ops actually depend on which.
//!
//! This module builds that global view once — an explicit node list with
//! per-node src/dst buffer ranges — and computes, deterministically, the minimal
//! set of barriers: a barrier is needed before a node **only** if one of its
//! ranges conflicts with a range produced since the last barrier. Independent
//! siblings (the 3 QKV matvecs, gate+up) then encode with no barrier between
//! them, exactly as ggml's planner allows.
//!
//! ## The rule (verbatim from ggml)
//!
//! A range is `(buf, [p0,p1), kind∈{Src,Dst})`. Two ranges conflict iff:
//!   - same `buf`, AND
//!   - not both `Src` (read/read never conflicts), AND
//!   - byte intervals overlap: `p0 < other.p1 && p1 >= other.p0`.
//!
//! A node is concurrent-safe iff none of its ranges conflict with any range
//! accumulated since the last barrier. On conflict: emit one barrier, clear the
//! accumulator. Then add the node's ranges.
//!
//! This is pure integer interval logic — no floats, no timing, no allocation in
//! the hot check — so the plan is byte-for-byte identical across runs and across
//! machines. That determinism is the point: the barrier placement is a *property
//! of the graph*, not of the scheduler's mood.
//!
//! ## Why Rust (and why this is the safe place to build it)
//!
//! ggml's planner is unchecked C: a wrong range (a missed src, an off-by-one p1)
//! silently drops a required barrier → memory corruption, the exact hazard class
//! (missing-barrier / RAW) the λ_tile calculus types away. Here the node's ranges
//! are derived from owned `BufId`s and the overlap logic is total and tested, so
//! the planner that decides "no barrier needed" is itself checked. The language
//! is not the speed axis (both lower through LLVM); it is the *correctness* axis
//! for the one component whose bug is invisible.

/// Stable identity of a GPU buffer for hazard tracking. In the wired path this is
/// the `metal::Buffer` object pointer (`.as_ptr() as usize`); in tests it is any
/// distinct integer. Distinct buffers never conflict.
pub type BufId = usize;

/// Which side of an op a range sits on. Read/read (Src/Src) on the same bytes is
/// safe and never forces a barrier; every other same-buffer overlap does.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RangeKind {
    Src,
    Dst,
}

/// A half-open byte interval `[p0, p1)` within buffer `buf`, tagged read or write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MemRange {
    pub buf: BufId,
    pub p0: u64,
    pub p1: u64,
    pub kind: RangeKind,
}

impl MemRange {
    pub fn src(buf: BufId, p0: u64, p1: u64) -> Self {
        Self {
            buf,
            p0,
            p1,
            kind: RangeKind::Src,
        }
    }
    pub fn dst(buf: BufId, p0: u64, p1: u64) -> Self {
        Self {
            buf,
            p0,
            p1,
            kind: RangeKind::Dst,
        }
    }

    /// Conflict predicate. Two rules, selectable — same-buffer + not-both-Src is
    /// common to both; they differ only on whether byte-offset is consulted.
    ///
    /// **Buffer-granularity** (the wired default): same `buf` and not both `Src`
    /// ⇒ conflict. Justified NOT by memory safety (a dropped GPU-order barrier is
    /// a *data* hazard, invisible to the host type system) but by our decode
    /// **allocation discipline**: every intermediate is its own distinct
    /// `DeferredBuf`/`MTLBuffer`, so two same-buffer touches are *always* a true
    /// producer→consumer edge on that tensor. The one buffer we sub-range — the KV
    /// ring, where `kv_store` writes position `pos` and `attn` reads `0..=pos` — is
    /// a genuine same-buffer RAW, so buffer-granularity keeps exactly the barrier
    /// it needs. This rule NEVER drops a barrier byte-ranges would keep; it only
    /// (rarely) keeps one byte-ranges would drop — the safe direction.
    ///
    /// **Byte-range** (ggml-faithful, `DS4_DECODE_GRAPH_BYTES=1`, kept for
    /// provenance/tests): additionally requires interval overlap
    /// `p0 < other.p1 && p1 >= other.p0`. Needed when tensors are views aliasing
    /// sub-ranges of a shared buffer, which ggml has and our decode does not.
    #[inline]
    fn conflicts(&self, other: &MemRange, rule: Rule) -> bool {
        if self.buf != other.buf {
            return false;
        }
        if self.kind == RangeKind::Src && other.kind == RangeKind::Src {
            return false;
        }
        match rule {
            // ggml-faithful interval overlap (conservative at a touching boundary).
            Rule::ByteRange => self.p0 < other.p1 && self.p1 >= other.p0,
            // Buffer-granularity: any same-buffer, not-both-read touch is a hazard.
            Rule::Buffer => true,
        }
    }
}

/// Which conflict granularity the planner uses.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Same-buffer + not-both-read ⇒ conflict. The wired default: justified by the
    /// decode's one-buffer-per-intermediate allocation. Never drops a real hazard.
    Buffer,
    /// Additionally requires byte-interval overlap. ggml-faithful; for aliasing
    /// sub-range views (which the decode path does not have).
    ByteRange,
}

/// One primitive op in the decode graph: a label (for tracing/provenance), its
/// input ranges (Src) and output ranges (Dst). The planner needs nothing else —
/// op semantics live in the encoder, dependencies live in the ranges.
#[derive(Clone, Debug)]
pub struct Node {
    pub label: &'static str,
    pub ranges: Vec<MemRange>,
}

impl Node {
    pub fn new(label: &'static str, ranges: Vec<MemRange>) -> Self {
        Self { label, ranges }
    }
}

/// The accumulator of ranges produced since the last barrier (ggml `mem_ranges`).
/// Cleared on every emitted barrier.
#[derive(Default)]
struct MemRanges {
    ranges: Vec<MemRange>,
}

impl MemRanges {
    fn reset(&mut self) {
        self.ranges.clear();
    }

    /// True iff `mr` conflicts with nothing accumulated (ggml `..._check`).
    fn check(&self, mr: &MemRange, rule: Rule) -> bool {
        !self.ranges.iter().any(|cmp| mr.conflicts(cmp, rule))
    }

    /// True iff EVERY range of the node is conflict-free against the accumulator.
    fn node_is_concurrent(&self, node: &Node, rule: Rule) -> bool {
        node.ranges.iter().all(|mr| self.check(mr, rule))
    }

    fn add_node(&mut self, node: &Node) {
        self.ranges.extend_from_slice(&node.ranges);
    }
}

/// The deterministic plan: for each node index (in graph order), whether a memory
/// barrier must be emitted *before* encoding it. `barrier_before[i] == true` means
/// "flush all prior writes before node i". `n_barriers` is the total.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub barrier_before: Vec<bool>,
    pub n_barriers: usize,
}

/// Plan the minimal barriers for a decode graph — the port of ggml's per-node
/// `concurrency_check`/`reset` loop. Deterministic: same nodes → same plan.
///
/// Node `i` needs a preceding barrier iff any of its ranges conflicts with a
/// range produced since the last barrier. On a barrier the accumulator is cleared
/// and the node's own ranges seed the fresh window.
pub fn plan(nodes: &[Node]) -> Plan {
    plan_with(nodes, Rule::Buffer)
}

/// Plan with an explicit conflict rule. `Rule::Buffer` is the wired default;
/// `Rule::ByteRange` is the ggml-faithful variant kept for provenance/tests.
pub fn plan_with(nodes: &[Node], rule: Rule) -> Plan {
    let mut acc = MemRanges::default();
    let mut barrier_before = Vec::with_capacity(nodes.len());
    let mut n_barriers = 0;

    for node in nodes {
        let concurrent = acc.node_is_concurrent(node, rule);
        if concurrent {
            barrier_before.push(false);
        } else {
            // conflict → barrier + reset, then this node starts a fresh window
            barrier_before.push(true);
            n_barriers += 1;
            acc.reset();
        }
        acc.add_node(node);
    }

    Plan {
        barrier_before,
        n_barriers,
    }
}

/// Live scope-local hazard tracker — the incremental form of `plan()` used while
/// encoding a real decode. Each op calls `decide(inputs, output)` in program
/// order; the tracker returns whether a barrier must be emitted *before* this op
/// (buffer-granularity rule), and accumulates the op's buffers into the current
/// window. A returned `true` resets the window (the caller emits the barrier).
/// Same decisions as `plan()` with `Rule::Buffer`, produced online.
pub struct LiveTracker {
    dst: Vec<BufId>,
    src: Vec<BufId>,
    n_ops: usize,
    n_planned_barriers: usize,
    /// Ordered node list (for the liveness-colouring pass). Each op appends one Node
    /// with its Src inputs + Dst output. Only populated via `record_node`.
    nodes: Vec<Node>,
}

impl LiveTracker {
    pub fn new() -> Self {
        Self {
            dst: Vec::new(),
            src: Vec::new(),
            n_ops: 0,
            n_planned_barriers: 0,
            nodes: Vec::new(),
        }
    }

    /// Decide whether this op needs a barrier before it, then record its buffers.
    /// Conflict iff this op reads a buffer written since the last barrier (RAW), or
    /// writes a buffer read (WAR) or written (WAW) since the last barrier.
    pub fn decide(&mut self, inputs: &[BufId], output: BufId) -> bool {
        self.n_ops += 1;
        let raw = inputs.iter().any(|i| self.dst.contains(i));
        let waw = self.dst.contains(&output);
        let war = self.src.contains(&output);
        let conflict = raw || waw || war;
        if conflict {
            self.n_planned_barriers += 1;
            self.dst.clear();
            self.src.clear();
        }
        for &i in inputs {
            if !self.src.contains(&i) {
                self.src.push(i);
            }
        }
        if !self.dst.contains(&output) {
            self.dst.push(output);
        }
        conflict
    }

    /// The "before op" half of `decide`: does this op need a barrier before it?
    /// RAW (an input was written since the last barrier), or WAR/WAW (the output —
    /// if a reused buffer — was read or written since the last barrier). On barrier,
    /// reset the window. Records inputs as reads. `record_write` completes the op.
    pub fn decide_before(&mut self, inputs: &[BufId], output: Option<BufId>) -> bool {
        self.n_ops += 1;
        let raw = inputs.iter().any(|i| self.dst.contains(i));
        let waw = output.map_or(false, |o| self.dst.contains(&o));
        let war = output.map_or(false, |o| self.src.contains(&o));
        let conflict = raw || waw || war;
        if conflict {
            self.n_planned_barriers += 1;
            self.dst.clear();
            self.src.clear();
        }
        for &i in inputs {
            if !self.src.contains(&i) {
                self.src.push(i);
            }
        }
        conflict
    }

    /// The "after op" half: record the produced buffer as a write in the window.
    pub fn record_write(&mut self, output: BufId) {
        if !self.dst.contains(&output) {
            self.dst.push(output);
        }
    }

    /// Append one Node (Src inputs + Dst output) to the ordered graph for the
    /// colouring pass. Called once per op (label is static provenance).
    pub fn record_node(&mut self, label: &'static str, inputs: &[BufId], output: BufId) {
        let mut ranges: Vec<MemRange> = inputs.iter().map(|&b| MemRange::src(b, 0, 0)).collect();
        ranges.push(MemRange::dst(output, 0, 0));
        self.nodes.push(Node::new(label, ranges));
    }

    /// The recorded ordered node list (for `colour`).
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// (planner barriers, imperative-baseline barriers) so far this scope.
    pub fn counts(&self) -> (usize, usize) {
        (self.n_planned_barriers, self.n_ops.saturating_sub(1))
    }
}

impl Default for LiveTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Liveness-colouring (linear-scan register allocation) over a decode graph.
///
/// Every activation buffer has a live interval `[def, last_use]` in program order:
/// `def` = the node index that first writes it (a Dst range), `last_use` = the last
/// node that reads OR writes it. Two buffers may share one physical slot iff their
/// intervals do not overlap. This assigns each `BufId` a slot number such that
/// same-slot buffers are never simultaneously live — the safety condition the naive
/// size-pool violated (it reused a buffer while still live, corrupting output).
///
/// The wiring then keeps ONE warm, resident-pinned physical buffer per (size, slot),
/// reused across layers/tokens. Because live ranges never overlap on a slot, reuse
/// is correct; because the same slot recurs every layer, the buffer stays hot —
/// the activation-locality win, made safe.
///
/// Deterministic: intervals and the scan are pure functions of node order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Colouring {
    /// `slot[buf]` — the physical slot each buffer id is assigned. Buffers sharing a
    /// slot have disjoint live ranges.
    pub slot: std::collections::HashMap<BufId, usize>,
    /// Number of distinct slots (the peak simultaneous live count = register pressure).
    pub n_slots: usize,
}

/// A buffer's live interval in node-index space.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Interval {
    buf: BufId,
    def: usize,
    last_use: usize,
}

/// Compute live intervals for every buffer that is DEFINED (written) in the graph.
/// A buffer read but never written (a model input / resident `x` seed) is excluded —
/// those are not pool-allocated, so they need no slot.
fn intervals(nodes: &[Node]) -> Vec<Interval> {
    use std::collections::HashMap;
    let mut def: HashMap<BufId, usize> = HashMap::new();
    let mut last: HashMap<BufId, usize> = HashMap::new();
    for (i, node) in nodes.iter().enumerate() {
        for r in &node.ranges {
            match r.kind {
                RangeKind::Dst => {
                    def.entry(r.buf).or_insert(i);
                    // a write is also a use of the slot at i
                    let e = last.entry(r.buf).or_insert(i);
                    if i > *e {
                        *e = i;
                    }
                }
                RangeKind::Src => {
                    let e = last.entry(r.buf).or_insert(i);
                    if i > *e {
                        *e = i;
                    }
                }
            }
        }
    }
    let mut out: Vec<Interval> = def
        .into_iter()
        .map(|(buf, d)| Interval {
            buf,
            def: d,
            last_use: *last.get(&buf).unwrap_or(&d),
        })
        .collect();
    // Deterministic order: by def, then last_use, then buf.
    out.sort_by(|a, b| (a.def, a.last_use, a.buf).cmp(&(b.def, b.last_use, b.buf)));
    out
}

/// Linear-scan colouring. Assign each defined buffer the lowest-numbered slot whose
/// current occupant has expired (`last_use < this.def`). Free slots are recycled.
pub fn colour(nodes: &[Node]) -> Colouring {
    let ivs = intervals(nodes);
    // slot_end[s] = the last_use of the buffer currently holding slot s.
    let mut slot_end: Vec<usize> = Vec::new();
    let mut slot: std::collections::HashMap<BufId, usize> = std::collections::HashMap::new();
    for iv in &ivs {
        // Find the lowest slot whose occupant expired strictly before this def.
        let mut assigned = None;
        for (s, end) in slot_end.iter_mut().enumerate() {
            if *end < iv.def {
                *end = iv.last_use;
                assigned = Some(s);
                break;
            }
        }
        let s = match assigned {
            Some(s) => s,
            None => {
                slot_end.push(iv.last_use);
                slot_end.len() - 1
            }
        };
        slot.insert(iv.buf, s);
    }
    Colouring {
        n_slots: slot_end.len(),
        slot,
    }
}

/// The replayable allocation plan for one decode token. Built ONCE from a recorded
/// node list (a token's op sequence) by colouring it; then every structurally
/// identical token allocates warm pooled buffers by `(size, slot)` in the same
/// order, reusing hot memory safely (colouring guarantees no live-range overlap on
/// a slot).
///
/// Self-checking: `slots` is indexed by allocation-site order (the i-th Dst-writing
/// op gets `slots[i]`), and `sizes[i]` is that op's output size. A replaying token
/// must present the same size sequence; a mismatch means the graph changed
/// (unexpected) and the caller must fall back to fresh allocation — so a wrong plan
/// can never silently corrupt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocPlan {
    /// Per allocation-site (in program order), the physical slot to use.
    pub slots: Vec<usize>,
    /// Per allocation-site, the output element count (for the self-check + pool key).
    pub sizes: Vec<usize>,
    /// Total distinct slots (peak register pressure).
    pub n_slots: usize,
}

/// Build an `AllocPlan` from a recorded node list. Nodes must be in program order,
/// each with exactly one Dst (its output). `sizes[i]` is supplied in parallel
/// (the node ranges carry byte extents of 0 in the decode recording, so the caller
/// passes real output element counts by alloc-site order).
pub fn build_alloc_plan(nodes: &[Node], sizes: &[usize]) -> AllocPlan {
    let c = colour(nodes);
    // Map each node's Dst buffer to its slot, in program order.
    let mut slots = Vec::with_capacity(nodes.len());
    for n in nodes {
        let out = n
            .ranges
            .iter()
            .rev()
            .find(|r| r.kind == RangeKind::Dst)
            .map(|r| r.buf);
        let slot = out.and_then(|b| c.slot.get(&b).copied()).unwrap_or(0);
        slots.push(slot);
    }
    AllocPlan {
        slots,
        sizes: sizes.to_vec(),
        n_slots: c.n_slots,
    }
}

/// SAFETY CHECKER: verify a `Plan` separates EVERY true hazard, independently of how the
/// plan was produced. This is the guard that must pass before a tracker is trusted on a
/// concurrent encoder — an under-barriered plan is silent GPU corruption.
///
/// A hazard exists between ops i<j iff they touch the same buffer and at least one WRITES
/// it (RAW/WAR/WAW; SRC∩SRC is safe). The plan is safe iff for every such (i,j) there is a
/// barrier at some node k with i < k <= j (i.e. `barrier_before[k]` true), which flushes op
/// i's effects before op j runs. Returns the first violating (i, j, buf) if unsafe.
pub fn find_unseparated_hazard(nodes: &[Node], plan: &Plan) -> Option<(usize, usize, BufId)> {
    for j in 0..nodes.len() {
        for i in 0..j {
            // does (i, j) have a write-hazard on some shared buffer?
            for rj in &nodes[j].ranges {
                for ri in &nodes[i].ranges {
                    if ri.buf != rj.buf {
                        continue;
                    }
                    let both_src = ri.kind == RangeKind::Src && rj.kind == RangeKind::Src;
                    if both_src {
                        continue;
                    }
                    // byte-overlap (buffer-granularity if either extent is 0..0)
                    let overlap = (ri.p0 == 0 && ri.p1 == 0)
                        || (rj.p0 == 0 && rj.p1 == 0)
                        || (ri.p0 < rj.p1 && ri.p1 >= rj.p0);
                    if !overlap {
                        continue;
                    }
                    // is there a barrier in (i, j] ?
                    let separated = ((i + 1)..=j).any(|k| plan.barrier_before[k]);
                    if !separated {
                        return Some((i, j, ri.buf));
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two writes to the SAME buffer bytes must be separated by a barrier (WAW).
    #[test]
    fn waw_same_buffer_forces_barrier() {
        let nodes = vec![
            Node::new("w0", vec![MemRange::dst(1, 0, 100)]),
            Node::new("w1", vec![MemRange::dst(1, 0, 100)]),
        ];
        let p = plan(&nodes);
        assert_eq!(p.barrier_before, vec![false, true]);
        assert_eq!(p.n_barriers, 1);
    }

    // Independent siblings writing DIFFERENT buffers run concurrently — no barrier.
    // (The 3 QKV matvecs on the same xin: reads shared src, writes distinct dst.)
    #[test]
    fn independent_siblings_no_barrier() {
        let xin = 10;
        let (q, k, v) = (20, 21, 22);
        let nodes = vec![
            Node::new(
                "q",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(q, 0, 64)],
            ),
            Node::new(
                "k",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(k, 0, 64)],
            ),
            Node::new(
                "v",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(v, 0, 64)],
            ),
        ];
        let p = plan(&nodes);
        // shared src reads never conflict; distinct dsts never conflict → all concurrent
        assert_eq!(p.barrier_before, vec![false, false, false]);
        assert_eq!(p.n_barriers, 0);
    }

    // RAW: a node reading what a prior node wrote needs a barrier.
    #[test]
    fn raw_read_after_write_forces_barrier() {
        let buf = 5;
        let nodes = vec![
            Node::new("produce", vec![MemRange::dst(buf, 0, 40)]),
            Node::new(
                "consume",
                vec![MemRange::src(buf, 0, 40), MemRange::dst(99, 0, 40)],
            ),
        ];
        let p = plan(&nodes);
        assert_eq!(p.barrier_before, vec![false, true]);
    }

    // Strictly-separated byte ranges (a full page gap) in the same buffer do NOT
    // conflict — the disjoint case that lets the planner overlap. Note ggml's rule
    // is conservative at a *touching* boundary (`p1 >= other.p0`), so only a real
    // gap (not adjacency) is treated as disjoint; see `boundary_touch_conflicts_on_ge`.
    #[test]
    fn disjoint_ranges_same_buffer_no_barrier() {
        // Byte-range rule only: strictly-separated intervals in one buffer are
        // disjoint. (Under the buffer-granularity default they would conflict —
        // see `buffer_granularity_kv_ring_raw`.)
        let ring = 7;
        let nodes = vec![
            Node::new("write_pos", vec![MemRange::dst(ring, 400, 440)]),
            // read [0,399): 0 < 440 && 399 >= 400 is false → no overlap → concurrent
            Node::new(
                "read_prefix",
                vec![MemRange::src(ring, 0, 399), MemRange::dst(8, 0, 40)],
            ),
        ];
        let p = plan_with(&nodes, Rule::ByteRange);
        assert_eq!(p.barrier_before, vec![false, false]);
    }

    // Buffer-granularity (default): the KV-ring same-buffer write-then-read is a
    // true RAW and MUST get a barrier, even though the byte ranges are disjoint.
    // This is the case that proves buffer-granularity never drops a real hazard.
    #[test]
    fn buffer_granularity_kv_ring_raw() {
        let ring = 7;
        let nodes = vec![
            Node::new("kv_store", vec![MemRange::dst(ring, 400, 440)]),
            Node::new(
                "attn_read",
                vec![MemRange::src(ring, 0, 399), MemRange::dst(8, 0, 40)],
            ),
        ];
        let p = plan(&nodes); // default = buffer-granularity
        assert_eq!(
            p.barrier_before,
            vec![false, true],
            "same-buffer RAW needs a barrier"
        );
    }

    // The half-open boundary rule: `p0 < other.p1 && p1 >= other.p0`. Touching at
    // the boundary (p1 == other.p0) counts as overlap on the `>=` side.
    #[test]
    fn boundary_touch_conflicts_on_ge() {
        // A wrote [0,100); B reads [100,200) → 100 < 100 false → no conflict.
        let a = MemRange::dst(1, 0, 100);
        let b = MemRange::src(1, 100, 200);
        assert!(!b.conflicts(&a, Rule::ByteRange));
        // A wrote [0,100); B reads [99,200) → 99 < 100 && 200>=0 → conflict.
        let c = MemRange::src(1, 99, 200);
        assert!(c.conflicts(&a, Rule::ByteRange));
    }

    // A realistic single-layer chain: the residual stream serializes (RAW each
    // step) but the QKV / gate-up siblings inside it do not. Barriers land exactly
    // at the dependency edges, not at every op.
    #[test]
    fn one_layer_chain_barrier_count() {
        let x = 1; // residual stream buffer (reused)
        let xin = 2; // post-rms
        let (q, k, v, o) = (3, 4, 5, 6);
        let kv = 7;
        let attn = 8;
        let xin2 = 9;
        let (gate, up, act, down) = (11, 12, 13, 14);
        let nodes = vec![
            Node::new(
                "rms1",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin, 0, 64)],
            ),
            Node::new(
                "q",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(q, 0, 64)],
            ),
            Node::new(
                "k",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(k, 0, 64)],
            ),
            Node::new(
                "v",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(v, 0, 64)],
            ),
            Node::new(
                "kv_store",
                vec![
                    MemRange::src(k, 0, 64),
                    MemRange::src(v, 0, 64),
                    MemRange::dst(kv, 0, 128),
                ],
            ),
            Node::new(
                "attn",
                vec![
                    MemRange::src(q, 0, 64),
                    MemRange::src(kv, 0, 128),
                    MemRange::dst(attn, 0, 64),
                ],
            ),
            Node::new(
                "o",
                vec![MemRange::src(attn, 0, 64), MemRange::dst(o, 0, 64)],
            ),
            Node::new(
                "res1",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(o, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
            Node::new(
                "rms2",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin2, 0, 64)],
            ),
            Node::new(
                "gate",
                vec![MemRange::src(xin2, 0, 64), MemRange::dst(gate, 0, 64)],
            ),
            Node::new(
                "up",
                vec![MemRange::src(xin2, 0, 64), MemRange::dst(up, 0, 64)],
            ),
            Node::new(
                "swiglu",
                vec![
                    MemRange::src(gate, 0, 64),
                    MemRange::src(up, 0, 64),
                    MemRange::dst(act, 0, 64),
                ],
            ),
            Node::new(
                "down",
                vec![MemRange::src(act, 0, 64), MemRange::dst(down, 0, 64)],
            ),
            Node::new(
                "res2",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(down, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
        ];
        let p = plan(&nodes);
        // Deterministic barrier positions: before each node whose src reads a
        // just-written dst, but NOT between q/k/v (share xin src, distinct dst)
        // nor between gate/up (share xin2 src, distinct dst).
        let want = vec![
            false, // rms1 (first)
            true,  // q needs xin from rms1
            false, // k concurrent with q
            false, // v concurrent
            true,  // kv_store reads k,v
            true,  // attn reads q,kv
            true,  // o reads attn
            true,  // res1 reads o (and writes x)
            true,  // rms2 reads x from res1
            true,  // gate reads xin2
            false, // up concurrent with gate
            true,  // swiglu reads gate,up
            true,  // down reads act
            true,  // res2 reads down
        ];
        assert_eq!(p.barrier_before, want, "barrier plan mismatch");
        // 10 barriers for the true dependency edges; q/k/v (share xin) and gate/up
        // (share xin2) each save one barrier vs the imperative "barrier at every
        // op-group boundary", which emits 13 (one per node after the first).
        assert_eq!(p.n_barriers, 10);
    }

    // The LiveTracker (online) must agree with plan(Rule::Buffer) (batch) on the
    // same graph — the wiring correctness invariant.
    #[test]
    fn live_tracker_matches_plan() {
        let x = 1;
        let xin = 2;
        let (q, k, v, o) = (3, 4, 5, 6);
        let kv = 7;
        let attn = 8;
        let xin2 = 9;
        let (gate, up, act, down) = (11, 12, 13, 14);
        let nodes = vec![
            Node::new(
                "rms1",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin, 0, 64)],
            ),
            Node::new(
                "q",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(q, 0, 64)],
            ),
            Node::new(
                "k",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(k, 0, 64)],
            ),
            Node::new(
                "v",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(v, 0, 64)],
            ),
            Node::new(
                "kv_store",
                vec![
                    MemRange::src(k, 0, 64),
                    MemRange::src(v, 0, 64),
                    MemRange::dst(kv, 0, 128),
                ],
            ),
            Node::new(
                "attn",
                vec![
                    MemRange::src(q, 0, 64),
                    MemRange::src(kv, 0, 128),
                    MemRange::dst(attn, 0, 64),
                ],
            ),
            Node::new(
                "o",
                vec![MemRange::src(attn, 0, 64), MemRange::dst(o, 0, 64)],
            ),
            Node::new(
                "res1",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(o, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
            Node::new(
                "rms2",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin2, 0, 64)],
            ),
            Node::new(
                "gate",
                vec![MemRange::src(xin2, 0, 64), MemRange::dst(gate, 0, 64)],
            ),
            Node::new(
                "up",
                vec![MemRange::src(xin2, 0, 64), MemRange::dst(up, 0, 64)],
            ),
            Node::new(
                "swiglu",
                vec![
                    MemRange::src(gate, 0, 64),
                    MemRange::src(up, 0, 64),
                    MemRange::dst(act, 0, 64),
                ],
            ),
            Node::new(
                "down",
                vec![MemRange::src(act, 0, 64), MemRange::dst(down, 0, 64)],
            ),
            Node::new(
                "res2",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(down, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
        ];
        let batch = plan_with(&nodes, Rule::Buffer);
        // Drive the online tracker with the same nodes (last dst = output range).
        let mut lt = LiveTracker::new();
        let mut online = Vec::new();
        for n in &nodes {
            let out = n
                .ranges
                .iter()
                .rev()
                .find(|r| r.kind == RangeKind::Dst)
                .unwrap()
                .buf;
            let ins: Vec<BufId> = n
                .ranges
                .iter()
                .filter(|r| r.kind == RangeKind::Src)
                .map(|r| r.buf)
                .collect();
            online.push(lt.decide(&ins, out));
        }
        assert_eq!(
            online, batch.barrier_before,
            "online tracker disagrees with batch plan"
        );
        assert_eq!(lt.counts().0, batch.n_barriers);
    }

    // decide_before + record_write must reproduce the atomic decide() plan.
    #[test]
    fn before_after_matches_atomic() {
        let x = 1;
        let xin = 2;
        let (q, k, v) = (3, 4, 5);
        let o = 6;
        let kv = 7;
        let attn = 8;
        let steps: Vec<(Vec<BufId>, BufId)> = vec![
            (vec![x], xin),
            (vec![xin], q),
            (vec![xin], k),
            (vec![xin], v),
            (vec![k, v], kv),
            (vec![q, kv], attn),
            (vec![attn], o),
            (vec![x, o], x),
        ];
        // atomic
        let mut a = LiveTracker::new();
        let atomic: Vec<bool> = steps.iter().map(|(i, o)| a.decide(i, *o)).collect();
        // before/after
        let mut b = LiveTracker::new();
        let mut split = Vec::new();
        for (i, o) in &steps {
            // reused buffer x is passed as Some output; fresh allocs as None (they
            // cannot alias the window). Here x==output only for the residual step.
            let out = if *o == x { Some(*o) } else { None };
            split.push(b.decide_before(i, out));
            b.record_write(*o);
        }
        assert_eq!(atomic, split, "before/after disagrees with atomic decide");
    }

    // The colouring SAFETY invariant: any two buffers sharing a slot have disjoint
    // live ranges. Verified by re-deriving intervals and checking pairwise.
    fn assert_colouring_safe(nodes: &[Node], c: &Colouring) {
        use std::collections::HashMap;
        // recompute intervals
        let mut def: HashMap<BufId, usize> = HashMap::new();
        let mut last: HashMap<BufId, usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for r in &n.ranges {
                if r.kind == RangeKind::Dst {
                    def.entry(r.buf).or_insert(i);
                }
                let e = last.entry(r.buf).or_insert(i);
                if i > *e {
                    *e = i;
                }
            }
        }
        let mut by_slot: HashMap<usize, Vec<(BufId, usize, usize)>> = HashMap::new();
        for (&buf, &sl) in &c.slot {
            let d = def[&buf];
            let l = last[&buf];
            by_slot.entry(sl).or_default().push((buf, d, l));
        }
        for (_, bufs) in &by_slot {
            for a in bufs {
                for b in bufs {
                    if a.0 == b.0 {
                        continue;
                    }
                    // disjoint iff a.last < b.def or b.last < a.def
                    let disjoint = a.2 < b.1 || b.2 < a.1;
                    assert!(
                        disjoint,
                        "buffers {} [{},{}] and {} [{},{}] share a slot but overlap",
                        a.0, a.1, a.2, b.0, b.1, b.2
                    );
                }
            }
        }
    }

    // The exact case the naive size-pool broke on: x, xin, xin2 all `hidden`, with
    // overlapping lifetimes → must get DISTINCT slots.
    #[test]
    fn three_live_same_size_get_distinct_slots() {
        let x = 1;
        let xin = 2;
        let xin2 = 3;
        let q = 4;
        let attn = 5;
        let o = 6;
        let nodes = vec![
            Node::new("seed_x", vec![MemRange::dst(x, 0, 64)]), // x defined
            Node::new(
                "rms1",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin, 0, 64)],
            ), // xin live
            Node::new(
                "q",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(q, 0, 64)],
            ),
            Node::new(
                "attn",
                vec![MemRange::src(q, 0, 64), MemRange::dst(attn, 0, 64)],
            ),
            Node::new(
                "o",
                vec![MemRange::src(attn, 0, 64), MemRange::dst(o, 0, 64)],
            ),
            Node::new(
                "res1",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(o, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
            Node::new(
                "rms2",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin2, 0, 64)],
            ), // xin2 live w/ x
        ];
        let c = colour(&nodes);
        assert_colouring_safe(&nodes, &c);
        // x lives across the whole token (def@0, last_use@6), so it never shares with
        // anything that overlaps it — in particular not xin (def@1,last@2) which is
        // live while x is. They must differ.
        assert_ne!(
            c.slot[&x], c.slot[&xin],
            "x and xin overlap but share a slot"
        );
        assert_ne!(
            c.slot[&x], c.slot[&xin2],
            "x and xin2 overlap but share a slot"
        );
    }

    // Non-overlapping same-role buffers DO share a slot (the locality win): xin from
    // layer L is dead before xin from layer L+1 is defined → same slot.
    #[test]
    fn disjoint_ranges_share_a_slot() {
        let a = 10;
        let b = 11;
        let c_ = 12;
        let nodes = vec![
            Node::new("def_a", vec![MemRange::dst(a, 0, 64)]),
            Node::new(
                "use_a_def_b",
                vec![MemRange::src(a, 0, 64), MemRange::dst(b, 0, 64)],
            ), // a dead after here
            Node::new(
                "use_b_def_c",
                vec![MemRange::src(b, 0, 64), MemRange::dst(c_, 0, 64)],
            ),
        ];
        let col = colour(&nodes);
        assert_colouring_safe(&nodes, &col);
        // a (def0,last1) and c (def2,last2) are disjoint → same slot; only 2 slots for 3 bufs.
        assert_eq!(col.n_slots, 2, "expected slot reuse: a and c should share");
    }

    // Colouring on the full one-layer chain is safe and pressure-bounded.
    #[test]
    fn one_layer_colouring_safe() {
        let x = 1;
        let xin = 2;
        let (q, k, v, o) = (3, 4, 5, 6);
        let kv = 7;
        let attn = 8;
        let xin2 = 9;
        let (gate, up, act, down) = (11, 12, 13, 14);
        let nodes = vec![
            Node::new("seed", vec![MemRange::dst(x, 0, 64)]),
            Node::new(
                "rms1",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin, 0, 64)],
            ),
            Node::new(
                "q",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(q, 0, 64)],
            ),
            Node::new(
                "k",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(k, 0, 64)],
            ),
            Node::new(
                "v",
                vec![MemRange::src(xin, 0, 64), MemRange::dst(v, 0, 64)],
            ),
            Node::new(
                "kv",
                vec![
                    MemRange::src(k, 0, 64),
                    MemRange::src(v, 0, 64),
                    MemRange::dst(kv, 0, 128),
                ],
            ),
            Node::new(
                "attn",
                vec![
                    MemRange::src(q, 0, 64),
                    MemRange::src(kv, 0, 128),
                    MemRange::dst(attn, 0, 64),
                ],
            ),
            Node::new(
                "o",
                vec![MemRange::src(attn, 0, 64), MemRange::dst(o, 0, 64)],
            ),
            Node::new(
                "res1",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(o, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
            Node::new(
                "rms2",
                vec![MemRange::src(x, 0, 64), MemRange::dst(xin2, 0, 64)],
            ),
            Node::new(
                "gate",
                vec![MemRange::src(xin2, 0, 64), MemRange::dst(gate, 0, 64)],
            ),
            Node::new(
                "up",
                vec![MemRange::src(xin2, 0, 64), MemRange::dst(up, 0, 64)],
            ),
            Node::new(
                "swiglu",
                vec![
                    MemRange::src(gate, 0, 64),
                    MemRange::src(up, 0, 64),
                    MemRange::dst(act, 0, 64),
                ],
            ),
            Node::new(
                "down",
                vec![MemRange::src(act, 0, 64), MemRange::dst(down, 0, 64)],
            ),
            Node::new(
                "res2",
                vec![
                    MemRange::src(x, 0, 64),
                    MemRange::src(down, 0, 64),
                    MemRange::dst(x, 0, 64),
                ],
            ),
        ];
        let col = colour(&nodes);
        assert_colouring_safe(&nodes, &col);
        // Fewer slots than buffers (reuse happened) but > 1 (x + transients coexist).
        assert!(
            col.n_slots >= 2 && col.n_slots < 13,
            "n_slots={} implausible",
            col.n_slots
        );
    }

    #[test]
    fn alloc_plan_slots_match_colouring() {
        let x = 1;
        let xin = 2;
        let xin2 = 3;
        let nodes = vec![
            Node::new("seed", vec![MemRange::dst(x, 0, 0)]),
            Node::new(
                "rms1",
                vec![MemRange::src(x, 0, 0), MemRange::dst(xin, 0, 0)],
            ),
            Node::new(
                "rms2",
                vec![MemRange::src(x, 0, 0), MemRange::dst(xin2, 0, 0)],
            ),
        ];
        let sizes = vec![64, 64, 64];
        let plan = build_alloc_plan(&nodes, &sizes);
        let c = colour(&nodes);
        // slot for node i == colour of node i's output.
        assert_eq!(plan.slots[0], c.slot[&x]);
        assert_eq!(plan.slots[1], c.slot[&xin]);
        assert_eq!(plan.slots[2], c.slot[&xin2]);
        // x overlaps xin and xin2 → all distinct.
        assert_ne!(plan.slots[0], plan.slots[1]);
        assert_ne!(plan.slots[0], plan.slots[2]);
    }

    // Determinism: colouring the same graph twice yields identical assignments.
    #[test]
    fn colouring_is_deterministic() {
        let nodes = vec![
            Node::new("a", vec![MemRange::dst(1, 0, 10)]),
            Node::new("b", vec![MemRange::src(1, 0, 10), MemRange::dst(2, 0, 10)]),
            Node::new("c", vec![MemRange::src(2, 0, 10), MemRange::dst(3, 0, 10)]),
        ];
        assert_eq!(colour(&nodes), colour(&nodes));
    }

    // THE SAFETY GUARANTEE: plan() output must separate every hazard (checker finds none).
    #[test]
    fn plan_output_is_always_safe() {
        // A battery of graphs incl. the one-layer chain, siblings, KV-ring-style same-buffer.
        let graphs: Vec<Vec<Node>> = vec![
            // sequential residual chain
            vec![
                Node::new(
                    "rms",
                    vec![MemRange::src(1, 0, 64), MemRange::dst(2, 0, 64)],
                ),
                Node::new("q", vec![MemRange::src(2, 0, 64), MemRange::dst(3, 0, 64)]),
                Node::new("k", vec![MemRange::src(2, 0, 64), MemRange::dst(4, 0, 64)]),
                Node::new(
                    "attn",
                    vec![
                        MemRange::src(3, 0, 64),
                        MemRange::src(4, 0, 64),
                        MemRange::dst(5, 0, 64),
                    ],
                ),
                Node::new(
                    "o",
                    vec![
                        MemRange::src(5, 0, 64),
                        MemRange::src(1, 0, 64),
                        MemRange::dst(1, 0, 64),
                    ],
                ),
            ],
            // KV-ring: same buffer written then read (sub-range)
            vec![
                Node::new(
                    "kv_store",
                    vec![MemRange::src(3, 0, 64), MemRange::dst(7, 400, 440)],
                ),
                Node::new(
                    "attn",
                    vec![
                        MemRange::src(3, 0, 64),
                        MemRange::src(7, 0, 440),
                        MemRange::dst(8, 0, 64),
                    ],
                ),
            ],
            // in-place rewrite (rope on q): reads q writes q
            vec![
                Node::new(
                    "rope",
                    vec![MemRange::src(9, 0, 64), MemRange::dst(9, 0, 64)],
                ),
                Node::new(
                    "use",
                    vec![MemRange::src(9, 0, 64), MemRange::dst(10, 0, 64)],
                ),
            ],
        ];
        for (gi, g) in graphs.iter().enumerate() {
            let p = plan_with(g, Rule::Buffer);
            assert_eq!(
                find_unseparated_hazard(g, &p),
                None,
                "plan() left a hazard in graph {gi}"
            );
            // byte-range rule must ALSO be safe (it barriers a superset or equal)
            let pb = plan_with(g, Rule::ByteRange);
            assert_eq!(
                find_unseparated_hazard(g, &pb),
                None,
                "ByteRange plan left a hazard in graph {gi}"
            );
        }
    }

    // The checker must CATCH an under-barriered plan (negative control — proves it works).
    #[test]
    fn checker_catches_missing_barrier() {
        let nodes = vec![
            Node::new("produce", vec![MemRange::dst(1, 0, 64)]),
            Node::new(
                "consume",
                vec![MemRange::src(1, 0, 64), MemRange::dst(2, 0, 64)],
            ),
        ];
        // a WRONG plan with no barrier before consume
        let bad = Plan {
            barrier_before: vec![false, false],
            n_barriers: 0,
        };
        assert!(
            find_unseparated_hazard(&nodes, &bad).is_some(),
            "checker missed a RAW hazard"
        );
        // the correct plan() is safe
        assert_eq!(find_unseparated_hazard(&nodes, &plan(&nodes)), None);
    }

    // Randomized: plan() is safe for arbitrary small graphs (fuzz the property).
    #[test]
    fn plan_safe_on_random_graphs() {
        // deterministic LCG (no rng dep)
        let mut seed: u64 = 0x1234_5678;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u32
        };
        for _ in 0..500 {
            let n = 3 + (next() % 10) as usize;
            let nbuf = 2 + (next() % 6) as usize;
            let mut nodes = Vec::new();
            for _ in 0..n {
                let out = (next() as usize % nbuf) as BufId;
                let n_in = (next() % 3) as usize;
                let mut ranges: Vec<MemRange> = (0..n_in)
                    .map(|_| MemRange::src((next() as usize % nbuf) as BufId, 0, 64))
                    .collect();
                ranges.push(MemRange::dst(out, 0, 64));
                nodes.push(Node::new("op", ranges));
            }
            let p = plan_with(&nodes, Rule::Buffer);
            assert_eq!(
                find_unseparated_hazard(&nodes, &p),
                None,
                "plan() unsafe on random graph"
            );
        }
    }

    // Determinism: planning the same graph twice yields identical plans.
    #[test]
    fn plan_is_deterministic() {
        let nodes = vec![
            Node::new("a", vec![MemRange::dst(1, 0, 10)]),
            Node::new("b", vec![MemRange::src(1, 0, 10), MemRange::dst(2, 0, 10)]),
            Node::new("c", vec![MemRange::src(2, 0, 10), MemRange::dst(3, 0, 10)]),
        ];
        assert_eq!(plan(&nodes), plan(&nodes));
    }
}
