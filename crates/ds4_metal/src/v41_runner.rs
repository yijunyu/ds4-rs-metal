//! A servable owner for the V4.1 decode step.
//!
//! [`v41_step::decode_step`] takes every part of the model as a separate
//! borrowed argument — the bridge, the weight source, the shape, the cache
//! state, the engram supplier — because that is what makes each one checkable
//! on its own. A server cannot hold a token's worth of borrowed arguments
//! across requests, so this module owns them: [`V41DecodeRunner`] holds what is
//! shared and immutable for the life of the process (the mappings, the Metal
//! bridge, the shape, the engram addressing) and [`V41DecodeSession`] holds what
//! advances with a conversation (the KV window, the compressed and indexer
//! caches, the rolling engram history and the position).
//!
//! The split matters for one reason beyond tidiness: the engram history
//! advances INSIDE the step and is asked for a position exactly once, so it
//! belongs to the session and not to the model. Two sessions sharing one
//! history would each read the other's n-grams.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};


/// Prefill's own accounting, summed ACROSS steps.
///
/// `V41DecodeSession::step` resets the bridge's cost counters on entry, so each step
/// reports one token and nothing accumulates -- which is why a prefill's split between
/// GPU and host had never been read. These accumulate what the bridge already measures
/// correctly: GPU-busy from Metal's `GPUEndTime - GPUStartTime`, not wall clock.
///
/// A prefill is a loop of these steps (see `V41DecodeSession::prefill`) -- 1019 of them
/// for the campaign's prompt -- so the per-step split IS the prefill's split.
pub(crate) static STEP_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_WALL_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_GPU_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_CBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static STEP_HOST_CHARGES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

use crate::v41_bridge::V41Bridge;
use crate::v41_gpu::{V41Shape, V41Source};
use crate::v41_step::{self, V41State};
use ds4_engine::engram::{EngramLayout, EngramReader, EngramRows};
use ds4_engine::gguf::GgufFile;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_engine::layer_view::MmapSource;

/// Which layout the weights arrived in. Both are served identically; they
/// differ only in how a tensor name reaches bytes, and in where the engram
/// table's addressing comes from.
enum Export {
    /// One file and its mapping.
    Single {
        g: GgufFile,
        map: MmapSource,
        path: PathBuf,
    },
    /// A shard set. The engram table is one concatenated tensor here, so its
    /// per-layer split has to be computed from the addressing rather than read
    /// off two tensor names.
    Sharded { g: ShardedGguf },
}

/// The model, loaded once and shared by every session.
pub struct V41DecodeRunner {
    /// **Declared first on purpose, and this is the opposite of the rule for
    /// locals.** The bridge caches no-copy Metal buffer windows into the
    /// mappings held by `export` and must be destroyed while those mappings are
    /// still valid. Struct fields drop in DECLARATION order, so the bridge has
    /// to come first here — whereas a function holding the same two as locals
    /// has to declare the mapping first, because locals drop in REVERSE
    /// declaration order. Getting this backwards leaves cached windows pointing
    /// into an unmapped range, which does not fail at the point of the mistake.
    bridge: V41Bridge,
    export: Export,
    shape: V41Shape,
    /// Engram addressing for a shard set, where it cannot come from the table.
    /// `None` for a single-file export, which carries its own and whose reader
    /// derives it per session.
    layout: Option<EngramLayout>,
    /// How many weight spans armed the direct-read path, and how many there are.
    /// Reported rather than asserted: a span that does not arm is served by
    /// synchronous page faults instead, which is correct and several times
    /// slower, and the recorded failure mode of that path is going quiet rather
    /// than going wrong.
    armed: (usize, usize),
}

impl V41DecodeRunner {
    /// Load a V4.1 export. `path` is the file, the directory holding a shard
    /// set, or any one of its shards.
    pub fn open(path: &Path) -> Result<Self> {
        let shard_set = path.is_dir() || is_split_name(path);
        if shard_set {
            Self::open_sharded(path)
        } else {
            Self::open_single(path)
        }
    }

    fn open_single(path: &Path) -> Result<Self> {
        let g = GgufFile::open(path).with_context(|| format!("open {}", path.display()))?;
        let shape = V41Shape::from_gguf(&g).context("reading the V4.1 shape")?;
        let map = MmapSource::open(path).with_context(|| format!("mmap {}", path.display()))?;
        let bridge = V41Bridge::open().context("opening the Metal bridge")?;
        let bytes = map.as_slice();
        // SAFETY: the mapping lives in `export` below, and `bridge` is the first
        // field of this struct, so it is dropped before the mapping it points
        // into. See the field comment.
        unsafe { bridge.register_model(bytes) };
        // Pair the span with its OWN path. The direct-read path keys offsets to
        // a descriptor, so a span paired with another file's descriptor reads a
        // valid offset in the wrong file and SUCCEEDS, returning other tensors'
        // bytes rather than an error.
        let armed = usize::from(unsafe { bridge.register_mapping_file(bytes, path) });
        Ok(Self {
            bridge,
            export: Export::Single {
                g,
                map,
                path: path.to_path_buf(),
            },
            shape,
            layout: None,
            armed: (armed, 1),
        })
    }

    fn open_sharded(path: &Path) -> Result<Self> {
        let first = if path.is_dir() {
            first_shard_in(path)?
        } else {
            path.to_path_buf()
        };
        let g = ShardedGguf::open(&first)
            .with_context(|| format!("open the shard set at {}", first.display()))?;
        let shape = V41Shape::from_gguf(g.meta_gguf()).context("reading the V4.1 shape")?;
        // Read from THIS export. These constants used to be transplanted from
        // another export of the same model, whose absence left the engram
        // contributing nothing at all — a different answer, not a smaller one.
        // A serving path must not have that outcome available to it, so a
        // missing layout is an error here and names the keys it looked for.
        let layout = EngramLayout::from_gguf(g.meta_gguf()).context(
            "this export does not describe its own engram, so there is no addressing that \
             reaches a row (looked for deepseek41.engram.{rows,primes,multipliers} and the \
             upstream deepseek41.ple.{head_vocab_sizes,layer_multipliers,head_offsets})",
        )?;
        let bridge = V41Bridge::open().context("opening the Metal bridge")?;
        let slices = g.shard_slices();
        let paths = g.paths();
        if slices.len() != paths.len() {
            bail!(
                "the shard set reports {} mappings and {} paths",
                slices.len(),
                paths.len()
            );
        }
        // DECLARE THE MODEL ONCE, NOT ONCE PER SHARD. `register_model` does not add
        // a mapping, it REPLACES the list -- and clears the span registry and the
        // no-copy window cache with it. Called inside this loop it left only the
        // LAST shard registered, so every weight in the other four failed
        // `weight_buffer`'s containment lookup and was copied to the device again on
        // EVERY token: 1.95 GiB of uploads a token against the ~0.4 a single first
        // touch cost, plus ~1000 extra buffer allocations, on the one export that is
        // 341 GB and whose expert reads those copies compete with. `register_mapping`
        // is the additive call this loop wanted.
        let mut armed = 0usize;
        for (i, (sl, p)) in slices.iter().zip(paths.iter()).enumerate() {
            // SAFETY: as in `open_single` — every mapping is owned by `export`
            // and outlives `bridge`, which is this struct's first field.
            if i == 0 {
                unsafe { bridge.register_model(sl) };
            }
            if unsafe { bridge.register_mapping_file(sl, p) } {
                armed += 1;
            }
        }
        // The containment lookup is what binds a weight no-copy, so the number of
        // live mappings has to be the number of shards for the fix to mean anything.
        // Asserted rather than reported: a registration that silently kept one shard
        // is exactly the state that produced the 1.95 GiB, and it did not error.
        if bridge.registered_mappings() != slices.len() {
            bail!(
                "{} mappings registered for {} shards; the no-copy windows would fall \
                 back to a per-token copy of every weight they hold",
                bridge.registered_mappings(),
                slices.len()
            );
        }
        let total = slices.len();
        drop(slices);
        Ok(Self {
            bridge,
            export: Export::Sharded { g },
            shape,
            layout: Some(layout),
            armed: (armed, total),
        })
    }

    pub fn shape(&self) -> &V41Shape {
        &self.shape
    }

    /// `(armed, total)` weight spans on the direct-read path. A caller that
    /// reports throughput should report this with it: the two configurations
    /// differ by several times on a cold read.
    pub fn armed_spans(&self) -> (usize, usize) {
        self.armed
    }

    /// Does this export read its weights through one file or a shard set?
    pub fn is_sharded(&self) -> bool {
        matches!(self.export, Export::Sharded { .. })
    }

    /// The Metal bridge, for a caller that needs its counters -- the upload
    /// volume is the observable that distinguishes a weight bound no-copy from
    /// one copied to the device on every token, and that difference is 6.34 GiB
    /// a token against 0.15, silent either way.
    pub fn bridge(&self) -> &V41Bridge {
        &self.bridge
    }

    fn source(&self) -> V41Source<'_> {
        match &self.export {
            Export::Single { g, map, .. } => V41Source::Single {
                g,
                bytes: map.as_slice(),
            },
            Export::Sharded { g } => V41Source::Sharded(g),
        }
    }

    /// A fresh engram supplier, with its own descriptors and its own history.
    fn engram(&self) -> Result<Box<dyn EngramRows>> {
        match &self.export {
            Export::Single { g, path, .. } => Ok(Box::new(
                EngramReader::open_single(g, path).context("opening the engram reader")?,
            )),
            Export::Sharded { g } => {
                let layout = self
                    .layout
                    .clone()
                    .context("a shard set without an engram layout")?;
                Ok(Box::new(
                    EngramReader::open_sharded(g, g.paths(), layout)
                        .context("opening the engram reader over the concatenated table")?,
                ))
            }
        }
    }
}

/// A prefilled session's state, reusable by another session on the same prompt.
///
/// The KV rings, the compressed and indexer caches and the position are host
/// vectors, so the fork is a clone; the device mirrors are rebuilt per step
/// from those rings. `logits` is carried because it is the prefill's last
/// output, the first token's distribution -- without it a reused session could
/// not sample where it left off.
#[derive(Clone)]
pub struct V41PrefillSnapshot {
    tokens: Vec<i32>,
    state: V41State,
    pos: u32,
    logits: Vec<f32>,
    /// The DEVICE rings at snapshot time; see `window_snapshot`.
    rings: Vec<Option<Vec<f32>>>,
}

const SNAP_MAGIC: &[u8; 8] = b"V41SNAP1";

impl V41PrefillSnapshot {
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    /// Write the snapshot to `path` (via a temporary file and a rename, so a
    /// reader never sees a half-written one). The file is only meaningful for
    /// the export that produced it; `load` checks the shape-fixed fields.
    pub fn save(&self, path: &Path) -> Result<()> {
        use crate::v41_step::snap_io::{put_f32s, put_u64};
        use std::io::Write;
        let tmp = path.with_extension("tmp");
        {
            let f = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
            let mut w = std::io::BufWriter::new(f);
            w.write_all(SNAP_MAGIC)?;
            put_u64(&mut w, self.tokens.len() as u64)?;
            for t in &self.tokens {
                w.write_all(&t.to_le_bytes())?;
            }
            put_u64(&mut w, self.pos as u64)?;
            put_f32s(&mut w, &self.logits)?;
            self.state.write_parts(&mut w)?;
            put_u64(&mut w, self.rings.len() as u64)?;
            for ring in &self.rings {
                match ring {
                    Some(v) => {
                        w.write_all(&[1u8])?;
                        put_f32s(&mut w, v)?;
                    }
                    None => w.write_all(&[0u8])?,
                }
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
        Ok(())
    }

    pub fn load(path: &Path, shape: &V41Shape) -> Result<Self> {
        use crate::v41_step::snap_io::{get_f32s, get_u64};
        use std::io::Read;
        let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut r = std::io::BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != SNAP_MAGIC {
            bail!("{}: not a V4.1 prefill snapshot", path.display());
        }
        let n = get_u64(&mut r)? as usize;
        let mut tokens = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            tokens.push(i32::from_le_bytes(b));
        }
        let pos = get_u64(&mut r)? as u32;
        let logits = get_f32s(&mut r)?;
        let state = V41State::read_parts(&mut r, shape)?;
        let nr = get_u64(&mut r)? as usize;
        let mut rings = Vec::with_capacity(nr);
        for _ in 0..nr {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            rings.push(if b[0] == 1 { Some(get_f32s(&mut r)?) } else { None });
        }
        Ok(Self { tokens, state, pos, logits, rings })
    }
}

/// One conversation's worth of state.
pub struct V41DecodeSession<'a> {
    runner: &'a V41DecodeRunner,
    /// Which per-slot device state this session owns (K/V ring set and
    /// index-cache mirror). Two sessions sharing the runner must not share this,
    /// or they blit into one another's rings; see MAX_DECODE_SLOTS.
    slot: usize,
    state: V41State,
    engram: Box<dyn EngramRows>,
    /// The hyper-connection weights for the next layer, reseeded per position by
    /// the step itself; carried here only so it is allocated once.
    pre: Vec<f32>,
    pos: u32,
    logits: Vec<f32>,
}

impl<'a> V41DecodeSession<'a> {
    pub fn new(runner: &'a V41DecodeRunner) -> Result<Self> {
        Self::with_slot(runner, 0)
    }

    /// Same, but owning a named slot's device state so several sessions can
    /// share one runner without overwriting each other's K/V rings.
    pub fn with_slot(runner: &'a V41DecodeRunner, slot: usize) -> Result<Self> {
        if slot >= v41_step::MAX_DECODE_SLOTS {
            anyhow::bail!(
                "decode session slot {slot} out of range (MAX_DECODE_SLOTS = {})",
                v41_step::MAX_DECODE_SLOTS
            );
        }
        Ok(Self {
            state: V41State::new(&runner.shape),
            engram: runner.engram()?,
            runner,
            slot,
            pre: Vec::new(),
            pos: 0,
            logits: Vec::new(),
        })
    }

    /// This session's device slot.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Feed one token at the current position and return its logits.
    ///
    /// The engram supplier is asked for exactly one position per call, which is
    /// why there is no batched form here: skipping a call shifts every row after
    /// it, and calling twice for one token consumes a position. Both are silent
    /// — every value stays individually plausible — so the one-call-per-position
    /// contract is kept by this being the only way in.
    pub fn step(&mut self, token: i32) -> Result<&[f32]> {
        let _step_t0 = std::time::Instant::now();
        // The token boundary: return the previous position's outputs to the
        // pool and re-read the per-token flags. Without this the output pool
        // never turns on and every scratch buffer is a fresh allocation.
        self.runner.bridge.reset_cost();
        let src = self.runner.source();
        let (out, _report) = v41_step::decode_step(
            &self.runner.bridge,
            &src,
            &self.runner.shape,
            &mut self.state,
            self.slot,
            self.pos,
            token,
            self.engram.as_mut(),
            &mut self.pre,
            &mut (),
            false,
        )?;
        self.pos += 1;
        self.logits = out;
        {
            use std::sync::atomic::Ordering::Relaxed;
            let c = self.runner.bridge.cost();
            let n = STEP_N.fetch_add(1, Relaxed) + 1;
            STEP_WALL_NS.fetch_add(_step_t0.elapsed().as_nanos() as u64, Relaxed);
            STEP_GPU_NS.fetch_add(c.gpu_ns, Relaxed);
            STEP_CBS.fetch_add(c.command_buffers as u64, Relaxed);
            STEP_HOST_CHARGES.fetch_add(c.host_charges as u64, Relaxed);
            // Reported every 128 steps on the path that actually runs, rather than
            // once at a phase end -- a report placed at a phase end the served path
            // never reaches already cost this campaign a whole round.
            if n % 128 == 0 {
                let wall = STEP_WALL_NS.load(Relaxed).max(1);
                let gpu = STEP_GPU_NS.load(Relaxed);
                eprintln!(
                    "ds4_metal: steps {n} | {:.1} ms/step wall, {:.1} ms/step GPU-busy \
                     ({:.1}% of wall) | {:.1} cbs/step, {:.1} host charges/step",
                    wall as f64 / 1e6 / n as f64,
                    gpu as f64 / 1e6 / n as f64,
                    100.0 * gpu as f64 / wall as f64,
                    STEP_CBS.load(Relaxed) as f64 / n as f64,
                    STEP_HOST_CHARGES.load(Relaxed) as f64 / n as f64,
                );
            }
        }
        Ok(&self.logits)
    }

    /// Step several sessions through ONE shared position, all at once.
    ///
    /// This is the batched entry the single-token `step` above deliberately is
    /// not: that method's contract is one engram call per position, and a naive
    /// batched *session* would break it. `v41_step::decode_step_batch` keeps the
    /// contract instead of breaking it, by taking one `EngramRows` per slot and
    /// asking each exactly once at the shared position — which is why this is a
    /// separate entry point rather than a loop around `step`.
    ///
    /// Every session must sit at the SAME position, because the layer loop
    /// decides branches that depend on `(il, pos)` once for the whole batch, and
    /// each session must own a distinct slot, because a shared slot shares its
    /// K/V ring. Both are checked here rather than left to produce wrong logits.
    ///
    /// The engram history and the device mirrors advance exactly once per
    /// session, so a caller that feeds every slot every token sees the same
    /// state it would have seen from N separate `step` calls — which is the
    /// property the bit-identity gate tests.
    pub fn step_batch(sessions: &mut [&mut Self], tokens: &[i32]) -> Result<()> {
        let n = sessions.len();
        if n == 0 {
            bail!("step_batch: no sessions");
        }
        if tokens.len() != n {
            bail!("step_batch: {} sessions but {} tokens", n, tokens.len());
        }
        // The runner is shared by every session and is only ever read here, so
        // take that reference (and the shape/source/bridge it reaches) BEFORE
        // the loop below hands out disjoint `&mut` pieces of each session. The
        // token boundary (`reset_cost`) is crossed once for the batch, exactly
        // as it is crossed once per token in the serial walk.
        let runner = sessions[0].runner;
        runner.bridge.reset_cost();
        let pos = sessions[0].pos;
        for (i, s) in sessions.iter().enumerate() {
            if s.pos != pos {
                bail!(
                    "step_batch: session {i} is at position {} but session 0 is at {pos}; the \
                     batched walk shares one position and cannot converge sessions that have \
                     consumed different numbers of tokens",
                    s.pos
                );
            }
            if !std::ptr::eq(s.runner, runner) {
                bail!("step_batch: session {i} belongs to a different runner than session 0");
            }
        }

        // Each field must be borrowed from a distinct session, so hand out
        // disjoint `&mut` pieces the same way the batch entry does for engrams.
        let mut states: Vec<&mut V41State> = Vec::with_capacity(n);
        let mut engrams: Vec<&mut dyn EngramRows> = Vec::with_capacity(n);
        let mut pres: Vec<&mut Vec<f32>> = Vec::with_capacity(n);
        let mut slots: Vec<usize> = Vec::with_capacity(n);
        for s in sessions.iter_mut() {
            slots.push(s.slot);
            states.push(&mut s.state);
            engrams.push(s.engram.as_mut());
            pres.push(&mut s.pre);
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if slots[i] == slots[j] {
                    bail!(
                        "step_batch: sessions {i} and {j} both own slot {}; a shared slot shares \
                         the KV ring, so each session needs its own",
                        slots[i]
                    );
                }
            }
        }

        let src = runner.source();
        let (outs, _reports) = v41_step::decode_step_batch(
            &runner.bridge,
            &src,
            &runner.shape,
            &mut states,
            &slots,
            tokens,
            pos,
            &mut engrams,
            &mut pres,
            &mut (),
            false,
        )?;

        for (s, out) in sessions.iter_mut().zip(outs) {
            s.pos += 1;
            s.logits = out;
        }
        Ok(())
    }

    /// Walk a prompt, position by position, keeping the last token's logits.
    ///
    /// This IS the prefill: V4.1's compressed-KV and indexer caches are built by
    /// the same per-position path a decode step takes, so there is no batched
    /// prompt shortcut to prefer. A long prompt therefore costs a prompt's worth
    /// of decode steps, which is a property of the model's caches and not of
    /// this wrapper.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            bail!("prefill needs at least one token");
        }
        for t in tokens {
            self.step(*t)?;
        }
        Ok(&self.logits)
    }

    /// A snapshot of this session after prefilling `tokens`, for another
    /// session that will be asked the same prompt.
    pub fn snapshot(&self, tokens: &[i32]) -> V41PrefillSnapshot {
        V41PrefillSnapshot {
            tokens: tokens.to_vec(),
            state: self.state.clone(),
            pos: self.pos,
            logits: self.logits.clone(),
            rings: self.runner.bridge.window_snapshot(self.slot),
        }
    }

    /// Adopt a snapshot instead of prefilling: clone its state, restore its
    /// logits, and advance a fresh engram through the same tokens. The engram
    /// is the one thing that is NOT in `V41State` -- it is a rolling history
    /// behind a trait object -- so it is replayed rather than copied, which is
    /// host work and leaves the once-per-position contract in one place.
    pub fn adopt(&mut self, snap: &V41PrefillSnapshot) -> Result<()> {
        if snap.pos as usize != snap.tokens.len() {
            bail!(
                "prefill snapshot: pos {} for {} tokens",
                snap.pos,
                snap.tokens.len()
            );
        }
        self.state = snap.state.clone();
        self.pos = snap.pos;
        self.logits = snap.logits.clone();
        self.pre.clear();
        // The device rings are the live KV state (the host rings are the
        // first-use template), and the 128-row window means a later session
        // overwrites the prefix's oldest rows. Put the snapshot's rings back
        // before decoding, and drop the key-cache mirror so its row count is
        // rebuilt from the cloned host cache.
        //
        // Order matters: reset_session_mirrors drops this slot's window rings
        // as well as its key caches (42adf2b), so it must run BEFORE the
        // restore. The other order discarded the restored rings at once and
        // the next step re-uploaded the stale host template instead.
        self.runner.bridge.reset_session_mirrors(self.slot);
        self.runner.bridge.window_restore(self.slot, &snap.rings)?;
        for t in &snap.tokens {
            self.engram.rows_for(*t)?;
        }
        Ok(())
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Load a snapshot written by `V41PrefillSnapshot::save`, checked against
    /// this session's export shape.
    pub fn load_snapshot(&self, path: &Path) -> Result<V41PrefillSnapshot> {
        V41PrefillSnapshot::load(path, &self.runner.shape)
    }

    /// Positions consumed so far, which is also the next position's index.
    pub fn position(&self) -> u32 {
        self.pos
    }
}

/// Does this filename name one shard of a split export?
fn is_split_name(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.contains("-of-"))
}

/// The lowest-numbered `.gguf` in a directory, which is the shard the set is
/// opened from.
fn first_shard_in(dir: &Path) -> Result<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    v.sort();
    v.into_iter()
        .next()
        .with_context(|| format!("no .gguf in {}", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shard_name_is_recognised_without_touching_the_disk() {
        assert!(is_split_name(Path::new("/m/X-UD-IQ1_S-00001-of-00005.gguf")));
        assert!(is_split_name(Path::new("/m/X-UD-IQ1_S-00004-of-00005.gguf")));
        // A single-file export must NOT be read as a shard set: `ShardedGguf`
        // would discover one shard and the engram would then be looked for as a
        // concatenated table it does not have.
        assert!(!is_split_name(Path::new("/m/DeepSeek-V4.1-Flash-Q2.gguf")));
        assert!(!is_split_name(Path::new("/m/X-IQ2_XXS-Q2_K-imatrix.gguf")));
    }

    #[test]
    fn a_directory_resolves_to_its_lowest_numbered_shard() {
        // The set is opened from ONE shard and discovers its siblings from that
        // name, and only the first shard carries the metadata — the others hold
        // split keys. Picking any other one therefore yields a set whose shape
        // and engram addressing cannot be read, so the ordering here is load
        // bearing rather than cosmetic.
        let dir = std::env::temp_dir().join(format!("v41-shard-pick-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        for n in ["00003", "00001", "00002"] {
            std::fs::write(dir.join(format!("M-UD-IQ1_S-{n}-of-00003.gguf")), b"").expect("write");
        }
        // Non-GGUF siblings are ignored: a published shard set ships a README
        // and a licence beside the weights.
        std::fs::write(dir.join("README.md"), b"").expect("write");
        let picked = first_shard_in(&dir).expect("a shard");
        assert_eq!(
            picked.file_name().and_then(|s| s.to_str()),
            Some("M-UD-IQ1_S-00001-of-00003.gguf"),
            "resolved {picked:?}, which is not the metadata shard"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_empty_directory_says_so_rather_than_panicking() {
        let dir = std::env::temp_dir().join(format!("v41-shard-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let e = first_shard_in(&dir).expect_err("an empty directory has no shard");
        assert!(
            e.to_string().contains("no .gguf"),
            "the error should name what was missing, got: {e}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
