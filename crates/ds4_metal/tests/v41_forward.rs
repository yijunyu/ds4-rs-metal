//! A whole V4.1 decode token: all forty layers, embedding to logits.
//!
//! Every other gate drives one stage or one layer from checked-in inputs. This
//! one walks the graph — `ds41_graph_step`'s own order — and compares the
//! fixture's `residual` row after each layer, so a divergence names a layer
//! instead of a logit hash. It ends on the per-position logit fingerprint the
//! untapped reference dump recorded, which nothing has compared until now.
//!
//! **Two positions, and position 0 alone is less of a special case than it
//! sounds.** `ds4_layer_compress_ratio` is 0 for layers 0-1, 2 for
//! 2-19 and 1 for 20+, and `n_comp` is `(pos + 1) / ratio`. So at position 0
//! layers 2-19 have no compressed rows at all, while layers 20+ have ONE: the
//! publish completes at layer 20 (`(0 + 1) % 1 == 0`), the indexer scores and
//! picks at every index-source layer from 20 on, and layers 20-39 attend over
//! one raw key plus one compressed one. Both halves of the attention are
//! therefore exercised in a single token.
//!
//! Position 1 then exercises what a single token cannot: the ring takes a
//! second slot, the ratio-2 layers publish their first compressed row (so
//! owners 0, 1 and 2 gain a row where position 0 left them empty), owner 3
//! reaches two rows, and `pool2` reads the pair half the even position stored.
//! The caches are asserted to have grown, or the second position would have
//! re-run the first's state and proved nothing about carrying it.
//!
//! What neither position reaches is the ring WRAP or `n_comp` above 2;
//! `v41_long_context` covers those against their own longer runs.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_metal::v41_bridge::{BridgeCost, V41Bridge};
use ds4_metal::v41_gpu::{self, V41Shape, V41Source};
use ds4_metal::v41_step::{
    self, compress_ratio, engram_layer, index_source, kv_source, Stage, StepTap, V41State,
    N_LAYER,
};

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");
const POSITIONS: &str = include_str!("v41_ref/france_meander_positions.tsv");

/// Pull one `(count, hash)` row out of the reference's stage dump.
fn stage_row(pos: u32, layer: u32, stage: &str) -> Option<(u32, u64)> {
    STAGES.lines().find_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || f[2] != stage {
            return None;
        }
        if f[0].parse::<u32>().ok()? != pos || f[1].parse::<u32>().ok()? != layer {
            return None;
        }
        Some((f[3].parse().ok()?, u64::from_str_radix(f[4], 16).ok()?))
    })
}

fn hash(v: &[f32]) -> u64 {
    v41_gpu::fnv1a64(unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
    })
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The structural facts the walk depends on, taken from the fixture rather than
/// assumed: a wrong predicate would otherwise show up as a mysterious
/// divergence twenty layers in.
///
/// The predicates now live in `v41_step` beside the walk that reads them, so
/// this checks the LIBRARY's copy rather than a second one in this file.
#[test]
fn the_layer_structure_matches_the_fixture() {
    for il in 0..N_LAYER {
        let ratio = compress_ratio(il);
        let want_ratio = if il < 2 { 0 } else if il < 20 { 2 } else { 1 };
        assert_eq!(ratio, want_ratio, "layer {il}'s compress ratio");
        if kv_source(il) {
            assert!(ratio != 0, "layer {il} publishes but has ratio 0");
        }
        if engram_layer(il) {
            assert!(
                stage_row(0, il, "engram_residual").is_some(),
                "layer {il} is an engram layer but the fixture has no engram_residual row"
            );
        } else {
            assert!(
                stage_row(0, il, "engram_residual").is_none(),
                "layer {il} is not an engram layer but the fixture has an engram_residual row"
            );
        }
        if index_source(il) {
            assert!(
                stage_row(1, il, "index_scores").is_some(),
                "layer {il} is an index source but the fixture has no index_scores row at pos 1"
            );
        }
    }
    // And every layer has a residual row to bisect against.
    for il in 0..N_LAYER {
        assert!(stage_row(0, il, "residual").is_some(), "layer {il} has no residual row");
    }
}

/// Every per-stage assertion the walk used to carry inline, as a tap.
///
/// This is the whole reason `decode_step` reports stages instead of just
/// returning logits: a divergence names a layer and a stage, which is what made
/// this gate worth having. Moving the walk into the library had to keep that.
struct FixtureTap {
    stages_seen: usize,
}

impl StepTap for FixtureTap {
    fn see(&mut self, pos: u32, layer: u32, stage: Stage, v: &[f32]) -> anyhow::Result<()> {
        self.stages_seen += 1;
        let check = |name: &str| {
            let (n, h) = stage_row(pos, layer, name)
                .unwrap_or_else(|| panic!("no {name} row at position {pos} layer {layer}"));
            assert_eq!(
                v.len() as u32, n,
                "position {pos} layer {layer}: {name} is {} values, his is {n}",
                v.len()
            );
            assert_eq!(
                hash(v), h,
                "position {pos} layer {layer}: {name} differs: ours {:016x}, his {h:016x}",
                hash(v)
            );
        };
        // The reference's dump carries 48 stage names and the old walk compared
        // SIX of them, so a divergence anywhere in attention surfaced at `block`
        // and anywhere in the MoE at `residual`. Now that the walk reports
        // stages, the extra rows are free; these nine have names that map to one
        // local each without ambiguity.
        //
        // The six originals are verified -- they are what this gate always
        // checked. The nine new mappings are inferred from the dump's names and
        // are NOT verified here, because this gate's model is not on this
        // machine. A wrong mapping fails naming its own stage, which is why
        // adding them is safe: the failure is self-diagnosing rather than subtle.
        match stage {
            Stage::Embed => check("embed"),
            Stage::EngramResidual => check("engram_residual"),
            Stage::AttnNorm => check("attn_norm"),
            Stage::IndexScores => check("index_scores"),
            Stage::Block => check("block"),
            Stage::Residual => check("residual"),
            Stage::AttnSplit => check("hc_attn_split"),
            Stage::AttnQr => check("attn_qr"),
            Stage::AttnLow => check("attn_low"),
            Stage::AfterAttn => check("after_attn"),
            Stage::FfnSplit => check("hc_ffn_split"),
            Stage::FfnNorm => check("ffn_norm"),
            Stage::RouteLogits => check("moe_route_logits"),
            Stage::MoeShared => check("moe_shared"),
            Stage::MoeRouted => check("moe_routed"),
            Stage::MoeBlock => check("moe_block"),
            Stage::Pre => check("pre"),
            // The logits are checked by the caller, against the position table.
            Stage::Logits => {}
        }
        Ok(())
    }
}

#[test]
fn two_positions_reproduce_his_logits_through_all_forty_layers() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP two_positions_reproduce_his_logits...: no GGUF.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    // Make the weights RESIDENT: a slice inside this mapping is bound no-copy
    // instead of uploaded, which is the difference between sending the whole
    // non-routed weight set to the GPU every token and sending it never.
    //
    // The mapping is declared BEFORE the bridge, and that order is the whole
    // safety argument: `register_model` keeps a raw (pointer, length) and
    // `weight_buffer` caches no-copy windows into it for the bridge's lifetime,
    // so the bridge has to be destroyed first. Rust drops in reverse
    // declaration order, so the previous arrangement -- bridge first, mapping
    // second -- had it backwards while its SAFETY note claimed the mapping
    // "outlives bridge".
    let src_map = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src_map.as_slice();
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP two_positions_reproduce_his_logits...: no device.");
        return;
    };
    // SAFETY: `bridge` is declared after `src_map`, so it drops first.
    unsafe { bridge.register_model(bytes) };
    let source = V41Source::Single { g: &g, bytes };

    const POSITIONS_RUN: usize = 2;
    let tokens: Vec<i32> = include_str!("v41_ref/france_meander_tokens.txt")
        .lines()
        .take(POSITIONS_RUN)
        .map(|l| l.trim().parse().expect("a token"))
        .collect();
    assert_eq!(tokens.len(), POSITIONS_RUN);

    // The reader owns the layout, both layers' descriptors and the rolling
    // history, and the step asks it for one position's rows. This used to be a
    // batch `hash` over both tokens built up front, for the reason the reader
    // now encapsulates: the history advances per token, so a second call with a
    // reset history would give position 1 the wrong rows.
    let mut engram = ds4_engine::engram::EngramReader::open_single(&g, &path)
        .expect("the engram reader over this export");

    let mut state = V41State::new(&shape);
    let mut pre: Vec<f32> = Vec::new();
    let mut tap = FixtureTap { stages_seen: 0 };
    let mut cost_per_token: Vec<(BridgeCost, std::time::Duration)> = Vec::new();

    for pos in 0..POSITIONS_RUN as u32 {
        bridge.reset_cost();
        let started = std::time::Instant::now();
        let (out, report) = v41_step::decode_step(
            &bridge,
            &source,
            &shape,
            &mut state,
            0,
            pos,
            tokens[pos as usize],
            &mut engram,
            &mut pre,
            &mut tap,
            true,
        )
        .expect("the decode step");

        // This export is Q8_0 on both, so the extraction must still be taking
        // the fused paths. If it silently fell through to the plain matvecs the
        // hashes above would already have failed -- but saying which path ran
        // turns that from an inference into a check.
        assert!(report.fused_attn_output, "the fused Q8_0 attention output did not run");

        let want = POSITIONS.lines().nth(pos as usize).expect("a position row");
        let f: Vec<&str> = want.split('\t').collect();
        let want_hash = u64::from_str_radix(f[4], 16).expect("logit hash");
        let want_argmax: u32 = f[2].parse().expect("argmax");
        let want_max: f32 = f[3].parse().expect("max logit");

        let argmax = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(
            argmax, want_argmax,
            "position {pos}: the argmax is {argmax}, his is {want_argmax}"
        );
        assert!(
            (out[argmax as usize] - want_max).abs() < 1e-4,
            "position {pos}: the top logit is {}, his is {want_max}",
            out[argmax as usize]
        );
        assert_eq!(
            hash(&out),
            want_hash,
            "position {pos}: the logits differ: ours {:016x}, his {want_hash:016x}. Every \
             layer's residual matched, so the suspect is ds41_graph_logits itself -- the \
             final weighted sum, the output norm, or the head, which \
             `ds41_output_projection` deliberately does NOT round to BF16.",
            hash(&out)
        );
        eprintln!(
            "position {pos} through all {N_LAYER} layers: logits {:016x}, argmax {argmax}, top {}",
            hash(&out),
            out[argmax as usize]
        );
        cost_per_token.push((bridge.cost(), started.elapsed()));
    }

    // The tap must have seen the walk, or every assertion above was vacuous:
    // two positions of forty layers is 2 x (40 attn_norm + 40 block + 40
    // residual + 1 embed + 1 logits) plus the engram and index rows.
    assert!(
        tap.stages_seen > 2 * 3 * N_LAYER as usize,
        "the tap saw only {} stages, which cannot be two whole positions",
        tap.stages_seen
    );

    // The caches must have GROWN across the two positions, or the second one
    // re-ran the first's state and proved nothing about carrying it.
    assert_eq!(
        state.index_rows(3, shape.n_indexer_head_dim),
        2,
        "owner 3's index cache does not hold two compressed rows after two positions"
    );
    assert_eq!(
        state.compressed_rows(0, shape.head_dim),
        1,
        "owner 0 (layers 2-7, compress ratio 2) should publish its first row at position 1"
    );
    for o in 0..4 {
        assert!(
            state.compressed_rows(o, shape.head_dim) > 0,
            "owner {o} published nothing in two positions"
        );
    }

    // What this structure costs, reported rather than claimed.
    //
    // This is NOT a decode rate and must not be quoted as one. Every stage here
    // commits its own command buffer, blocks until the GPU drains it, reads the
    // result back to host memory and re-uploads it as the next stage's input.
    // The elapsed time is dominated by that, not by the arithmetic.
    for (pos, (cost, elapsed)) in cost_per_token.iter().enumerate() {
        eprintln!(
            "position {pos} plumbing: {} command buffers, {:.2} GiB uploaded, {:.2} s wall \
             ({:.1} ms a command buffer)",
            cost.command_buffers,
            cost.bytes_up as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() * 1000.0 / cost.command_buffers as f64
        );
    }
    {
        let c = cost_per_token[0].0;
        let mut sites: Vec<(&str, u64)> =
            c.by_site.iter().copied().filter(|(_, n)| *n > 0).collect();
        sites.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let total: u64 = sites.iter().map(|(_, n)| n).sum();
        assert_eq!(
            total,
            c.command_buffers + c.host_charges,
            "the attribution does not sum to the total (cbs + host charges)"
        );
        eprintln!("command buffers a token, by site ({total} total):");
        for (site, n) in &sites {
            eprintln!(
                "  {site:14} {n:5}  {:5.1}%  ({:.0} a layer)",
                100.0 * *n as f64 / total as f64,
                *n as f64 / N_LAYER as f64
            );
        }
    }

    // Both of these used to be PERFORMANCE PROXIES standing in for "the whole
    // walk ran", and both had drifted into being wrong in opposite directions:
    //
    //   * `command_buffers > N_LAYER * 10` asserted the walk was INEFFICIENT.
    //     It was a lower bound on exactly the quantity a plumbing campaign
    //     exists to reduce -- the IQ1_S walk is now 308 buffers for 40 layers,
    //     7.7 each, so this guard fails on the BETTER path and passed here only
    //     because the Q2 export routes through different kernels.
    //   * `bytes_up < 1 << 28` asserted no weight is copied per token. The
    //     routed MoE now stages six experts into an allocated slab on purpose:
    //     1.80 GB a token, adopted after this assertion was written because a
    //     no-copy window over the scattered pool measured 3.46x slower.
    //     2,442,634,164 bytes is the engine working as designed.
    //
    // What they were both reaching for is structural, so it is asserted
    // structurally. Every stage the fixture holds for this position was
    // compared by `see` above -- it panics on a missing row and on a hash or
    // length mismatch -- so the count of stages seen is the thing that says the
    // walk was whole, and it cannot drift when the engine gets faster or
    // chooses to copy something.
    let fixture_rows = STAGES
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter(|l| {
            l.split('\t').next().and_then(|p| p.parse::<u32>().ok()).is_some_and(|p| p < 2)
        })
        .count();
    // REPORTED, not asserted as equality -- that was wrong and said so on its
    // first run: the fixture holds 2890 rows for these two positions and our tap
    // emits 1141, because his dump records stages our walk has no counterpart
    // for. The gap is a COVERAGE fact, not a defect, and an equality assertion
    // turns it into a permanent false alarm. What the walk being WHOLE needs is
    // already asserted above (`stages_seen > 2 * 3 * N_LAYER`), and every stage
    // the tap does emit is hash-compared by `see`, which panics on a missing
    // fixture row as well as on a mismatch. So this prints the ratio, which is
    // the number a future session would want and cannot get from a green tick.
    eprintln!(
        "fixture coverage: {} of {fixture_rows} recorded rows checked ({:.0}%) over two \
         positions and {N_LAYER} layers",
        tap.stages_seen,
        100.0 * tap.stages_seen as f64 / fixture_rows as f64
    );
    // And the cost is REPORTED, not gated: it is a measurement, and this suite
    // is a correctness gate.
    let first = cost_per_token[0].0;
    eprintln!(
        "position 0 cost: {} command buffers, {:.2} GiB uploaded",
        first.command_buffers,
        first.bytes_up as f64 / (1024.0 * 1024.0 * 1024.0)
    );
}
