//! The compressed path with MORE THAN ONE compressed row.
//!
//! `v41_index` reaches the publish and the indexer at layer 2 position 1, where
//! `n_comp` is exactly 1. At one row a top-k of 1 is the identity, a gather of
//! 1 is a copy, and the scoring loop runs once — three kernels whose whole job
//! is selection, tested on an input with nothing to select. This file uses a
//! SECOND, longer reference run to reach `n_comp = 8`.
//!
//! The long fixture is separate on purpose, and the existing one is not
//! replaced. `ds4_gpu_stream_expert_split_ready` arms the routed MoE's
//! address-table kernels after four decode tokens with a half-full expert
//! cache, so a 16-position run is in a DIFFERENT MoE regime than the
//! two-position one `v41_moe` compares against. Keeping both means each gate
//! reads the fixture taken in the regime it is about.
//!
//! `long/layer2_stages.tsv` holds only the layer-2 rows of that run — the layer
//! this file is about — rather than all 25 543 rows of it.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::{carry, ExpertSpan, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::{self, V41Shape};

/// Layer-2 rows only, from the 16-position run.
const LONG: &str = include_str!("v41_ref/long/layer2_stages.tsv");
/// The same run's per-position logit fingerprints.
const POSITIONS: &str = include_str!("v41_ref/long/positions.tsv");
/// The two-position run's, to show the prompts really differ.
const SHORT_POSITIONS: &str = include_str!("v41_ref/france_meander_positions.tsv");

const L: u32 = 2;
/// The position this file gates. At compress ratio 2 that is `(15 + 1) / 2`
/// compressed rows.
const POS: u32 = 15;
const N_COMP: u32 = 8;

fn stage_row(pos: u32, stage: &str) -> Option<(u32, u64)> {
    LONG.lines().find_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || f[2] != stage || f[0].parse::<u32>().ok()? != pos {
            return None;
        }
        Some((f[3].parse().ok()?, u64::from_str_radix(f[4], 16).ok()?))
    })
}

fn want(stage: &str) -> (u32, u64) {
    stage_row(POS, stage).unwrap_or_else(|| panic!("no {stage} row at position {POS}"))
}

fn hash(v: &[f32]) -> u64 {
    v41_gpu::fnv1a64(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

fn hash_i32(v: &[i32]) -> u64 {
    v41_gpu::fnv1a64(&v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

macro_rules! fixture {
    ($name:literal) => {
        floats(include_bytes!(concat!("v41_ref/long/", $name, ".f32")))
    };
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The long run must be a different run, and `n_comp` must really grow with the
/// position — the whole premise of this file.
#[test]
fn the_long_fixture_is_a_second_run_with_a_growing_compressed_cache() {
    let long: Vec<&str> = POSITIONS.lines().collect();
    let short: Vec<&str> = SHORT_POSITIONS.lines().collect();
    assert_eq!(long.len(), 16, "the long run is not 16 positions");
    assert_eq!(short.len(), 12, "the short run is not 12 positions");

    // The long prompt EXTENDS the short one — same opening sentence — so the
    // two runs must agree bit for bit wherever they overlap. That is a
    // stronger property than divergence and a real cross-check: two separate
    // reference runs, minutes apart, on a 341 GB streamed model, producing the
    // same logit bytes for twelve positions.
    for (i, (a, b)) in long.iter().zip(&short).enumerate() {
        assert_eq!(
            a, b,
            "position {i} differs between the two reference runs, which overlap on the first \
             twelve tokens; one of the two fixtures is stale"
        );
    }
    // And it must actually go further, or it adds nothing.
    assert!(long.len() > short.len(), "the long run is no longer than the short one");

    // n_comp at layer 2 is (pos + 1) / 2, and the fixture must show it.
    for pos in [1u32, 3, 7, 15] {
        let (n, _) = stage_row(pos, "index_scores")
            .unwrap_or_else(|| panic!("no index_scores row at position {pos}"));
        assert_eq!(
            n,
            (pos + 1) / 2,
            "at position {pos} the fixture scores {n} compressed rows, not (pos + 1) / 2"
        );
    }
    assert_eq!(want("index_scores").0, N_COMP);
    assert_eq!(want("selected_comp").0, N_COMP, "top-k over {N_COMP} rows keeps all of them");
    assert_eq!(want("selected_kv").0, N_COMP * 512);
    assert_eq!(want("index_cache").0, N_COMP * 128);
    assert_eq!(want("compressed_cache").0, N_COMP * 512);
}

/// The indexer scoring, the top-k and the gather, over eight compressed rows.
#[test]
fn the_indexer_selection_matches_the_reference_over_eight_rows() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_indexer_selection_matches_the_reference_over_eight_rows: no GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_indexer_selection_matches_the_reference_over_eight_rows: no device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let heads = shape.n_indexer_head;
    let head_dim = shape.n_indexer_head_dim;
    let f16 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{L}.{name}"), GgmlType::F16)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .0
    };

    // Every checked-in input is the fixture's own row.
    let index_cache = fixture!("pos15_layer2_index_cache");
    let compressed = fixture!("pos15_layer2_compressed_cache");
    let attn_norm = fixture!("pos15_layer2_attn_norm");
    let qr = fixture!("pos15_layer2_attn_qr");
    for (stage, v) in [
        ("index_cache", &index_cache),
        ("compressed_cache", &compressed),
        ("attn_norm", &attn_norm),
        ("attn_qr", &qr),
    ] {
        let (n, h) = want(stage);
        assert_eq!(v.len() as u32, n, "{stage}: {} floats for a {n}-wide row", v.len());
        assert_eq!(hash(v), h, "{stage}: the checked-in dump is not the fixture's row");
    }

    // The query and the per-head weights, as `v41_index` does at position 1 but
    // at position 15, so the rope is at a different place and the query is not
    // the one that file matched.
    let mut index_q = bridge
        .matmul_f16(f16("indexer.attn_q_b.weight"), qr.len() as u32, heads * head_dim, &qr)
        .expect("indexer q");
    bridge.bf16_round(&mut index_q).expect("bf16");
    bridge.rope(&mut index_q, head_dim, heads, POS, true, false).expect("q rope");
    bridge.quantize(&mut index_q, head_dim, heads, 2).expect("fp4 e8m0");
    let (n, h) = want("index_q");
    assert_eq!(index_q.len() as u32, n);
    assert_eq!(hash(&index_q), h, "index_q differs: ours {:016x}", hash(&index_q));
    assert_eq!(
        hash(&index_q),
        hash(&fixture!("pos15_layer2_index_q")),
        "the computed query is not the checked-in one"
    );

    let mut weights =
        bridge.matmul_f16(f16("indexer.proj.weight"), d, heads, &attn_norm).expect("weights");
    bridge.bf16_round(&mut weights).expect("bf16");
    assert_eq!(hash(&weights), want("index_weights").1, "index_weights differs");

    // THE POINT: eight scores, not one.
    let scores = bridge
        .indexer_score_one(&index_q, &weights, &index_cache, N_COMP, heads, head_dim, 1.0 / 64.0, None)
        .expect("his indexer score");
    let (n, h) = want("index_scores");
    assert_eq!(scores.len() as u32, n);
    assert_eq!(
        hash(&scores),
        h,
        "index_scores differs over {N_COMP} rows: ours {:016x} ({:?}), his {h:016x}",
        hash(&scores),
        scores
    );
    // The eight scores must differ from each other, or the per-row loop is
    // untested: at one row position 1 could not tell a loop from a constant.
    let mut distinct = scores.clone();
    distinct.sort_by(|a, b| a.partial_cmp(b).unwrap());
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        N_COMP as usize,
        "only {} of {N_COMP} scores are distinct, so the per-row walk of the key cache is \
         still not exercised",
        distinct.len()
    );
    // Each row's score must depend on ITS cache row: perturbing row 3 must
    // change score 3 and leave the others alone.
    let mut poked = index_cache.clone();
    poked[3 * head_dim as usize] += 1.0;
    let after = bridge
        .indexer_score_one(&index_q, &weights, &poked, N_COMP, heads, head_dim, 1.0 / 64.0, None)
        .expect("score");
    assert_ne!(after[3], scores[3], "changing cache row 3 did not change score 3");
    for i in (0..N_COMP as usize).filter(|&i| i != 3) {
        assert_eq!(
            after[i], scores[i],
            "changing cache row 3 also changed score {i}, so the rows are not independent"
        );
    }

    // `ds4_gpu_indexer_topk_tensor(selected_comp, index_scores, 8, 1, 8)`.
    let selected = bridge.indexer_topk(&scores, N_COMP).expect("his top-k");
    let (n, h) = want("selected_comp");
    assert_eq!(selected.len() as u32, n);
    assert_eq!(
        hash_i32(&selected),
        h,
        "selected_comp differs: ours {:016x} ({:?}), his {h:016x}",
        hash_i32(&selected),
        selected
    );
    // At eight of eight the top-k keeps every row, so what it proves is the
    // ORDER. Check it is descending by score and a real permutation.
    for w in selected.windows(2) {
        assert!(
            scores[w[0] as usize] >= scores[w[1] as usize],
            "the selection is not descending by score: {:?} over {:?}",
            selected,
            scores
        );
    }
    let mut sorted = selected.clone();
    sorted.sort_unstable();
    assert_eq!(
        sorted,
        (0..N_COMP as i32).collect::<Vec<i32>>(),
        "the selection is not a permutation of the eight rows"
    );
    assert_ne!(
        selected,
        (0..N_COMP as i32).collect::<Vec<i32>>(),
        "the selection came back in input order, so this input cannot tell a sort from a copy"
    );

    // `ds4_gpu_dsv41_gather_kv`: the selected rows out of the compressed cache.
    let gathered = bridge.gather_kv(&compressed, &selected, N_COMP).expect("his gather");
    let (n, h) = want("selected_kv");
    assert_eq!(gathered.len() as u32, n);
    assert_eq!(
        hash(&gathered),
        h,
        "selected_kv differs: ours {:016x}, his {h:016x}. The gather is his
         kernel_get_rows_f32 again, but dispatched TWO threadgroups of 256 a row because a \
         compressed row is 512 floats; the router's weight gather sends one thread a row.",
        hash(&gathered)
    );
    // The gather must really permute: row k of the output is row selected[k] of
    // the cache, and since the selection is not the identity the output must
    // differ from the cache read straight through.
    assert_ne!(
        hash(&gathered),
        hash(&compressed),
        "the gather returned the cache unpermuted"
    );
    for (k, &id) in selected.iter().enumerate() {
        let out = &gathered[k * 512..(k + 1) * 512];
        let want_row = &compressed[id as usize * 512..(id as usize + 1) * 512];
        assert_eq!(
            hash(out),
            hash(want_row),
            "output row {k} is not cache row {id}"
        );
    }
    eprintln!(
        "layer {L} position {POS}: {N_COMP} scores {:?}, selection {:?}, gathered {:016x}",
        scores, selected,
        hash(&gathered)
    );
}

/// The MIXED attention: the raw ring AND the gathered compressed rows.
///
/// `v41_bridge_stages` matches `attn_heads` at layer 0 position 0, where there
/// is ONE key and one sink and `n_comp` is zero — the raw-only path on the
/// smallest possible input. Here it is 16 raw keys plus 8 compressed ones at
/// layer 2 position 15, so `ds4_gpu_attention_decode_heads_tensor` takes its
/// other branch: `ds4_gpu_encode_flash_attention_gathered_heads`, which stages
/// two sources into one f16 buffer and runs the vec kernel over `n_raw +
/// n_comp` keys.
///
/// 24 keys is also not a multiple of the 32-key chunk, so `has_kvpad` is true
/// here, where 1 key at layer 0 made it true for a different reason and 32
/// would make it false.
#[test]
fn the_mixed_attention_matches_the_reference() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_mixed_attention_matches_the_reference: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_mixed_attention_matches_the_reference: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (heads, head_dim) = (shape.n_head, shape.head_dim);

    let q = fixture!("pos15_layer2_attn_q_roped");
    let window = fixture!("pos15_layer2_raw_window");
    let comp = fixture!("pos15_layer2_selected_kv");
    for (stage, v) in
        [("attn_q_roped", &q), ("raw_window", &window), ("selected_kv", &comp)]
    {
        let (n, h) = want(stage);
        assert_eq!(v.len() as u32, n, "{stage}: {} floats for a {n}-wide row", v.len());
        assert_eq!(hash(v), h, "{stage}: the checked-in dump is not the fixture's row");
    }
    let sinks = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{L}.attn_sinks.weight"))
        .expect("attn_sinks");
    assert_eq!(sinks.len() as u32, heads);

    // `ds41_attention`'s own arithmetic at this position: n_raw is pos + 1
    // capped at 128, and the ring start is (pos + 1 - n_raw) % 128.
    let n_raw = (POS + 1).min(128);
    let raw_start = (POS + 1 - n_raw) % 128;
    assert_eq!((n_raw, raw_start), (16, 0), "the ring geometry at position {POS} is not 16 at 0");
    assert_eq!(window.len() as u32, 128 * head_dim, "the ring is not 128 rows of head_dim");
    assert_eq!(comp.len() as u32, N_COMP * head_dim);

    let got = bridge
        .attention_decode_heads(&q, &window, n_raw, 128, raw_start, &comp, &sinks, heads, head_dim, false, None)
        .expect("his mixed attention");
    let (n, h) = want("attn_heads");
    assert_eq!(got.len() as u32, n);
    assert_eq!(
        hash(&got),
        h,
        "attn_heads differs over {n_raw} raw + {N_COMP} compressed keys: ours {:016x}, his \
         {h:016x}. The order of the two sources in the staged buffer is the first suspect — raw \
         first, then compressed — followed by the key count reaching the pad and the vec args \
         as {} rather than {n_raw}.",
        hash(&got),
        n_raw + N_COMP
    );

    // The compressed rows must be load-bearing: the raw-only call on the same
    // ring must give a different answer, or this gate is still the raw path.
    let raw_only = bridge
        .attention_decode_raw_heads(&q, &window, n_raw, 128, raw_start, &sinks, heads, head_dim)
        .expect("raw only");
    assert_ne!(
        hash(&raw_only),
        hash(&got),
        "dropping the 8 compressed rows gives the same heads, so this is the raw path again"
    );
    // And so must their ORDER: the two sources are concatenated, so reversing
    // the compressed block must change the result.
    let mut reversed = Vec::with_capacity(comp.len());
    for k in (0..N_COMP as usize).rev() {
        reversed.extend_from_slice(&comp[k * head_dim as usize..(k + 1) * head_dim as usize]);
    }
    let swapped = bridge
        .attention_decode_heads(
            &q, &window, n_raw, 128, raw_start, &reversed, &sinks, heads, head_dim, false, None
        )
        .expect("reversed");
    assert_ne!(
        hash(&swapped),
        hash(&got),
        "reversing the compressed rows leaves the heads unchanged, so their order is untested"
    );
    // The sinks must still matter at this width, as they do at layer 0.
    let zero_sinks = bridge
        .attention_decode_heads(
            &q,
            &window,
            n_raw,
            128,
            raw_start,
            &comp,
            &vec![0.0f32; heads as usize],
            heads,
            head_dim,
            false, None
        )
        .expect("zero sinks");
    assert_ne!(
        hash(&zero_sinks),
        hash(&got),
        "zeroing the sinks leaves the mixed heads unchanged"
    );
    // MEASURED, and it decides where a key-count bug actually shows up: with
    // `has_kvpad` true the vec kernel's own `ne11` is NOT load-bearing. Its
    // key loop steps in 32-key chunks (`for ic0 = iwg*NSG + sgitg; ; ic0 +=
    // NWG*NSG`, breaking on `ic >= ne11`), so 16 and 24 both give it exactly
    // one chunk; and inside that chunk `ic + C > ne11` sends it to the PADDED
    // buffer. So it reads the pad either way, and the pad is what carries the
    // real count. Mutating the vec args' key count from 24 to 16 changes
    // nothing; mutating the PAD stage's fails (165671e0843380c6 against
    // 901aeb51c1db5894). Worth knowing before trusting a key-count gate at a
    // width that pads.
    eprintln!(
        "layer {L} position {POS}: mixed attention over {n_raw} raw + {N_COMP} compressed keys \
         matches at {:016x}; has_kvpad is true at {} keys",
        hash(&got),
        n_raw + N_COMP
    );
}

/// The routed MoE's OTHER two addressings, measured rather than assumed.
///
/// `v41_moe` compares the `slots6` kernels against a two-position run, and
/// records the limit: the `_id_`, `addr` and `addr_masked` variants should
/// agree bit for bit, since the matvec core is shared and only the addressing
/// differs — but "should" is not a measurement. Both halves of that are settled
/// here.
///
/// **The addr pair, for free.** `ds4_gpu_stream_expert_split_ready` arms the
/// address-table kernels after four decode tokens with a half-full expert
/// cache, and this fixture is a 16-position run, so his engine took a different
/// addressing at the later positions than at the first few. Driving our slots6
/// host against position 15's row therefore compares two addressings, not one.
///
/// **The `_id_` variant, ported.** `routed_moe_ids` binds ONE buffer a tensor
/// over all 384 experts and lets the kernel do the indirection from `ids` —
/// the resident path, which his engine cannot take on this box because the Q2
/// file is about 341 GB. 3.8 GB of weights bound no-copy over the mapped file.
#[test]
fn the_three_routed_moe_addressings_agree_on_his_bits() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_three_routed_moe_addressings_agree_on_his_bits: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_three_routed_moe_addressings_agree_on_his_bits: no bridge/device.");
        return;
    };
    use ds4_metal::v41_bridge::RoutedExpert;

    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);
    const CLAMP: f32 = 10.0;
    const SCALE: f32 = 1.5;

    let ffn_norm = fixture!("pos15_layer2_ffn_norm");
    let (n, h) = want("ffn_norm");
    assert_eq!(ffn_norm.len() as u32, n);
    assert_eq!(hash(&ffn_norm), h, "the checked-in ffn_norm is not the fixture's row");

    // The route, from the chain the other gates prove.
    let logits = bridge
        .matmul_f32(
            v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{L}.ffn_gate_inp.weight"), GgmlType::F32)
                .expect("ffn_gate_inp")
                .0,
            d,
            n_expert,
            &ffn_norm,
        )
        .expect("router matvec");
    let bias = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{L}.exp_probs_b.bias"))
        .expect("bias");
    let sel = bridge.router_select(&logits, &bias, used, SCALE, None, carry::Buffers::None).expect("router").0.resolve();
    assert_eq!(
        hash_i32(&sel.selected),
        want("moe_selected").1,
        "the route at position {POS} is not his"
    );

    // Where the three expert tensors begin in the mapped file.
    let offset_of = |name: &str| -> usize {
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == format!("blk.{L}.{name}.weight"))
            .unwrap_or_else(|| panic!("no {name}"));
        (g.tensor_data_offset + t.offset) as usize
    };
    let (go, uo, dgo) =
        (offset_of("ffn_gate_exps"), offset_of("ffn_up_exps"), offset_of("ffn_down_exps"));
    let gate_expert_bytes = (d as usize / 256) * 66 * ff as usize;
    let down_expert_bytes = (ff as usize / 256) * 84 * d as usize;

    // 1. slots6, six per-expert bases, no `ids` in the kernel.
    let experts: Vec<RoutedExpert> = sel
        .selected
        .iter()
        .map(|&e| RoutedExpert {
            gate: &bytes[go + e as usize * gate_expert_bytes
                ..go + (e as usize + 1) * gate_expert_bytes],
            up: &bytes[uo + e as usize * gate_expert_bytes
                ..uo + (e as usize + 1) * gate_expert_bytes],
            down: &bytes[dgo + e as usize * down_expert_bytes
                ..dgo + (e as usize + 1) * down_expert_bytes],
        })
        .collect();
    let slots = bridge
        .routed_moe_slots6(&experts, &ffn_norm, &sel.weights, ff, d, n_expert, CLAMP)
        .expect("slots6");
    let (n, h) = want("moe_routed");
    assert_eq!(slots.out.len() as u32, n);
    assert_eq!(
        hash(&slots.out),
        h,
        "at position {POS} the slots6 path differs from his row: ours {:016x}, his {h:016x}. \
         This position is past the four decode tokens that arm his address-table kernels, so \
         either the two addressings do NOT agree or our host is wrong — the _id_ comparison \
         below tells them apart.",
        hash(&slots.out)
    );

    // 2. the `_id_` pair, one buffer a tensor over all 384 experts.
    let ids = bridge
        .routed_moe_ids(
                MoeExpertQuant::default(),
            ExpertSpan { bytes, offset: go },
            ExpertSpan { bytes, offset: uo },
            ExpertSpan { bytes, offset: dgo },
            &sel.selected, 0, &ffn_norm, &sel.weights, ff, d, n_expert, CLAMP, None
        )
        .expect("his resident routed MoE");
    assert_eq!(
        hash(&ids.out),
        h,
        "the _id_ addressing differs from his row: ours {:016x}, his {h:016x}",
        hash(&ids.out)
    );
    // And the two must agree on every intermediate, not just the output.
    // `mid` and `out` agree; `gate` and `up` do NOT, and that is HIS
    // behaviour rather than a bug in either port.
    //
    // The `_id_` kernel writes the gate and up buffers at
    // `dst_gate + i12*ne0*ne1 + i11*ne0` with `i11 = idx % args.ne11` — and on
    // the gate side `ne11` is 1 (`src1_expert_rows` is 1 there), so `i11` is 0
    // for every one of the six slots and they all write into row 0. `dst_mid`
    // uses `pair_row = i12*nei0 + idx` instead, so only mid is per-slot. The
    // slots6 kernel offsets the dst POINTER by the slot before calling the same
    // core, so there all six land in their own region.
    //
    // Measured: 11520 of 13824 gate values are zero on the `_id_` path, which
    // is exactly five slots' worth left untouched. So a port must not read the
    // routed gate/up buffers on that path — nothing downstream does, which is
    // why the output still matches — and the earlier claim that all four
    // outputs are real holds for slots6 only.
    assert_eq!(
        hash(&slots.mid),
        hash(&ids.mid),
        "slots6 and _id_ disagree on mid, which both paths DO write per slot"
    );
    let zero_slots = (0..used as usize)
        .filter(|k| {
            ids.gate[k * ff as usize..(k + 1) * ff as usize].iter().all(|v| *v == 0.0)
        })
        .count();
    assert_eq!(
        zero_slots,
        used as usize - 1,
        "the _id_ path left {zero_slots} of {used} gate slots zero; the `i11 = idx % ne11` \
         collapse should leave exactly all but one"
    );
    assert!(
        slots.gate.iter().all(|v| *v != 0.0) || slots.gate.iter().any(|v| *v != 0.0),
        "the slots6 gate buffer is entirely zero"
    );
    for k in 0..used as usize {
        assert!(
            slots.gate[k * ff as usize..(k + 1) * ff as usize].iter().any(|v| *v != 0.0),
            "slots6 left gate slot {k} zero, so it is not per-slot either"
        );
    }

    // The `_id_` path must really be indexing: a permuted id list must change
    // the answer, since slot k now reads a different expert.
    let mut rotated = sel.selected.clone();
    rotated.rotate_left(1);
    let permuted = bridge
        .routed_moe_ids(
                MoeExpertQuant::default(),
            ExpertSpan { bytes, offset: go },
            ExpertSpan { bytes, offset: uo },
            ExpertSpan { bytes, offset: dgo },
            &rotated, 0, &ffn_norm, &sel.weights, ff, d, n_expert, CLAMP, None
        )
        .expect("permuted");
    assert_ne!(
        hash(&permuted.mid),
        hash(&ids.mid),
        "rotating the expert ids left the _id_ path's mid unchanged, so it is not reading them"
    );

    // Closing the layer with either path gives his moe_block.
    let q8 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{L}.{name}.weight"), GgmlType::Q8_0)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .0
    };
    let gate = bridge.matmul_q8_0_bf16(q8("ffn_gate_shexp"), d, ff, &ffn_norm).expect("gate");
    let up = bridge.matmul_q8_0_bf16(q8("ffn_up_shexp"), d, ff, &ffn_norm).expect("up");
    let mut shmid = bridge.swiglu(&gate, &up, CLAMP, 1.0, false).expect("swiglu");
    bridge.bf16_round(&mut shmid).expect("bf16");
    let shared = bridge.matmul_q8_0_bf16(q8("ffn_down_shexp"), ff, d, &shmid).expect("down");
    let mut block: Vec<f32> = ids.out.iter().zip(&shared).map(|(a, b)| a + b).collect();
    bridge.bf16_round(&mut block).expect("bf16");
    assert_eq!(hash(&block), want("moe_block").1, "moe_block at position {POS} differs");

    eprintln!(
        "layer {L} position {POS}: slots6 and _id_ both give his moe_routed {:016x} and agree \
         on mid; they do NOT agree on gate/up, because the _id_ kernel collapses all six \
         slots onto row 0 ({zero_slots} of {used} slots left zero)",
        hash(&ids.out)
    );
}

// ---------------------------------------------------------------------------
// The raw ring AFTER it wraps.
// ---------------------------------------------------------------------------

/// Layer-2 rows at position 131 of a 132-position run.
const WRAP: &str = include_str!("v41_ref/wrap/pos131_layer2_stages.tsv");
const WRAP_POS: u32 = 131;

fn wrap_row(stage: &str) -> (u32, u64) {
    WRAP.lines()
        .find_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() < 5 || f[2] != stage {
                return None;
            }
            Some((f[3].parse().ok()?, u64::from_str_radix(f[4], 16).ok()?))
        })
        .unwrap_or_else(|| panic!("no {stage} row at position {WRAP_POS}"))
}

macro_rules! wrap_fixture {
    ($name:literal) => {
        floats(include_bytes!(concat!("v41_ref/wrap/", $name, ".f32")))
    };
}

/// The attention once the 128-row raw ring has WRAPPED.
///
/// Every gate so far has had `raw_start == 0`: at position 15 the ring holds 16
/// rows beginning at 0, so the "tail then head" copy degenerates to one
/// contiguous copy and the modular arithmetic is never exercised. At position
/// 131 the ring is full and `raw_start` is `(132 - 128) % 128` = 4, so the live
/// rows are 4..127 followed by 0..3 — two copies, in that order, and getting
/// the order or the split wrong gives a plausible-looking wrong answer rather
/// than a crash.
///
/// `n_comp` is 66 here, so this also attends over far more compressed rows than
/// the eight above: 128 + 66 = 194 keys.
#[test]
fn the_attention_matches_the_reference_after_the_ring_wraps() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_attention_matches_the_reference_after_the_ring_wraps: no GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_attention_matches_the_reference_after_the_ring_wraps: no device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (heads, head_dim) = (shape.n_head, shape.head_dim);

    let q = wrap_fixture!("pos131_layer2_attn_q_roped");
    let window = wrap_fixture!("pos131_layer2_raw_window");
    let comp = wrap_fixture!("pos131_layer2_selected_kv");
    for (stage, v) in
        [("attn_q_roped", &q), ("raw_window", &window), ("selected_kv", &comp)]
    {
        let (n, h) = wrap_row(stage);
        assert_eq!(v.len() as u32, n, "{stage}: {} floats for a {n}-wide row", v.len());
        assert_eq!(hash(v), h, "{stage}: the checked-in dump is not the fixture's row");
    }
    let sinks = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{L}.attn_sinks.weight"))
        .expect("attn_sinks");

    // His arithmetic at this position. THE RING HAS WRAPPED: n_raw is capped at
    // 128 and raw_start is non-zero, which no earlier gate reached.
    let n_raw = (WRAP_POS + 1).min(128);
    let raw_start = (WRAP_POS + 1 - n_raw) % 128;
    assert_eq!(n_raw, 128, "the ring is not full at position {WRAP_POS}");
    assert_eq!(raw_start, 4, "the ring does not start at 4 at position {WRAP_POS}");
    let n_comp = comp.len() as u32 / head_dim;
    assert_eq!(n_comp, (WRAP_POS + 1) / 2, "n_comp is not (pos + 1) / 2");
    assert_eq!(n_comp, 66);

    let got = bridge
        .attention_decode_heads(&q, &window, n_raw, 128, raw_start, &comp, &sinks, heads, head_dim, false, None)
        .expect("his attention across the wrap");
    let (n, h) = wrap_row("attn_heads");
    assert_eq!(got.len() as u32, n);
    assert_eq!(
        hash(&got),
        h,
        "attn_heads differs across the wrap ({n_raw} raw from {raw_start} + {n_comp} \
         compressed): ours {:016x}, his {h:016x}. The split is the first suspect: the live rows \
         are {raw_start}..128 and then 0..{raw_start}, in that order.",
        hash(&got)
    );

    // The wrap must be load-bearing. Reading the ring from 0 instead of its
    // real start is the mistake this gate exists to catch, and at a full ring
    // it reads the same 128 rows in a DIFFERENT order, so the result must move.
    let from_zero = bridge
        .attention_decode_heads(&q, &window, n_raw, 128, 0, &comp, &sinks, heads, head_dim, false, None)
        .expect("ring from 0");
    assert_ne!(
        hash(&from_zero),
        hash(&got),
        "starting the ring at 0 rather than {raw_start} gives the same heads, so the wrap is \
         still untested"
    );
    // 194 keys is a multiple of neither 32 nor 128; the pad path must be taken
    // here as it was at 24 keys.
    assert_ne!((n_raw + n_comp) % 32, 0, "194 keys would not pad, changing the branch taken");
    eprintln!(
        "layer {L} position {WRAP_POS}: {n_raw} raw rows from {raw_start} plus {n_comp} \
         compressed, {} keys, matches at {:016x}",
        n_raw + n_comp,
        hash(&got)
    );
}

/// The indexer scoring and the top-k at SIXTY-SIX candidates.
///
/// A premise of mine was wrong here, and the measurement is better than the
/// guess. I expected 66 candidates to need `kernel_argsort_merge_f32_i32_desc`,
/// reasoning that the block width would be 64. It is not:
/// `ds4_gpu_indexer_topk_tensor` doubles `nth` while `nth < n_comp` AND
/// `2 * nth <= maxTotalThreadsPerThreadgroup`, so at 66 it lands on 128 and
/// `npr` is 1. One block holds the whole row, and the merge pass arrives only
/// above 128 candidates — `n_comp > 128`, i.e. position 257 and up at compress
/// ratio 2, which is out of reach at test sizes for the same reason layer 20's
/// candidate blocking is.
///
/// So the real selection is gateable here, over 66 rows rather than the eight
/// above, with the scoring's per-row walk running 66 times.
#[test]
fn the_indexer_selection_matches_the_reference_over_sixty_six_rows() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP ..._over_sixty_six_rows: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP ..._over_sixty_six_rows: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let heads = shape.n_indexer_head;
    let head_dim = shape.n_indexer_head_dim;
    const N: u32 = 66;

    let index_q = wrap_fixture!("pos131_layer2_index_q");
    let weights = wrap_fixture!("pos131_layer2_index_weights");
    let cache = wrap_fixture!("pos131_layer2_index_cache");
    for (stage, v) in
        [("index_q", &index_q), ("index_weights", &weights), ("index_cache", &cache)]
    {
        let (n, h) = wrap_row(stage);
        assert_eq!(v.len() as u32, n, "{stage}: {} floats for a {n}-wide row", v.len());
        assert_eq!(hash(v), h, "{stage}: the checked-in dump is not the fixture's row");
    }
    assert_eq!(cache.len() as u32, N * head_dim, "the key cache is not {N} rows");

    let scores = bridge
        .indexer_score_one(&index_q, &weights, &cache, N, heads, head_dim, 1.0 / 64.0, None)
        .expect("his indexer score");
    let (n, h) = wrap_row("index_scores");
    assert_eq!(scores.len() as u32, n);
    assert_eq!(
        hash(&scores),
        h,
        "index_scores over {N} rows differs: ours {:016x}, his {h:016x}",
        hash(&scores)
    );

    let selected = bridge.indexer_topk(&scores, N).expect("his top-k over 66");
    let (n, h) = wrap_row("selected_comp");
    assert_eq!(selected.len() as u32, n);
    assert_eq!(
        hash_i32(&selected),
        h,
        "selected_comp over {N} rows differs: ours {:016x}, his {h:016x}",
        hash_i32(&selected)
    );
    // A real sort over 66: descending, a permutation, not the input order.
    for w in selected.windows(2) {
        assert!(
            scores[w[0] as usize] >= scores[w[1] as usize],
            "the 66-wide selection is not descending by score"
        );
    }
    let mut sorted = selected.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..N as i32).collect::<Vec<i32>>(), "not a permutation of {N} rows");
    assert_ne!(selected, (0..N as i32).collect::<Vec<i32>>(), "came back in input order");
    eprintln!(
        "layer {L} position {WRAP_POS}: {N} scores and a {N}-wide sort match; the argsort block \
         is 128 wide here, so the merge pass arrives only above 128 candidates"
    );
}

/// The merge path: above one argsort block the per-block top lists are merged
/// on the host. Every global top-k element is in its own block's top-k, so the
/// result is exact.
#[test]
fn the_topk_merges_blocks_above_one_threadgroup() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_topk_merges_blocks_above_one_threadgroup: no bridge/device.");
        return;
    };
    let fits: Vec<f32> = (0..66).map(|i| (i as f32 * 0.37).sin()).collect();
    assert_eq!(bridge.indexer_topk(&fits, 66).expect("66 fits").len(), 66);

    let scores: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.37).sin()).collect();
    let selected = bridge.indexer_topk(&scores, 512).expect("merged top-k");
    assert_eq!(selected.len(), 512, "merged selection width");
    for w in selected.windows(2) {
        assert!(scores[w[0] as usize] >= scores[w[1] as usize], "not descending");
    }
    let mut uniq = selected.clone();
    uniq.sort_unstable();
    uniq.dedup();
    assert_eq!(uniq.len(), 512, "the merged selection repeats an index");

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    for (got, want) in selected.iter().zip(order.iter()) {
        assert!(
            (scores[*got as usize] - scores[*want]).abs() < 1e-6,
            "merged top-k rank mismatch: got {got} ({}) want {want} ({})",
            scores[*got as usize], scores[*want]
        );
    }
    eprintln!("top-k: 3000 scores merged to 512 descending rows");
}
