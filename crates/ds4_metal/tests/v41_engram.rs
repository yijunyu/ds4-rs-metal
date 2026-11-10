//! V4.1's Engram, on the reference's kernels.
//!
//! Only layers 1 and 14 have it (`ds41_engram_layer`), and it runs at the very
//! top of `ds41_graph_before_attention` — before the HC mix — so it changes the
//! input every later stage of those two layers sees. A port that skipped it
//! would match layers 0 and 2 and diverge at 1.
//!
//! Two stages here: the `engram_kv` projection, an F16 matvec from 6144 to
//! 25600 (five times the embedding width, because the kernel reads a query and
//! a key side besides the value), and `ds4_gpu_dsv41_engram_add`, which folds
//! the gated result into the HC residual in place.
//!
//! The reader is the other half, and it is covered too. `g->engram_rows` is
//! filled on the HOST, by `ds4_engram_read` pulling 24 columns of 256 out of a
//! 203 GiB table at row ids `ds4_engram_hash` derives from the token history.
//! Those rows are checked in here as the tap recorded them, so the kernels are
//! gated without the reader — and
//! `the_engram_reader_reproduces_the_rows_the_graph_fed_the_kernel` then
//! derives the same rows from the token and compares. Both halves have to be
//! right, and both are now compared against the reference's own bytes.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::V41Bridge;
use ds4_metal::v41_gpu::{self, V41Shape};

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");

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

fn want(layer: u32, stage: &str) -> (u32, u64) {
    stage_row(0, layer, stage).unwrap_or_else(|| panic!("no {stage} row at layer {layer}"))
}

fn hash(v: &[f32]) -> u64 {
    v41_gpu::fnv1a64(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// (the engram layer, its rows, the residual that enters it)
fn cases() -> Vec<(u32, Vec<f32>, Vec<f32>)> {
    vec![
        (
            1,
            floats(include_bytes!("v41_ref/engram/pos0_layer1_engram_rows.f32")),
            floats(include_bytes!("v41_ref/engram/pos0_layer0_residual.f32")),
        ),
        (
            14,
            floats(include_bytes!("v41_ref/engram/pos0_layer14_engram_rows.f32")),
            floats(include_bytes!("v41_ref/engram/pos0_layer13_residual.f32")),
        ),
    ]
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The Engram is on exactly two layers, and the inputs checked in here are the
/// fixture's own rows.
#[test]
fn the_engram_is_on_two_layers_and_its_inputs_are_the_fixture_rows() {
    for layer in 0..40u32 {
        let has = stage_row(0, layer, "engram_kv").is_some();
        assert_eq!(
            has,
            layer == 1 || layer == 14,
            "layer {layer} {} an engram_kv row; ds41_engram_layer is layers 1 and 14",
            if has { "has" } else { "has no" }
        );
    }
    for (layer, rows, residual) in cases() {
        let (n, h) = want(layer, "engram_rows");
        assert_eq!(n, 24 * 256, "engram_rows is not 24 columns of 256");
        assert_eq!(rows.len() as u32, n);
        assert_eq!(hash(&rows), h, "layer {layer}: the checked-in engram rows are not his");
        // The residual entering layer `l`'s engram is layer `l - 1`'s output.
        let (rn, rh) = want(layer - 1, "residual");
        assert_eq!(residual.len() as u32, rn);
        assert_eq!(
            hash(&residual),
            rh,
            "layer {layer}: the checked-in input residual is not layer {}'s row",
            layer - 1
        );
        assert_eq!(want(layer, "engram_kv").0, 5 * 5120, "engram_kv is not 5 x d_embd");
    }
    // The two layers' rows must differ, or running both proves nothing: they
    // come from two separate tables and two separate hash multiplier sets.
    let c = cases();
    assert_ne!(
        hash(&c[0].1),
        hash(&c[1].1),
        "layers 1 and 14 got identical engram rows, so this file tests one table twice"
    );
}

/// The projection and the gated add, at both engram layers.
#[test]
fn the_engram_matches_the_reference_at_both_layers() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_engram_matches_the_reference_at_both_layers: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_engram_matches_the_reference_at_both_layers: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let eps = v41_gpu::EXPECTED.rms_eps;

    for (layer, rows, residual) in cases() {
        let (w, dims) = v41_gpu::tensor_bytes(
            &g,
            bytes,
            &format!("blk.{layer}.engram_kv.weight"),
            GgmlType::F16,
        )
        .expect("engram_kv");
        assert_eq!(
            dims,
            vec![rows.len() as u64, 5 * d as u64],
            "layer {layer}: engram_kv is not [24 x 256, 5 x d_embd]"
        );
        // `ds41_matmul(..., round = true)`.
        let kv = bridge
            .matmul_f16(w, rows.len() as u32, 5 * d, &rows)
            .map(|mut v| {
                bridge.bf16_round(&mut v).expect("bf16");
                v
            })
            .expect("his engram projection");
        let (n, h) = want(layer, "engram_kv");
        assert_eq!(kv.len() as u32, n);
        assert_eq!(
            hash(&kv),
            h,
            "layer {layer}: engram_kv differs: ours {:016x}, his {h:016x}",
            hash(&kv)
        );

        let qn = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.engram_q_norm.weight"))
            .expect("q_norm");
        let kn = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.engram_k_norm.weight"))
            .expect("k_norm");
        assert_eq!(qn.len() as u32, 4 * d, "engram_q_norm is not four rows of d_embd");
        assert_eq!(kn.len() as u32, 4 * d);
        assert_ne!(hash(&qn), hash(&kn), "layer {layer}: the q and k norms are the same tensor");

        let added =
            bridge.engram_add(&residual, &kv, &qn, &kn, d, eps).expect("his engram add");
        let (n, h) = want(layer, "engram_residual");
        assert_eq!(added.len() as u32, n);
        assert_eq!(
            hash(&added),
            h,
            "layer {layer}: engram_residual differs: ours {:016x}, his {h:016x}. The operands \
             are this layer's own q_norm and k_norm, the 5 x d_embd projection, and the \
             PREVIOUS layer's residual.",
            hash(&added)
        );

        // It must change the residual, or a port that skipped the Engram
        // entirely would pass this.
        assert_ne!(
            hash(&added),
            hash(&residual),
            "layer {layer}: the engram add left the residual unchanged, so skipping it would \
             match too"
        );
        // The two norms enter ONLY as their elementwise product.
        //
        // `kernel_dsv41_engram_add` accumulates
        // `dot += h * (q_weight[wi] * k_weight[wi]) * k`, so q and k are
        // multiplied together per element and never used apart. Swapping them
        // is therefore a no-op, and "which side each belongs on" is not a
        // question this kernel can answer — a port may bind them either way.
        // Asserted as a property rather than left as a failed falsifier, so a
        // future kernel that stops being symmetric is caught here.
        let swapped = bridge.engram_add(&residual, &kv, &kn, &qn, d, eps).expect("add");
        assert_eq!(
            hash(&swapped),
            hash(&added),
            "layer {layer}: swapping the q and k norms changed the result, so the kernel no \
             longer uses them only as a product and this comment is stale"
        );
        // What IS testable is that each one is read at all.
        for (which, q, k) in [
            ("q", vec![0.0f32; qn.len()], kn.clone()),
            ("k", qn.clone(), vec![0.0f32; kn.len()]),
        ] {
            let got = bridge.engram_add(&residual, &kv, &q, &k, d, eps).expect("add");
            assert_ne!(
                hash(&got),
                hash(&added),
                "layer {layer}: zeroing the {which} norm left the result unchanged, so it is \
                 not reaching the kernel"
            );
        }
        // And the projection must be read: zeroing it must change the answer.
        let zeroed = bridge
            .engram_add(&residual, &vec![0.0f32; kv.len()], &qn, &kn, d, eps)
            .expect("add");
        assert_ne!(
            hash(&zeroed),
            hash(&added),
            "layer {layer}: a zero projection gives the same residual"
        );
        // The epsilon is inside a norm here, so it has to discriminate like it
        // does elsewhere in this graph. V4's 1e-6 in place of V4.1's 1e-20 is
        // the substitution a port would plausibly carry over.
        // The epsilon sits inside two norms here, and it DOES discriminate:
        // substituting V4's 1e-6 for V4.1's 1e-20 changes the bits at both
        // layers. That is the substitution a port would plausibly carry over,
        // so it is asserted rather than reported.
        let wrong_eps = bridge.engram_add(&residual, &kv, &qn, &kn, d, 1e-6).expect("add");
        assert_ne!(
            hash(&wrong_eps),
            hash(&added),
            "layer {layer}: V4's 1e-6 epsilon gives the same bits as V4.1's {eps:e}, so a port \
             carrying the wrong one would pass here"
        );
        eprintln!(
            "layer {layer} engram: kv {:016x}, residual {:016x}; the 1e-20 epsilon              discriminates against V4's 1e-6",
            hash(&kv),
            hash(&added)
        );
    }
}

/// The other half: the READER.
///
/// `g->engram_rows` is produced on the host, not by a kernel. `ds4_engram_hash`
/// turns the token history into `ENGRAM_LAYERS * ENGRAM_COLS` = 48 row ids, and
/// `ds4_engram_read` pulls 24 of them a layer out of a table of 384 million
/// rows at 264 bytes each — 203 GiB of the 341 GB file, never resident. The
/// gate above took those rows from the tap; this one derives them and compares.
///
/// Position 0 with a fresh history, which is what `ds41_graph_step` does on the
/// first token: `ds4_engram_history_reset` leaves the three tail slots DEAD, so
/// every n-gram that would cross the start is padded.
#[test]
fn the_engram_reader_reproduces_the_rows_the_graph_fed_the_kernel() {
    use ds4_engine::engram::{
        EngramHistory, EngramLayout, EngramTable, ENGRAM_COLS, ENGRAM_DIM, ENGRAM_LAYERS,
        ENGRAM_ROWS_PER_TOKEN,
    };

    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_engram_reader_reproduces_the_rows_the_graph_fed_the_kernel: no GGUF.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let layout = EngramLayout::from_gguf(&g).expect("engram layout");

    // The first token of the fixture's own prompt, hashed from a reset history.
    let token: i32 = include_str!("v41_ref/france_meander_tokens.txt")
        .lines()
        .next()
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let mut history = EngramHistory::default();
    let mut ids = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
    layout.hash(&mut history, &[token], None, &mut ids).expect("hash");
    assert_eq!(ids.len(), ENGRAM_LAYERS * ENGRAM_COLS);

    // The tables are the `engram_embd` tensors, one per engram layer, in the
    // order ds4.c indexes them: layer 1 is engram index 0, layer 14 is 1.
    for (engram_index, model_layer, want_rows) in [
        (0usize, 1u32, floats(include_bytes!("v41_ref/engram/pos0_layer1_engram_rows.f32"))),
        (1, 14, floats(include_bytes!("v41_ref/engram/pos0_layer14_engram_rows.f32"))),
    ] {
        let name = format!("blk.{model_layer}.engram_embd.weight");
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("the file has no {name}"));
        let rows_in_tensor = t.dims[1] as u32;
        assert_eq!(
            t.dims[0], 264,
            "{name}'s first dimension is not the 264-byte engram row"
        );
        assert_eq!(
            rows_in_tensor, layout.rows[engram_index],
            "{name} has {rows_in_tensor} rows but the metadata says {}",
            layout.rows[engram_index]
        );
        let offset = g.tensor_data_offset + t.offset;
        let table = EngramTable::open(&path, offset, rows_in_tensor).expect("open the table");

        let cols = &ids[engram_index * ENGRAM_COLS..(engram_index + 1) * ENGRAM_COLS];
        assert!(
            cols.iter().all(|&r| r < rows_in_tensor),
            "layer {model_layer}: a hashed row id is past the table"
        );
        let mut got = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
        table.read_rows(cols, &mut got).expect("read the rows");

        assert_eq!(got.len(), want_rows.len());
        assert_eq!(
            hash(&got),
            hash(&want_rows),
            "layer {model_layer}: the reader's rows are not the ones the graph fed the kernel. \
             Ours {:016x}, his {:016x}. The suspects are the hash (which of the 48 ids belong \
             to this layer), the table offset, and the row decode.",
            hash(&got),
            hash(&want_rows)
        );

        // Anti-vacuity: the 24 columns must not all be the same row, or the
        // comparison would hold for any single correct read. Dead columns are
        // legitimate and hash to the same padded id, so count distinct ids
        // rather than require all 24.
        let mut distinct: Vec<u32> = cols.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(
            distinct.len() > 1,
            "layer {model_layer}: all 24 hashed columns are row {}, so this reads one row \
             twenty-four times",
            cols[0]
        );
        // A neighbouring row must decode differently, or the row index is not
        // reaching the read.
        let mut other = vec![0.0f32; ENGRAM_DIM];
        let neighbour = (cols[0] + 1) % rows_in_tensor;
        table.read_row(neighbour, &mut other).expect("read");
        assert_ne!(
            hash(&other),
            hash(&got[..ENGRAM_DIM]),
            "layer {model_layer}: row {neighbour} decodes the same as row {}, so the index is \
             not reaching the read",
            cols[0]
        );
        eprintln!(
            "layer {model_layer} reader: {} distinct of {ENGRAM_COLS} hashed rows, \
             {:016x} matches the graph's own engram_rows",
            distinct.len(),
            hash(&got)
        );
    }
    // The two layers must have hashed to different id sets, or one table is
    // being read twice.
    assert_ne!(
        &ids[..ENGRAM_COLS],
        &ids[ENGRAM_COLS..],
        "both engram layers hashed to the same 24 row ids"
    );
}
