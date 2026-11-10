//! The engram is drivable on UD-IQ1_S, and the proof is an arithmetic identity.
//!
//! Unsloth's export carries only part of the engram metadata. Against the
//! IQ2_XXS/Q2_K imatrix export of the same model:
//!
//! | key | UD-IQ1_S | Q2-imatrix |
//! |---|---|---|
//! | `compressed_vocab_size` | 99092 | 99092 |
//! | `token_map` | 129280 | 129280 |
//! | `rows` | absent | 2 values |
//! | `primes` | absent | 48 values |
//! | `multipliers` | absent | 8 values |
//! | `layer_ids` | absent | [1, 14] |
//! | `encoding` | absent | `e4m3_e8m0_32_row264` |
//! | `pad_id` / `pad_token_id` | `pad_token_id` | `pad_id` |
//! | `vocab_size` | 16000000 | absent |
//!
//! That table is the state as first read, and the row that matters has since
//! moved: UD-IQ1_S spells the same hash constants under the UPSTREAM `ple.*`
//! names — `ple.head_vocab_sizes` (48 = cols x layers), `ple.layer_multipliers`
//! (8 = ngram x layers) and `ple.head_offsets` — and `EngramLayout::from_gguf`
//! reads them through `hash_constants_ple` since `045187805`. So this export is
//! now self-describing and **the transplant is retired**: measured 2026-11-01,
//! `from_gguf(shards.meta_gguf())` succeeds and yields a layout EQUAL to the
//! donor's field for field. The premise assertion that used to open this test
//! fired, which is how that was found rather than assumed.
//!
//! Why it still matters that the two agree: the donor was the only addressing
//! the split export had, and the walk's fallback for a missing donor is an
//! engram that **contributes nothing** rather than one that fails — a wrong
//! answer, not a smaller one. Reading the layout from the file removes that
//! cliff from the serving path, and removes a 341 GB dependency with it.
//!
//! The arithmetic identity below is kept, because it is what makes a layout
//! READ from this file checkable at all — `rows` is not in it either, and the
//! concatenated table hides where layer 14 begins:
//! UD-IQ1_S stores the two per-layer tables **concatenated** as one
//! `per_layer_token_embd` of 144-byte IQ4_NL rows, and
//!
//! * `sum(primes)` = 768,022,850 = exactly that tensor's row count;
//! * `sum(primes[..24])` = 384,006,168 = `rows[0]`;
//! * `sum(primes[24..])` = 384,016,682 = `rows[1]`.
//!
//! Three independent numbers agreeing to the unit is not a coincidence, and it
//! also yields the thing a concatenated table otherwise hides: layer 14's rows
//! begin at row 384,006,168, which is a measurement rather than a guess.
#![cfg(target_os = "macos")]

use ds4_engine::engram::{
    EngramEncoding, EngramHistory, EngramLayout, EngramTable, ENGRAM_COLS, ENGRAM_DIM,
    ENGRAM_LAYERS, ENGRAM_ROWS_PER_TOKEN,
};
use ds4_engine::gguf::{GgmlType, GgufFile, MetaValue};
use ds4_engine::glm5_stream::ShardedGguf;
use std::path::PathBuf;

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

fn u32_list(g: &GgufFile, key: &str) -> Vec<u64> {
    let one = |v: &MetaValue| -> u64 {
        match v {
            MetaValue::U32(x) => *x as u64,
            MetaValue::I32(x) => *x as u64,
            MetaValue::U64(x) => *x,
            MetaValue::I64(x) => *x as u64,
            other => panic!("{key} holds {other:?}, not an integer"),
        }
    };
    match g.get_meta(key) {
        Some(MetaValue::Array { values, .. }) => values.iter().map(one).collect(),
        other => panic!("{key} is {other:?}, not an array"),
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

/// Open the shard set, or `None` when it is not on this machine.
fn open_shards() -> Option<(Vec<PathBuf>, ShardedGguf)> {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}", dir.display());
        return None;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let shards = ShardedGguf::open_paths(&paths).expect("open the shard set");
    Some((paths, shards))
}

/// The claim this file now leads with: UD-IQ1_S addresses its OWN engram, so
/// serving it needs neither the donor nor a transplant. Needs one export.
#[test]
fn the_iq1_s_export_carries_its_own_engram_layout() {
    let Some((_paths, shards)) = open_shards() else { return };
    let layout = EngramLayout::from_gguf(shards.meta_gguf()).expect(
        "UD-IQ1_S must describe its own engram through the ple.* keys; if this fails the \
         serving path is back to needing the 341 GB donor",
    );
    let h = shards.handle("per_layer_token_embd.weight").expect("the concatenated table");
    let row_bytes = EngramEncoding::for_type(h.ttype).expect("encoding").row_bytes() as u64;
    let table_rows = h.byte_size / row_bytes;
    // The identity that makes a READ layout checkable: each column owns a
    // disjoint prime-sized band and the bands tile the table exactly.
    let first: u64 = layout.primes[0].iter().map(|p| *p as u64).sum();
    let second: u64 = layout.primes[1].iter().map(|p| *p as u64).sum();
    eprintln!(
        "native layout: rows {:?}; primes sum {first} + {second} = {}; table rows {table_rows}",
        layout.rows,
        first + second
    );
    assert_eq!(first, layout.rows[0] as u64, "primes[0] does not sum to rows[0]");
    assert_eq!(second, layout.rows[1] as u64, "primes[1] does not sum to rows[1]");
    assert_eq!(
        first + second,
        table_rows,
        "the layout read from this file does not tile this file's own table, so it is \
         addressing something else"
    );
}

#[test]
fn the_q2_exports_engram_layout_describes_the_iq1_s_table_exactly() {
    let q2 = q2_path();
    let Some((paths, shards)) = open_shards() else { return };
    if !q2.is_file() {
        eprintln!("SKIP: no donor export at {} (the cross-check only)", q2.display());
        return;
    }
    let donor = GgufFile::open(&q2).expect("open the donor");

    // The transplant is RETIRED, and this is the evidence: the layout read from
    // the IQ1_S file equals the donor's field for field. Asserted before the
    // donor is used below, so every later line is known to be about one layout.
    let native = EngramLayout::from_gguf(shards.meta_gguf())
        .expect("UD-IQ1_S carries its own layout now -- see the test above");
    let layout = EngramLayout::from_gguf(&donor).expect("the donor's layout");
    assert_eq!(native.rows, layout.rows, "rows differ between the file and the donor");
    assert_eq!(native.primes, layout.primes, "primes differ between the file and the donor");
    assert_eq!(
        native.multipliers, layout.multipliers,
        "multipliers differ between the file and the donor"
    );
    assert_eq!(native.pad_id, layout.pad_id, "pad_id differs");
    assert_eq!(
        native.compressed_vocab_size, layout.compressed_vocab_size,
        "compressed_vocab_size differs"
    );
    assert_eq!(native.token_map, layout.token_map, "token_map differs");

    // The identity.
    let primes = u32_list(&donor, "deepseek41.engram.primes");
    assert_eq!(primes.len(), ENGRAM_COLS * ENGRAM_LAYERS, "primes is not cols x layers");
    let h = shards.handle("per_layer_token_embd.weight").expect("the concatenated table");
    assert_eq!(h.ttype, GgmlType::IQ4_NL, "the table is {:?}, not IQ4_NL", h.ttype);
    let row_bytes = EngramEncoding::for_type(h.ttype).expect("encoding").row_bytes() as u64;
    assert_eq!(row_bytes, 144, "an IQ4_NL engram row is {row_bytes} B, not 144");
    let table_rows = h.byte_size / row_bytes;
    assert_eq!(h.byte_size % row_bytes, 0, "the table is not a whole number of rows");

    let total: u64 = primes.iter().sum();
    let first: u64 = primes[..ENGRAM_COLS].iter().sum();
    let second: u64 = primes[ENGRAM_COLS..].iter().sum();
    eprintln!("table rows {table_rows}; sum(primes) {total}; split {first} + {second}");
    assert_eq!(total, table_rows, "the donor's primes do not sum to this table's rows");
    assert_eq!(first, layout.rows[0] as u64, "the first layer's primes do not sum to rows[0]");
    assert_eq!(second, layout.rows[1] as u64, "the second layer's primes do not sum to rows[1]");
    assert_eq!(first + second, table_rows);

    // So layer 14's rows begin here, which is the number a concatenated table
    // otherwise hides.
    let layer14_row0 = first;
    eprintln!("layer 14's table begins at row {layer14_row0} (byte {})", layer14_row0 * row_bytes);

    // --- and the rows read, for real tokens, and agree with the donor's.
    let tokens: Vec<i32> = include_str!("v41_ref/france_meander_tokens.txt")
        .lines()
        .take(2)
        .map(|l| l.trim().parse().expect("a token"))
        .collect();
    let mut history = EngramHistory::default();
    let mut ids = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
    layout.hash(&mut history, &tokens, None, &mut ids).expect("hash");

    let base = shards.handle("per_layer_token_embd.weight").expect("handle").abs_offset;
    let shard_path = &paths[h.shard];
    let iq1s_tables: Vec<EngramTable> = (0..ENGRAM_LAYERS)
        .map(|i| {
            let start = if i == 0 { 0 } else { layer14_row0 };
            EngramTable::open_with_encoding(
                shard_path,
                base + start * row_bytes,
                layout.rows[i],
                EngramEncoding::Iq4nlRow144,
            )
            .expect("iq1_s engram table")
        })
        .collect();
    let donor_tables: Vec<EngramTable> = (0..ENGRAM_LAYERS)
        .map(|i| {
            let name = format!("blk.{}.engram_embd.weight", if i == 0 { 1 } else { 14 });
            let t = donor.tensors.iter().find(|t| t.name == name).expect("engram_embd");
            EngramTable::open(&q2, donor.tensor_data_offset + t.offset, t.dims[1] as u32)
                .expect("donor engram table")
        })
        .collect();

    let mut worst = 1.0f64;
    for p in 0..tokens.len() {
        for i in 0..ENGRAM_LAYERS {
            let from = p * ENGRAM_ROWS_PER_TOKEN + i * ENGRAM_COLS;
            let want_ids = &ids[from..from + ENGRAM_COLS];
            let mut a = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
            let mut b = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
            iq1s_tables[i].read_rows(want_ids, &mut a).expect("iq1_s rows");
            donor_tables[i].read_rows(want_ids, &mut b).expect("donor rows");
            assert!(a.iter().all(|v| v.is_finite()), "position {p} layer {i}: non-finite rows");
            assert!(
                a.iter().any(|v| *v != 0.0),
                "position {p} layer {i}: every IQ4_NL value is zero, so nothing was read"
            );
            let c = cosine(&a, &b);
            eprintln!("position {p} engram layer {i}: cosine {c:+.6} over {} values", a.len());
            assert!(
                c > 0.99,
                "position {p} layer {i}: the IQ4_NL rows and the E4M3 ones agree only to {c:+.6}, \
                 so the transplanted layout is addressing different rows"
            );
            worst = worst.min(c);
        }
    }
    eprintln!("worst cosine over {} (position, layer) pairs: {worst:+.6}", tokens.len() * ENGRAM_LAYERS);

    // The control: the SAME ids read at the wrong layer offset must NOT agree,
    // or the comparison above would pass for any offset.
    // One row EARLIER, not later: the table fills its shard exactly, so a
    // forward shift runs off the end and the open fails for a reason that has
    // nothing to do with addressing. (That is what the first version of this
    // control did, and the error message was the giveaway.)
    let wrong = EngramTable::open_with_encoding(
        shard_path,
        base + (layer14_row0 - 1) * row_bytes,
        layout.rows[1],
        EngramEncoding::Iq4nlRow144,
    )
    .expect("off-by-one table");
    let from = ENGRAM_COLS;
    let mut off = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
    let mut right = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
    wrong.read_rows(&ids[from..from + ENGRAM_COLS], &mut off).expect("rows");
    donor_tables[1].read_rows(&ids[from..from + ENGRAM_COLS], &mut right).expect("rows");
    let c = cosine(&off, &right);
    eprintln!("control: one row off gives {c:+.6}");
    assert!(
        c.abs() < 0.5,
        "a table shifted by ONE row still agrees to {c:+.6}, so this test cannot tell a \
         correct offset from a wrong one"
    );
}
