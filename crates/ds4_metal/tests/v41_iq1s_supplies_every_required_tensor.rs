//! Can UD-IQ1_S supply every tensor the V4.1 decode graph asks for?
//!
//! This is Stage B's go/no-go, and it is deliberately a census rather than a
//! load: `tensors_for_layer` already states exactly what the graph reads, per
//! layer, with the conditional groups (KV sources, ratio-2 publishers, indexer
//! key vs query sides, engram layers) that make the list non-uniform. Asking
//! that list against the real shard set answers "is anything missing" without
//! first refactoring the three byte-readers — and if something IS missing, the
//! refactor would have been wasted.
//!
//! Three outcomes are allowed per name, and the distinction is the point:
//!
//! * **by name** — the shard set has it under the name the graph uses.
//! * **by alias** — the shard set has the same data under a different name. Each
//!   alias here is established by measurement elsewhere, not assumed:
//!   `engram_embd` ↔ `per_layer_token_embd` (one concatenated IQ4_NL table;
//!   cosine 0.997 per row, `engram_iq4nl_matches_the_e4m3_table`) and
//!   `engram_q_norm` ↔ `engram_gate` (the product of the reference pair,
//!   bit-exact, `v41_engram_gate_fusion`).
//! * **synthesised** — the data is not in the file because it was folded into
//!   another tensor, and the loader supplies a constant. Only `engram_k_norm`
//!   qualifies, as the ones vector against the pre-fused gate.
//!
//! Anything else is MISSING and fails.
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_gpu::{self, V41Shape};
use std::path::PathBuf;

fn shard_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

/// `(graph name, shard-set name)` for data that is present under another name.
const ALIASES: &[(&str, &str)] = &[
    ("engram_embd.weight", "per_layer_token_embd.weight"),
    ("engram_q_norm.weight", "engram_gate.weight"),
];

/// Names whose data the loader supplies as a constant because the export folded
/// it elsewhere. Each needs a reason, not just an entry.
const SYNTHESISED: &[(&str, &str)] = &[(
    "engram_k_norm.weight",
    "the ones vector: engram_gate already holds q_norm * k_norm, bit-exact",
)];

#[test]
fn every_tensor_the_graph_reads_is_available_from_the_shard_set() {
    let dir = shard_dir();
    if !dir.is_dir() {
        eprintln!("SKIPPED, not on this host: {}", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 5, "expected 5 shards, found {}", paths.len());

    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("read the shape");
    shape.check().expect("the shard set is V4.1-shaped");

    let present = |n: &str| g.contains(n);
    let mut by_name = 0usize;
    let mut by_alias: Vec<String> = Vec::new();
    let mut synthesised: Vec<String> = Vec::new();
    let mut missing: Vec<String> = Vec::new();

    let mut check = |full: String, bare: &str| {
        if present(&full) {
            by_name += 1;
            return;
        }
        // An alias may be per-layer or model-level; try both spellings.
        if let Some((_, alias)) = ALIASES.iter().find(|(from, _)| *from == bare) {
            let layer_scoped = full.replace(bare, alias);
            if present(&layer_scoped) || present(alias) {
                by_alias.push(format!("{full} -> {}", if present(alias) { alias.to_string() } else { layer_scoped }));
                return;
            }
        }
        if SYNTHESISED.iter().any(|(n, _)| *n == bare) {
            synthesised.push(full);
            return;
        }
        missing.push(full);
    };

    for n in v41_gpu::GLOBAL {
        check((*n).to_string(), n);
    }
    for l in 0..shape.n_layer as usize {
        for n in v41_gpu::tensors_for_layer(l) {
            check(format!("blk.{l}.{n}"), n);
        }
    }

    println!("  by name     {by_name}");
    println!("  by alias    {} {:?}", by_alias.len(), by_alias);
    println!("  synthesised {} {:?}", synthesised.len(), synthesised);
    println!("  MISSING     {} {:?}", missing.len(), {
        let mut m = missing.clone();
        m.truncate(20);
        m
    });
    for (n, why) in SYNTHESISED {
        println!("  synthesised {n}: {why}");
    }

    assert!(
        missing.is_empty(),
        "{} tensor(s) the V4.1 graph reads are in neither the shard set nor the \
         alias table, so UD-IQ1_S cannot drive this graph as it stands. First few: {:?}",
        missing.len(),
        missing.iter().take(12).collect::<Vec<_>>()
    );
    // A census that found nothing to resolve would also pass; require it did work.
    assert!(by_name > 1000, "only {by_name} tensors matched by name");
    assert_eq!(by_alias.len(), 4, "expected both engram layers' two aliases");
    assert_eq!(synthesised.len(), 2, "expected one synthesised norm per engram layer");
}
