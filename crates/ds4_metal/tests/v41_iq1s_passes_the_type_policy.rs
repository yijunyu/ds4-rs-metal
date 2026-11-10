//! Stage B's type-level go/no-go: does every tensor in the UD-IQ1_S shard set
//! hold a type the engine can both decode and dispatch for its role?
//!
//! The earlier census (`v41_iq1s_supplies_every_required_tensor`) answered a
//! different question — whether the names are all there — and I reported it as
//! the go/no-go, which was wrong: 500 of the shared tensors differ in TYPE from
//! the export the engine was built for, and a name census cannot see that.
//!
//! This asks the type question, through the loader's own policy rather than a
//! second opinion about it. `check_tensor_type_for_role` is the function
//! `validate_ds4_layout` itself now calls; the reason it exists is that
//! `validate_ds4_layout` takes a single path, so a five-shard export could not
//! reach the one check that most needed running on it.
use ds4_engine::gguf::{check_tensor_type_for_role, classify_tensor, GgmlType};
use ds4_engine::glm5_stream::ShardedGguf;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn shard_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

#[test]
fn every_tensor_in_ud_iq1_s_passes_the_type_policy() {
    let dir = shard_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no UD-IQ1_S shard set at {}", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");

    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut refused: Vec<String> = Vec::new();
    let mut checked = 0usize;
    // Every name in the set: `names_containing("")` matches all of them.
    for name in g.names_containing("") {
        let ttype = g.handle(&name).expect("a listed name must have a handle").ttype;
        checked += 1;
        *by_type.entry(format!("{ttype:?}")).or_default() += 1;
        if let Err(e) = check_tensor_type_for_role(&name, ttype) {
            refused.push(format!("{e}"));
        }
    }

    eprintln!("{checked} tensors, by type:");
    for (t, n) in &by_type {
        eprintln!("  {t:9} {n:5}");
    }
    assert!(checked > 1000, "only {checked} tensors seen; the shard set did not open");
    assert!(
        refused.is_empty(),
        "{} of {checked} tensors hold a type the engine cannot run:\n  {}",
        refused.len(),
        refused.iter().take(12).cloned().collect::<Vec<_>>().join("\n  ")
    );

    // Anti-vacuity: the policy must still refuse something, or the pass above
    // only means every branch returns Ok. IQ3_S has no oracle and no kernel.
    let e = check_tensor_type_for_role("blk.0.attn_q_a.weight", GgmlType::IQ3_S)
        .expect_err("IQ3_S should have no oracle");
    assert!(format!("{e}").contains("oracle"), "unexpected refusal: {e}");
    // And a type WITH an oracle but wrong for the role is refused on the role.
    let e = check_tensor_type_for_role("blk.0.ffn_gate_exps.weight", GgmlType::Q5_K)
        .expect_err("Q5_K experts have no pair kernel");
    assert!(format!("{e}").contains("accepts"), "unexpected refusal: {e}");
    // The roles this model actually exercises resolve as expected, so the pass
    // is not coming from everything classifying as "other".
    for (name, want) in [
        ("blk.0.ffn_gate_exps.weight", "moe_gate_experts"),
        ("blk.0.ffn_down_exps.weight", "moe_down_experts"),
        ("blk.0.attn_q_a.weight", "mla_q_a"),
        ("blk.0.ffn_gate_shexp.weight", "moe_gate_shared"),
        ("token_embd.weight", "embed"),
        ("output.weight", "lm_head"),
    ] {
        assert_eq!(classify_tensor(name), want, "{name} classified unexpectedly");
    }
}
