//! Every layer's routed experts must be addressable, including the one whose
//! three tensors do not share a shard.
//!
//! `routed_moe_ids` used to take one `model: &[u8]` and three offsets into it.
//! That is fine for a single-file export and cannot express a split one: in
//! DeepSeek-V4.1-Flash-1017-UD-IQ1_S, **layer 32's `ffn_gate_exps` and
//! `ffn_up_exps` are in shard 2 while its `ffn_down_exps` is in shard 3**. One
//! layer of forty, which is exactly the kind of thing that surfaces as a
//! confusing failure deep in a decode run rather than as a clear error.
//!
//! The kernel never needed them in one mapping — `wrap` already builds a
//! separate no-copy buffer per tensor — so the fix was to let each tensor carry
//! its own mapping. This test is the reason that is not a hypothetical.
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, MoeExpertQuant};
use ds4_metal::v41_gpu::V41Source;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn shard_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

#[test]
fn every_layers_experts_resolve_to_a_mapping_and_an_offset() {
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
    let src = V41Source::Sharded(&g);

    let mut straddling = Vec::new();
    for layer in 0..40usize {
        let (gate_ty, up_ty, down_ty) = src.expert_types(layer).expect("expert types");
        assert_eq!(gate_ty, up_ty, "layer {layer}: gate and up differ in type");
        let quant = MoeExpertQuant { gate_up: gate_ty, down: down_ty };

        // Each tensor brings its own mapping, which is the whole point.
        let mut spans = Vec::new();
        let mut ptrs = BTreeSet::new();
        for role in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            let name = format!("blk.{layer}.{role}.weight");
            let (bytes, offset) =
                g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
            ptrs.insert(bytes.as_ptr() as usize);
            spans.push((role, ExpertSpan { bytes, offset }));
        }
        if ptrs.len() > 1 {
            straddling.push(layer);
        }

        // The span must actually contain the tensor, which is what the bridge's
        // own bounds check asks. 384 experts of (mid or out) rows.
        let (_, gate_row) = quant.pair_kernel(5120).expect("pair kernel");
        let (_, down_row) = quant.sum6_kernel(2304).expect("sum6 kernel");
        for (role, sp) in &spans {
            let want = match *role {
                "ffn_down_exps" => down_row * 5120 * 384,
                _ => gate_row * 2304 * 384,
            };
            assert!(
                sp.offset as u64 + want <= sp.bytes.len() as u64,
                "layer {layer} {role}: needs {want} B at offset {} of a {} B mapping",
                sp.offset,
                sp.bytes.len()
            );
        }
    }

    eprintln!("layers whose three expert tensors do NOT share one mapping: {straddling:?}");
    // The claim this test exists for. If upstream ever re-splits the export and
    // no layer straddles, the signature is still right but this test stops
    // proving it — so say so rather than passing quietly.
    assert!(
        !straddling.is_empty(),
        "no layer straddles a shard boundary in this export, so this test no longer \
         demonstrates why ExpertSpan carries its own mapping; it is still correct, but \
         re-check against the export that motivated it"
    );
    assert_eq!(straddling, vec![32], "the straddling layer is not the one measured");
}
