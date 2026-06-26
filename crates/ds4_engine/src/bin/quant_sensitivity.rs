// Per-layer quantisation sensitivity sweep — does DS4-Flash tolerate a per-LAYER bit ladder?
//
// WHY. The ~78 GB expert pin is the only remaining lever for 96 GB machines (bounded
// caching is measured-closed: cross-token expert reuse is 2.3%, the uniform floor, and an
// LRU's hit rate just tracks its size — see the design notes).
// Requantising could free ~21 GB (86.7 -> 65.6), but 11.5 GB of that is gate/up -> IQ1_S,
// the known quality cliff. The current recipe quantises all 43 layers IDENTICALLY
// (gate/up IQ2_XXS 2.06 bpw, down Q2_K 2.62 bpw) — mixed by ROLE, not by layer. If
// sensitivity varies by DEPTH, a ladder buys most of the 21 GB at a fraction of the cost.
// Nobody has measured whether it does. This ranks the layers before anyone spends a day on
// llama-quantize + imatrix.
//
// METHOD. For a sample of experts per layer: dequantise the real weights, then re-quantise
// them onto a COARSER uniform grid (absmax-scaled, symmetric, per 256-block) and report the
// relative RMS error. Sweeping the level count simulates "what would a coarser format cost
// THIS layer's weights". No GPU, no model run, no download.
//
// HONEST LIMIT — this is WEIGHT error, not OUTPUT error. It assumes every input channel
// matters equally; the real quality cost is sum_i E[x_i^2] * Var(dW_i), and the E[x^2] term
// is exactly what an imatrix supplies. So read this as a RANKING under a uniform-activation
// assumption, never as predicted quality. If the ranking is FLAT, a per-layer ladder has no
// weight-side justification and the idea is dead cheaply. If it is steep, it earns the
// activation-aware follow-up.
//
// Run: cargo run --release -p ds4_engine --bin quant_sensitivity -- <gguf> [experts_per_layer]

use std::path::Path;

/// Relative RMS error from re-quantising `w` onto a symmetric uniform grid of `levels`
/// steps, absmax-scaled per 256-element block (the block size every K-quant uses).
fn requant_rel_err(w: &[f32], levels: i32) -> f64 {
    let q = (levels / 2) as f32;
    let mut se = 0.0f64;
    let mut sw = 0.0f64;
    for blk in w.chunks(256) {
        let amax = blk.iter().fold(0f32, |a, &x| a.max(x.abs()));
        if amax == 0.0 {
            continue;
        }
        let scale = amax / q;
        for &x in blk {
            let qi = (x / scale).round().clamp(-q, q);
            let xr = qi * scale;
            let d = (x - xr) as f64;
            se += d * d;
            sw += (x as f64) * (x as f64);
        }
    }
    if sw == 0.0 {
        return 0.0;
    }
    (se / sw).sqrt()
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .expect("usage: quant_sensitivity <gguf> [n_experts]");
    let n_sample: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let p = Path::new(&path);
    let g = ds4_engine::gguf::GgufFile::open(p)?;
    let src = ds4_engine::layer_view::MmapSource::open(p)?;
    let bytes = src.as_slice();

    // levels -> the bpw it emulates (log2), for reading the table
    const LEVELS: [(i32, &str); 4] = [(8, "3.0b"), (6, "2.6b"), (4, "2.0b"), (3, "1.6b")];
    let roles = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

    println!("per-layer quant sensitivity — relative RMS weight error on a coarser grid");
    println!("(sampling {n_sample} expert(s)/layer; WEIGHT error only — no activation term)\n");
    print!("{:>4} {:>14}", "blk", "role/type");
    for (_, n) in LEVELS {
        print!(" {:>8}", n);
    }
    println!("   {:>9}", "1.6b/2.0b");

    let mut per_layer: Vec<(usize, f64)> = Vec::new();
    for l in 0..43usize {
        let mut layer_ratio = 0.0f64;
        let mut nrole = 0usize;
        for role in roles {
            let name = format!("blk.{l}.{role}.weight");
            let Some(t) = g.tensors.iter().find(|t| t.name == name) else {
                continue;
            };
            let total: usize = t.dims.iter().product::<u64>() as usize;
            let n_expert = 256usize;
            let per_expert = total / n_expert;
            let bs = t.ttype.block_size();
            let ts = t.ttype.type_size();
            let bytes_per_expert = per_expert / bs * ts;
            let abs = (g.tensor_data_offset + t.offset) as usize;

            let mut errs = [0.0f64; LEVELS.len()];
            for s in 0..n_sample {
                // spread the sample across the expert axis
                let e = s * (n_expert / n_sample.max(1));
                let o = abs + e * bytes_per_expert;
                let slice = &bytes[o..o + bytes_per_expert];
                let w = ds4_engine::glm5_stream::dequant_blocks(t.ttype, slice, per_expert)?;
                for (i, (lv, _)) in LEVELS.iter().enumerate() {
                    errs[i] += requant_rel_err(&w, *lv);
                }
            }
            for e in errs.iter_mut() {
                *e /= n_sample as f64;
            }
            let ratio = if errs[2] > 0.0 {
                errs[3] / errs[2]
            } else {
                0.0
            };
            layer_ratio += ratio;
            nrole += 1;
            if l < 4 || l > 39 || l == 21 {
                print!("{:>4} {:>14}", l, format!("{}/{:?}", &role[4..8], t.ttype));
                for e in errs {
                    print!(" {:>7.4}", e);
                }
                println!("   {:>8.3}", ratio);
            }
        }
        if nrole > 0 {
            per_layer.push((l, layer_ratio / nrole as f64));
        }
    }

    println!("\n=== per-layer mean 1.6b/2.0b error ratio (higher = MORE sensitive) ===");
    let vals: Vec<f64> = per_layer.iter().map(|(_, r)| *r).collect();
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64).sqrt();
    let mut sorted = per_layer.clone();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!(
        "  mean={mean:.4}  sd={sd:.4}  spread={:.1}%  (sd/mean)",
        sd / mean * 100.0
    );
    println!("  MOST sensitive : {:?}", &sorted[..5.min(sorted.len())]);
    println!(
        "  LEAST sensitive: {:?}",
        &sorted[sorted.len().saturating_sub(5)..]
    );
    println!("\n  A FLAT ranking (spread << 10%) means the weights give no reason to quantise");
    println!("  layers differently — the per-layer ladder idea dies here, cheaply.");
    Ok(())
}
