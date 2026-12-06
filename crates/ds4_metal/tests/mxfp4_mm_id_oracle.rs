//! MXFP4 mm_id MoE chain against the CPU dequant oracle, on the REAL model tensors.
//!
//! The chunked prefill's MoE engine (encode_moe_chain_mm_qx_k_auto) had no MXFP4
//! mul_mm_id, so every DeepSeek-V4-Flash-MXFP4 prefill fell back to per-token
//! (v41-prefill round 10). The kernel now comes from the bridge shim
//! dsv4_mul_mm_id_mxfp4_f32.metal; this gate checks its numbers against
//! moe_routed_step_cpu_via_dequant_with_activation (f32 activations) for K
//! positions with six routed experts each -- more than one 32-token tile, so the
//! expert-major gather and the scatter back to token order are both exercised.
//!
//! mm_id stages weights and activations as half, so the bound is a relative L2
//! error, not bit equality. A zero output is asserted separately: an unresolved
//! or mis-bound pipeline writes nothing, which must never read as "inaccurate".
//!
//! Point DS4_MXFP4_GGUF at the MXFP4 file. Skips otherwise.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{validate_ds4_layout, GgmlType, GgufFile};
use ds4_engine::layer_view::MmapSource;
use ds4_metal::deferred::DeferredBuf;
use ds4_metal::quantized_experts::{
    moe_routed_step_cpu_via_dequant_with_activation, ActivationQuant, QuantizedExpertWeights,
};
use ds4_metal::MetalDispatcher;
use ds4_engine::dispatch::KernelDispatcher;

#[test]
fn mxfp4_mm_id_chain_matches_dequant_oracle() {
    let path = match std::env::var("DS4_MXFP4_GGUF") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => {
            eprintln!("DS4_MXFP4_GGUF unset -- skipping MXFP4 mm_id gate.");
            return;
        }
    };
    if !path.is_file() {
        eprintln!("DS4_MXFP4_GGUF={} is not a file -- skipping.", path.display());
        return;
    }
    let manifest = validate_ds4_layout(&path).expect("validate_ds4_layout");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let mmap = MmapSource::open(&path).expect("mmap gguf");
    let bytes: &[u8] = mmap.as_slice();

    let mut disp = MetalDispatcher::new().expect("MetalDispatcher::new");
    disp.load_expert_weights(&gguf, bytes, manifest.n_layers)
        .expect("load_expert_weights");
    let device = metal::Device::system_default().expect("metal device");

    let layers: Vec<u32> = std::env::var("DS4_MM_ID_LAYERS")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![0, 5]);
    // (K, expert pool): uniform routing (~1 token per expert) and skewed routing
    // (12 experts share 200 tokens: ~100 tokens per expert, several 32-row tiles).
    let cases: [(usize, usize); 2] = [(40, 0), (200, 12)];
    let k_top: usize = 6;

    for layer in layers.iter().copied() {
    for &(k, pool_n) in &cases {
        let info = disp.expert_weight_bufs(layer).expect("expert_weight_bufs");
        assert_eq!(info.gate_ttype, GgmlType::MXFP4, "layer {layer}: gate must be MXFP4");
        assert_eq!(info.up_ttype, GgmlType::MXFP4, "layer {layer}: up must be MXFP4");
        assert_eq!(info.down_ttype, GgmlType::MXFP4, "layer {layer}: down must be MXFP4");
        let (n_experts, d_in, d_ffn) = (info.n_experts, info.d_in, info.d_ffn);
        let pool = if pool_n == 0 { n_experts } else { pool_n };

        let mut rng: u32 = 0x9e3779b9 ^ layer;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng
        };
        let mut selected: Vec<i32> = Vec::with_capacity(k * k_top);
        for _ in 0..k {
            let mut picks: Vec<i32> = (0..pool as i32).collect();
            for i in 0..k_top {
                let j = i + (next() as usize % (pool - i));
                picks.swap(i, j);
            }
            selected.extend_from_slice(&picks[..k_top]);
        }
        let weights: Vec<f32> = (0..k * k_top)
            .map(|_| (next() & 0xfff) as f32 / 4096.0 * 0.3 + 0.02)
            .collect();
        let x_k: Vec<f32> = (0..k * d_in)
            .map(|i| {
                let t = i as f32;
                ((t * 0.015).sin() * 0.8 + (t * 0.011).cos() * 0.2)
                    * (1.0 + ((next() & 0xff) as f32 / 255.0 - 0.5) * 0.5)
            })
            .collect();

        let gate_db = DeferredBuf::from_external_buffer(info.gate.clone(), n_experts * d_ffn * d_in);
        let up_db = DeferredBuf::from_external_buffer(info.up.clone(), n_experts * d_ffn * d_in);
        let down_db = DeferredBuf::from_external_buffer(info.down.clone(), n_experts * d_in * d_ffn);
        let kern = "ds4_kernel_mul_mm_id_mxfp4_f32";
        let mut scope = disp.batch_scope();
        let x_db = scope.upload_f32(&x_k);
        let wt_db = scope.upload_f32(&weights);
        let sel_db = scope.alloc_i32(k * k_top);
        unsafe {
            std::ptr::copy_nonoverlapping(
                selected.as_ptr(),
                sel_db.buffer().contents() as *mut i32,
                k * k_top,
            );
        }
        let out_db = scope
            .encode_moe_chain_mm_qx_k(
                &x_db, &sel_db, &wt_db, &gate_db, &up_db, &down_db, kern, 32, 17, kern, 32, 17,
                kern, 32, 17, n_experts, d_in, d_ffn, k,
            )
            .expect("encode_moe_chain_mm_qx_k (MXFP4)");
        let got = scope.flush_and_read(&out_db);
        assert_eq!(got.len(), k * d_in, "output shape");

        let qew = QuantizedExpertWeights::from_gguf(&gguf, bytes, layer, &device)
            .expect("layer expert table for the oracle");
        let (mut err2, mut ref2, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        let mut worst_pos = (0usize, 0.0f64);
        for p in 0..k {
            let sel: Vec<usize> = selected[p * k_top..(p + 1) * k_top]
                .iter()
                .map(|&e| e as usize)
                .collect();
            let w = &weights[p * k_top..(p + 1) * k_top];
            let x = &x_k[p * d_in..(p + 1) * d_in];
            let oracle = moe_routed_step_cpu_via_dequant_with_activation(
                &qew, x, &sel, w, d_ffn, ActivationQuant::F32,
            )
            .expect("cpu dequant oracle");
            let g = &got[p * d_in..(p + 1) * d_in];
            // The per-token (decode/prefill fallback) GPU path on the same inputs.
            if p < 3 && pool_n == 0 {
                let pt = disp.moe_routed_step(layer, x, &sel, w, &[], &[], &[], 0);
                let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
                for (a, b) in pt.iter().zip(oracle.iter()) {
                    d += *a as f64 * *b as f64;
                    na += (*a as f64).powi(2);
                    nb += (*b as f64).powi(2);
                }
                let c = d / (na.sqrt() * nb.sqrt()).max(1e-30);
                eprintln!(
                    "layer {layer} pos {p}: per-token moe_routed_step vs oracle cos={c:.6} |pt|={:.4} |oracle|={:.4}",
                    na.sqrt(), nb.sqrt()
                );
                // Before round 12 this path returned an all-zero routed output
                // (the emitted MXFP4 kernels were bound with antirez's ABI).
                assert!(na > 1e-6 * nb, "layer {layer} pos {p}: per-token routed output is ~zero");
                assert!(c > 0.9999, "layer {layer} pos {p}: per-token cos {c:.6} vs oracle");
            }
            let (mut e2, mut r2) = (0.0f64, 0.0f64);
            for (a, b) in g.iter().zip(oracle.iter()) {
                let d = (*a as f64 - *b as f64).abs();
                max_abs = max_abs.max(d);
                e2 += d * d;
                r2 += (*b as f64) * (*b as f64);
            }
            err2 += e2;
            ref2 += r2;
            let rel = (e2 / r2.max(1e-30)).sqrt();
            if rel > worst_pos.1 {
                worst_pos = (p, rel);
            }
        }
        let rel_l2 = (err2 / ref2.max(1e-30)).sqrt();
        let nonzero = got.iter().filter(|v| **v != 0.0).count();
        let nan = got.iter().filter(|v| !v.is_finite()).count();
        eprintln!(
            "layer {layer}: MXFP4 mm_id vs oracle K={k} pool={pool}: rel_l2={rel_l2:.3e} worst_pos={} ({:.3e}) \
             max_abs={max_abs:.3e} ref_rms={:.3e} nonzero={nonzero}/{} nan={nan}",
            worst_pos.0,
            worst_pos.1,
            (ref2 / (k * d_in) as f64).sqrt(),
            got.len()
        );
        assert_eq!(nan, 0, "layer {layer}: non-finite output");
        assert!(nonzero > got.len() / 2, "layer {layer}: mm_id wrote (almost) nothing");
        assert!(ref2 > 1e-12, "layer {layer}: oracle ~zero; comparison vacuous");
        assert!(rel_l2 < 5e-3, "layer {layer}: rel_l2 {rel_l2:.3e} >= 5e-3");
        assert!(worst_pos.1 < 1e-2, "layer {layer}: worst position rel {:.3e}", worst_pos.1);
    }
    }
}
