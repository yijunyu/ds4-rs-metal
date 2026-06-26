//! GUARDRAIL — the batched B=1 attention uses the K-variant rope
//! (`rope_tail_q_heads_in_place_k`) even at K=1, while production single-token
//! DECODE uses the non-K `rope_tail_q_heads_in_place`. The batched B=1 divergence
//! is at the ratio==4 layers (L2+), which carry the YARN attention factor
//! (rope_attn_factor=0.783); L0/L1 (attn_fac=1.0) match. This test checks whether
//! the two rope impls agree when attn_fac != 1.0 — if they diverge, the K-rope
//! mis-applies the YARN mscale and THAT is the L2 attention bug.
#![cfg(target_os = "macos")]

use ds4_engine::attn_dispatch::LayerParams;
use ds4_metal::MetalDispatcher;

fn yarn_params(attn_fac: f32) -> LayerParams {
    LayerParams {
        layer_idx: 2,
        d_embd: 4096,
        n_hc: 4,
        n_head: 2,
        head_dim: 512,
        n_rot: 64,
        n_lora_q: 1024,
        n_lora_kv: 512,
        hc_sinkhorn_iter: 20,
        hc_eps: 1e-6,
        rms_eps: 1e-5,
        rope_orig_ctx: 65536,
        rope_freq_base: 160000.0,
        rope_freq_scale: 0.0625,
        rope_ext_factor: 1.0,
        rope_attn_factor: attn_fac,
        compress_ratio: 4,
        n_out_group: 2,
    }
}

fn run(
    disp: &MetalDispatcher,
    q: &[f32],
    n_head: usize,
    head_dim: usize,
    p: &LayerParams,
    kpath: bool,
) -> Vec<f32> {
    let s = disp.batch_scope();
    let qb = s.upload_f32(q);
    if kpath {
        s.rope_tail_q_heads_in_place_k(&qb, n_head, head_dim, p, 0, 1, false)
            .expect("k rope");
    } else {
        s.rope_tail_q_heads_in_place(&qb, n_head, head_dim, p, 0, false)
            .expect("nonk rope");
    }
    s.flush_and_read(&qb)
}

#[test]
fn rope_k_vs_nonk_attn_factor() {
    let disp = match MetalDispatcher::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip: MetalDispatcher::new failed: {e}");
            return;
        }
    };
    let n_head = 2usize;
    let head_dim = 512usize;
    let q: Vec<f32> = (0..n_head * head_dim)
        .map(|i| (i as f32 * 0.017).sin() * 0.5)
        .collect();
    for &af in &[1.0f32, 0.7829266f32] {
        let p = yarn_params(af);
        let ok = run(&disp, &q, n_head, head_dim, &p, true);
        let onk = run(&disp, &q, n_head, head_dim, &p, false);
        let (mut dot, mut na, mut nb, mut mx) = (0f64, 0f64, 0f64, 0f32);
        for j in 0..ok.len().min(onk.len()) {
            let (x, y) = (ok[j] as f64, onk[j] as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((ok[j] - onk[j]).abs());
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            f64::NAN
        };
        let kmax = ok.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let nkmax = onk.iter().fold(0f32, |a, &x| a.max(x.abs()));
        eprintln!("[ropecmp attn_fac={af}] K-vs-nonK cos={cos:.6} maxdiff={mx:.3e} K|max|={kmax:.4} nonK|max|={nkmax:.4}");
    }
}
