//! Adapter sanity: does `encode_indexed_mixed_attention` produce the SAME output
//! with `DS4_BRIDGE_MIXATTN` UNSET (our FLAT-ABI emitted `ds4_dsv4_indexed_mixed_attention_h8`)
//! as with it SET to "1" (antirez's actual bridge kernel
//! `ds4_dsv4_indexed_mixed_attention_heads8`, packed-struct ABI)?
//!
//! Both kernels are the same gather-and-flash engine over [raw SWA window | top_k
//! selected comp rows | per-head sink]. Fed IDENTICAL inputs they must agree to
//! f16/f32 K-cast rounding (cos > 0.999). A struct-packing / buffer-binding bug in
//! the bridge adapter shows as garbage (cos << 1). Gate BEFORE trusting the
//! end-to-end freegen A/B (garbage there would tell us nothing).
//!
//! Synthetic, no model. macOS-only.
#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

const N_HEAD: usize = 8;
const HEAD_DIM: usize = 512;

fn rng_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

struct Case {
    name: &'static str,
    qpos: u32,
    n_raw: u32,
    n_comp: u32,
}

/// Runs `encode_indexed_mixed_attention` with the bridge either on or off.
#[allow(clippy::too_many_arguments)]
fn run(disp: &MetalDispatcher, c: &Case, bridge: bool) -> Vec<f32> {
    if bridge {
        std::env::set_var("DS4_BRIDGE_MIXATTN", "1");
    } else {
        std::env::remove_var("DS4_BRIDGE_MIXATTN");
    }

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let raw_cap = c.n_raw.max(1);
    let raw_cap_rows = raw_cap as usize;

    let q = rng_vec(N_HEAD * HEAD_DIM, 0xA100 ^ c.qpos as u64);
    let raw = rng_vec(raw_cap_rows * HEAD_DIM, 0xA200 ^ raw_cap as u64);
    let comp = rng_vec(
        (c.n_comp.max(1) as usize) * HEAD_DIM,
        0xA300 ^ c.n_comp as u64,
    );
    let sinks = rng_vec(N_HEAD, 0xA400);

    // ratio so visible = (qpos+1)/ratio >= n_comp ⇒ every comp index attended.
    let ratio = if c.n_comp == 0 {
        4
    } else {
        ((c.qpos + 1) / c.n_comp).max(1)
    };
    let top_k = (c.n_comp as usize).max(1);
    let mut topk = vec![-1i32; top_k];
    for i in 0..c.n_comp as usize {
        topk[i] = i as i32;
    }

    let s = disp.batch_scope();
    let q_db = s.upload_f32(&q);
    let raw_db = s.upload_f32(&raw);
    let comp_db = s.upload_f32(&comp);
    let sel_db = s.upload_i32(&topk);
    let sink_db = s.upload_f32(&sinks);
    let o = s
        .encode_indexed_mixed_attention(
            &q_db,
            &raw_db,
            &comp_db,
            &sel_db,
            &sink_db,
            1,
            N_HEAD,
            HEAD_DIM,
            c.n_raw as usize,
            c.n_comp as usize,
            top_k,
            ratio,
            0,
            c.qpos,
            0,
            raw_cap,
            scale,
        )
        .expect("encode_indexed_mixed_attention");
    let out = s.flush_and_read(&o);

    std::env::remove_var("DS4_BRIDGE_MIXATTN");
    out
}

#[test]
fn bridge_heads8_matches_flat_h8() {
    let disp = match MetalDispatcher::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip: MetalDispatcher::new failed: {e}");
            return;
        }
    };

    let cases = [
        Case {
            name: "full",
            qpos: 400,
            n_raw: 128,
            n_comp: 100,
        },
        Case {
            name: "comp-only",
            qpos: 400,
            n_raw: 0,
            n_comp: 100,
        },
        Case {
            name: "raw-only",
            qpos: 400,
            n_raw: 128,
            n_comp: 0,
        },
        Case {
            name: "near-129",
            qpos: 129,
            n_raw: 128,
            n_comp: 32,
        },
    ];

    let mut worst_cos_all = 1.0f64;
    for c in &cases {
        let flat = run(&disp, c, false);
        let brdg = run(&disp, c, true);
        assert_eq!(flat.len(), N_HEAD * HEAD_DIM);
        assert_eq!(brdg.len(), N_HEAD * HEAD_DIM);

        let mut worst_cos = 1.0f64;
        let mut worst_d = 0.0f32;
        for hd in 0..N_HEAD {
            let base = hd * HEAD_DIM;
            let a = &flat[base..base + HEAD_DIM];
            let b = &brdg[base..base + HEAD_DIM];
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            let mut maxd = 0.0f32;
            for d in 0..HEAD_DIM {
                maxd = maxd.max((a[d] - b[d]).abs());
                dot += a[d] as f64 * b[d] as f64;
                na += (a[d] as f64).powi(2);
                nb += (b[d] as f64).powi(2);
            }
            let cos = if na > 0.0 && nb > 0.0 {
                dot / (na.sqrt() * nb.sqrt())
            } else {
                1.0
            };
            worst_cos = worst_cos.min(cos);
            worst_d = worst_d.max(maxd);
        }
        eprintln!(
            "[bridge-vs-flat] {:10} qpos={:4} n_raw={:3} n_comp={:3}: worst_cos={:.6} worst_max|Δ|={:.3e}",
            c.name, c.qpos, c.n_raw, c.n_comp, worst_cos, worst_d,
        );
        worst_cos_all = worst_cos_all.min(worst_cos);
    }
    eprintln!("[bridge-vs-flat] SUMMARY worst_cos across all cases = {worst_cos_all:.6}");
    assert!(
        worst_cos_all > 0.999,
        "bridge heads8 adapter diverges from flat h8 on identical inputs: worst_cos={worst_cos_all:.6} \
         (struct-packing / buffer-binding bug)"
    );
}
