//! the GPU MoE scatter `out[j] = Σ_s sel[s]·downs[s·hidden+j]` must
//! match the host weighted accumulation (same slot order → same fp32 sum). This is
//! the final resident step that lets the MoE output stay on-GPU for the layer chain.

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn check(n_sel: usize, hidden: usize) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut s = 0x5CA7_0000_1234u64 ^ ((n_sel as u64) << 20) ^ hidden as u64;
    let downs: Vec<f32> = (0..n_sel * hidden)
        .map(|_| ((lcg(&mut s) % 4000) as f32 / 1000.0) - 2.0)
        .collect();
    let sel: Vec<f32> = (0..n_sel)
        .map(|_| (lcg(&mut s) % 1000) as f32 / 1000.0)
        .collect();

    let got = d.glm_moe_scatter(&downs, &sel, hidden).expect("scatter");
    // Host reference: same slot order (0..n_sel).
    let mut want = vec![0.0f32; hidden];
    for sl in 0..n_sel {
        for j in 0..hidden {
            want[j] += sel[sl] * downs[sl * hidden + j];
        }
    }
    let mm = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let (maxulp, maxabs) = got
        .iter()
        .zip(&want)
        .fold((0i64, 0.0f32), |(mu, ma), (a, b)| {
            (
                mu.max((a.to_bits() as i64 - b.to_bits() as i64).abs()),
                ma.max((a - b).abs()),
            )
        });
    // The host `a += b*c` contracts to fma on aarch64; the GPU rounds differently, so
    // this is a TOLERANCE gate (relaxed-precision regime), not bit-identity: the value
    // must match to fp32 rounding (~1e-6), which is argmax-stable through the residual.
    let _ = maxulp;
    eprintln!(
        "[moe-scatter] n_sel={n_sel} hidden={hidden}: {mm}/{hidden} mism, max|Δ|={maxabs:.2e}"
    );
    assert!(
        maxabs < 1e-5,
        "scatter diverges by {maxabs:.2e} (>1e-5 = bug, not fp rounding)"
    );
}

#[test]
fn moe_scatter_matches_host() {
    check(8, 6144); // GLM shape
    check(9, 6144); // 8 routed + shared slot
    check(1, 256);
    check(8, 257); // non-multiple-of-256 hidden
}
