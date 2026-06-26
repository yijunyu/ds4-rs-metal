//! Gate for the resident indexer-score lever: the single-query-row score read
//! straight off the resident idx_k ring must be BIT-IDENTICAL to the old square
//! indexer-score kernel's last row (with an all-1 causal mask) — same f32 values,
//! same Σ_h relu(Σ_d) order. No-model: directly-built random q/idx_k/weights.

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn rnd(s: &mut u64) -> f32 {
    ((lcg(s) % 4000) as f32 / 1000.0) - 2.0
}

fn check(n_heads: usize, hd: usize, n_kv: usize) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut s =
        0xA11CE_5C0_7E5D_0FF5u64 ^ ((n_kv as u64) << 20) ^ ((n_heads as u64) << 8) ^ hd as u64;

    let q: Vec<f32> = (0..n_heads * hd).map(|_| rnd(&mut s)).collect();
    let idx_k: Vec<f32> = (0..n_kv * hd).map(|_| rnd(&mut s)).collect();
    let weights: Vec<f32> = (0..n_heads).map(|_| rnd(&mut s)).collect();

    // Path A: the old square kernel, last row, all-1 mask.
    let last = n_kv - 1;
    let mut q_sq = vec![0.0f32; n_kv * n_heads * hd];
    q_sq[last * n_heads * hd..last * n_heads * hd + n_heads * hd].copy_from_slice(&q);
    let mut w_sq = vec![0.0f32; n_kv * n_heads];
    w_sq[last * n_heads..last * n_heads + n_heads].copy_from_slice(&weights);
    let mut mask = vec![0u8; n_kv * n_kv];
    for t in 0..n_kv {
        mask[last * n_kv + t] = 1;
    }
    let scores_sq = d
        .glm_indexer_score(&q_sq, &idx_k, &w_sq, &mask, n_kv, n_heads, hd)
        .expect("square indexer score");
    let row_a = &scores_sq[last * n_kv..last * n_kv + n_kv];

    // Path B: resident single-row score off the ring.
    let idx_k_db = d.resident_f32(&idx_k);
    let row_b = d
        .glm_indexer_score_row_resident(&q, &weights, &idx_k_db, n_kv, n_heads, hd)
        .expect("resident row indexer score");

    assert_eq!(row_a.len(), row_b.len());
    let mismatch = row_a
        .iter()
        .zip(&row_b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[indexer-row] n_heads={n_heads} hd={hd} n_kv={n_kv}: {mismatch}/{} bit-mismatches",
        row_a.len()
    );
    assert_eq!(mismatch, 0, "resident-row indexer score != square last row");
}

#[test]
fn indexer_score_row_bit_identical() {
    check(4, 16, 64);
    check(8, 32, 100);
    // GLM-ish: index_n_heads with the production index_head_dim, longer context.
    check(64, 128, 200);
}
