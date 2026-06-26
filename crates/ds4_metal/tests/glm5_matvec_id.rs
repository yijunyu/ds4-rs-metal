//! Phase 3 gate for the GPU-resident MoE: the EXPERT-INDEXED batched matvec
//! (`glm_matvec_iq2_xxs_id`) — all selected experts in ONE dispatch, reading the
//! full expert tensor at `inds[s]`'s offset — must be BIT-IDENTICAL to running the
//! per-expert `glm_matvec_iq2_xxs` on each selected expert's slice (same block-
//! strided inner + reduction; only the dispatch granularity changes). This is what
//! lets the decode MoE collapse 8 per-expert dispatches into one while staying exact.

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn check(n_experts: usize, d_out: usize, n_blk: usize, sel: &[i32]) {
    let d = MetalDispatcher::new().expect("metal init");
    let d_in = n_blk * 256;
    let blk = 66usize; // IQ2_XXS block bytes
    let estride = d_out * n_blk * blk; // one expert's weight bytes
    let mut s = 0x1D2_0000_9999u64 ^ ((n_experts as u64) << 20) ^ (d_out as u64);

    // Full expert tensor: valid IQ2_XXS blocks (f16 super-scale forced small+positive).
    let mut full = vec![0u8; n_experts * estride];
    for b in full.chunks_mut(blk) {
        let exp = 0x0Cu16 + (lcg(&mut s) as u16 & 3);
        let man = lcg(&mut s) as u16 & 0x3ff;
        let hv = (exp << 10) | man;
        b[0] = hv as u8;
        b[1] = (hv >> 8) as u8;
        for x in &mut b[2..] {
            *x = lcg(&mut s) as u8;
        }
    }
    let x: Vec<f32> = (0..d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();

    // Indexed batched (shared x → x_stride 0).
    let got = d
        .glm_matvec_iq2_xxs_id(&full, &x, sel, d_out, 0)
        .expect("id matvec");

    // Reference: per-expert on each selected slice.
    let mut want = Vec::with_capacity(sel.len() * d_out);
    for &e in sel {
        let slice = &full[e as usize * estride..(e as usize + 1) * estride];
        let row = d.glm_matvec_iq2_xxs(slice, &x, d_out).expect("per-expert");
        want.extend_from_slice(&row);
    }

    assert_eq!(got.len(), want.len());
    let mm = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[iq2xxs-id] n_exp={n_experts} d_out={d_out} n_blk={n_blk} sel={sel:?}: {mm}/{} bit-mismatches",
        got.len()
    );
    assert_eq!(mm, 0, "indexed matvec not bit-identical to per-expert");
}

#[test]
fn iq2_xxs_id_bit_identical() {
    // GLM-shaped: 256 experts, 8 selected, inter=1536 (n_blk=6), hidden=6144.
    check(256, 1536, 24, &[3, 17, 42, 88, 100, 155, 200, 250]);
    check(256, 6144, 6, &[0, 1, 2, 3, 250, 251, 254, 255]);
    // Small + unsorted selection (order must be preserved slot-for-slot).
    check(32, 512, 2, &[5, 0, 31, 12]);
    check(16, 256, 1, &[15, 8, 0]);
}

/// Generic block-strided-type check: `blk` bytes/block, `indexed`/`per_expert`
/// dispatch closures. Random valid blocks (f16 super-scale forced small+positive).
fn check_ty(
    tag: &str,
    n_experts: usize,
    d_out: usize,
    n_blk: usize,
    blk: usize,
    sel: &[i32],
    indexed: impl Fn(&MetalDispatcher, &[u8], &[f32], &[i32], usize, usize) -> anyhow::Result<Vec<f32>>,
    per_expert: impl Fn(&MetalDispatcher, &[u8], &[f32], usize) -> anyhow::Result<Vec<f32>>,
) {
    let d = MetalDispatcher::new().expect("metal init");
    let d_in = n_blk * 256;
    let estride = d_out * n_blk * blk;
    let mut s = 0xB10C_0000_7777u64 ^ ((blk as u64) << 24) ^ (d_out as u64);
    let mut full = vec![0u8; n_experts * estride];
    for b in full.chunks_mut(blk) {
        let exp = 0x0Cu16 + (lcg(&mut s) as u16 & 3);
        let hv = (exp << 10) | (lcg(&mut s) as u16 & 0x3ff);
        b[0] = hv as u8;
        b[1] = (hv >> 8) as u8;
        for x in &mut b[2..] {
            *x = lcg(&mut s) as u8;
        }
    }
    let x: Vec<f32> = (0..d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let got = indexed(&d, &full, &x, sel, d_out, 0).expect("indexed");
    let mut want = Vec::with_capacity(sel.len() * d_out);
    for &e in sel {
        let slice = &full[e as usize * estride..(e as usize + 1) * estride];
        want.extend_from_slice(&per_expert(&d, slice, &x, d_out).expect("per-expert"));
    }
    let mm = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[{tag}-id] d_out={d_out} n_blk={n_blk} sel={sel:?}: {mm}/{} bit-mismatches",
        got.len()
    );
    assert_eq!(
        mm, 0,
        "{tag} indexed matvec not bit-identical to per-expert"
    );
}

#[test]
fn iq1_s_id_bit_identical() {
    let sel = [3i32, 17, 42, 88, 100, 155, 200, 250];
    check_ty(
        "iq1s",
        256,
        1536,
        24,
        50,
        &sel,
        MetalDispatcher::glm_matvec_iq1_s_id,
        MetalDispatcher::glm_matvec_iq1_s,
    );
    check_ty(
        "iq1s",
        64,
        512,
        2,
        50,
        &[5, 0, 31, 12],
        MetalDispatcher::glm_matvec_iq1_s_id,
        MetalDispatcher::glm_matvec_iq1_s,
    );
}

#[test]
fn iq3_xxs_id_bit_identical() {
    let sel = [0i32, 1, 2, 3, 250, 251, 254, 255];
    check_ty(
        "iq3xxs",
        256,
        6144,
        6,
        98,
        &sel,
        MetalDispatcher::glm_matvec_iq3_xxs_id,
        MetalDispatcher::glm_matvec_iq3_xxs,
    );
    check_ty(
        "iq3xxs",
        32,
        256,
        1,
        98,
        &[15, 8, 0],
        MetalDispatcher::glm_matvec_iq3_xxs_id,
        MetalDispatcher::glm_matvec_iq3_xxs,
    );
}

/// Per-slot input (the DOWN path): x_stride = d_in, each expert slot reads its own
/// `x[s·d_in..]` segment. Bit-identical to per-expert on `(slice, x_slot)`.
#[test]
fn iq3_xxs_id_per_slot() {
    let d = MetalDispatcher::new().expect("metal init");
    let (n_experts, d_out, n_blk, blk) = (64usize, 256usize, 2usize, 98usize);
    let d_in = n_blk * 256;
    let estride = d_out * n_blk * blk;
    let sel = [5i32, 0, 31, 12];
    let mut s = 0xDEED_1234_5678u64;
    let mut full = vec![0u8; n_experts * estride];
    for b in full.chunks_mut(blk) {
        let exp = 0x0Cu16 + (lcg(&mut s) as u16 & 3);
        let hv = (exp << 10) | (lcg(&mut s) as u16 & 0x3ff);
        b[0] = hv as u8;
        b[1] = (hv >> 8) as u8;
        for x in &mut b[2..] {
            *x = lcg(&mut s) as u8;
        }
    }
    let xs: Vec<f32> = (0..sel.len() * d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let got = d
        .glm_matvec_iq3_xxs_id(&full, &xs, &sel, d_out, d_in)
        .expect("per-slot id");
    let mut want = Vec::new();
    for (si, &e) in sel.iter().enumerate() {
        let slice = &full[e as usize * estride..(e as usize + 1) * estride];
        let xslot = &xs[si * d_in..si * d_in + d_in];
        want.extend_from_slice(
            &d.glm_matvec_iq3_xxs(slice, xslot, d_out)
                .expect("per-expert"),
        );
    }
    let mm = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[iq3xxs-id-perslot] sel={sel:?}: {mm}/{} bit-mismatches",
        got.len()
    );
    assert_eq!(
        mm, 0,
        "per-slot indexed down not bit-identical to per-expert"
    );
}
