//! The grouped attention-output fallback must compute what the fused kernel does.
//!
//! `attention_output_low_q8` is the one stage in `v41_step::decode_step` with
//! genuinely two paths: it reads Q8_0 only, so a K-quant export takes eight
//! grouped matvecs instead. That fallback encodes an understanding of the fused
//! kernel's layout — eight groups, each mapping its own 4096-slice of the 32768
//! head floats to 1024 outputs, over a group-major weight — and an understanding
//! is not a measurement.
//!
//! So this measures it, on a Q8_0 weight where BOTH paths can run. If they agree
//! the layout is right, and the K-quant path inherits that; if they do not, the
//! K-quant path has been computing a different linear map and nothing else would
//! have said so, because no reference exists for a K-quant attention output.
#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

const GROUP_DIM: usize = 4096; // n_head * head_dim / n_out_group = 64 * 512 / 8
const RANK: usize = 1024; // n_lora_o
const GROUPS: usize = 8; // n_out_group
const Q8_BLOCK: usize = 34; // d(half) + 32 int8

struct Rng(u64);
impl Rng {
    fn n(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn unit(&mut self) -> f32 { (self.n() as f32 / u32::MAX as f32) * 2.0 - 1.0 }
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = (b & 0x7f_ffff) >> 13;
    if e <= 0 { return sign; }
    if e >= 31 { e = 30; }
    sign | ((e as u16) << 10) | m as u16
}

/// `GROUPS * RANK` rows of `GROUP_DIM` Q8_0 weights, group-major.
fn weight(rng: &mut Rng) -> Vec<u8> {
    let row_bytes = GROUP_DIM / 32 * Q8_BLOCK;
    let mut v = vec![0u8; GROUPS * RANK * row_bytes];
    for blk in v.chunks_mut(Q8_BLOCK) {
        blk[0..2].copy_from_slice(&f32_to_f16(0.01 + 0.005 * rng.unit().abs()).to_le_bytes());
        for i in 2..Q8_BLOCK {
            blk[i] = (rng.n() & 0xff) as u8;
        }
    }
    v
}

#[test]
fn the_grouped_fallback_matches_the_fused_q8_0_kernel() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    let mut r = Rng(0x0a7e_0f11_5e7a_1dea);
    let w = weight(&mut r);
    let heads: Vec<f32> = (0..GROUPS * GROUP_DIM).map(|_| r.unit() * 0.1).collect();
    assert_eq!(heads.len(), 32_768, "the head vector is not n_head x head_dim");

    let fused = bridge
        .attention_output_low_q8(&w, GROUP_DIM as u32, RANK as u32, GROUPS as u32, &heads, true)
        .expect("the fused Q8_0 low projection");
    assert_eq!(fused.len(), GROUPS * RANK, "the fused output is the wrong width");

    // The fallback, exactly as `decode_step` builds it.
    let row_bytes = GROUP_DIM / 32 * Q8_BLOCK;
    let stride = RANK * row_bytes;
    let mut grouped = Vec::with_capacity(GROUPS * RANK);
    for gi in 0..GROUPS {
        let mut part = bridge
            .matmul_plain_round(
                &w[gi * stride..(gi + 1) * stride],
                PlainWeight::Q8_0,
                GROUP_DIM as u32,
                RANK as u32,
                &heads[gi * GROUP_DIM..(gi + 1) * GROUP_DIM],
            )
            .expect("a grouped matvec");
        grouped.append(&mut part);
    }
    assert_eq!(grouped.len(), fused.len());

    let scale = fused.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30) as f64;
    let worst = grouped
        .iter()
        .zip(&fused)
        .fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()))
        / scale;
    let exact = grouped.iter().zip(&fused).filter(|(a, b)| a == b).count();
    eprintln!(
        "grouped vs fused: worst relative {worst:.3e}, {exact}/{} bit-identical (max |v| {scale:.4})",
        fused.len()
    );
    assert!(
        worst < 1e-5,
        "the grouped fallback computes a different map from the fused kernel: {worst:.3e}"
    );
    // Anti-vacuity: two all-zero vectors would agree perfectly.
    assert!(
        fused.iter().any(|v| *v != 0.0 && v.is_finite()),
        "the fused path produced nothing, so the agreement proves nothing"
    );

    // And the control that pins the LAYOUT rather than the arithmetic: feeding
    // group 1's slice to group 0's weight must disagree. Without it, a fallback
    // that read the same group eight times would still match a fused kernel
    // that did the same.
    let swapped = bridge
        .matmul_plain_round(
            &w[0..stride],
            PlainWeight::Q8_0,
            GROUP_DIM as u32,
            RANK as u32,
            &heads[GROUP_DIM..2 * GROUP_DIM],
        )
        .expect("a mismatched group");
    let moved = swapped
        .iter()
        .zip(&fused[..RANK])
        .fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()))
        / scale;
    eprintln!("control: group 0's weight over group 1's heads differs by {moved:.3e}");
    assert!(moved > 1e-3, "the groups are indistinguishable, so this test cannot see a mix-up");
}

/// Batching the eight groups into one command buffer must not change a number.
///
/// `matmul_qk_grouped` exists because encoding them separately was the largest
/// single site in the per-token command-buffer census (320 a token, 17%, eight a
/// layer where the fused Q8_0 path is one). It moves only WHERE the dispatches
/// are encoded, so the result has to be bit-identical to the loop — and "has to
/// be" is exactly the kind of claim that wants a test, because a shared command
/// buffer is also how one group's write races another's read.
#[test]
fn batching_the_groups_into_one_command_buffer_changes_nothing() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    // Q6_K, the type UD-IQ1_S uses for 27 of 40 layers' attention output.
    const Q6K_BLOCK: usize = 210;
    let row_bytes = GROUP_DIM / 256 * Q6K_BLOCK;
    let stride = RANK * row_bytes;
    let mut r = Rng(0x6b17_d1f2_e12c_4247);
    let mut w = vec![0u8; GROUPS * stride];
    for blk in w.chunks_mut(Q6K_BLOCK) {
        for i in 0..Q6K_BLOCK - 2 {
            blk[i] = (r.n() & 0xff) as u8;
        }
        blk[Q6K_BLOCK - 2..]
            .copy_from_slice(&f32_to_f16(0.02 + 0.01 * r.unit().abs()).to_le_bytes());
    }
    let heads: Vec<f32> = (0..GROUPS * GROUP_DIM).map(|_| r.unit() * 0.1).collect();

    // The loop this replaced.
    let mut looped = Vec::with_capacity(GROUPS * RANK);
    for gi in 0..GROUPS {
        let mut part = bridge
            .matmul_plain_round(
                &w[gi * stride..(gi + 1) * stride],
                PlainWeight::Q6_K,
                GROUP_DIM as u32,
                RANK as u32,
                &heads[gi * GROUP_DIM..(gi + 1) * GROUP_DIM],
            )
            .expect("a grouped matvec");
        looped.append(&mut part);
    }

    let batched = bridge
        .matmul_qk_grouped(
            &w,
            GgmlType::Q6_K,
            GROUPS as u32,
            GROUP_DIM as u32,
            RANK as u32,
            &heads,
            true,
        )
        .expect("the batched grouped projection");

    assert_eq!(batched.len(), looped.len());
    let exact = batched.iter().zip(&looped).filter(|(a, b)| a == b).count();
    eprintln!("batched vs looped: {exact}/{} bit-identical", looped.len());
    assert_eq!(
        exact,
        looped.len(),
        "batching changed {} of {} values, so the groups are not independent in one \
         command buffer as assumed",
        looped.len() - exact,
        looped.len()
    );
    // Anti-vacuity: both must have computed something.
    assert!(
        batched.iter().any(|v| *v != 0.0 && v.is_finite()),
        "the batched projection produced nothing"
    );
    // And one command buffer, not eight: the whole reason it exists.
    bridge.reset_cost();
    let _ = bridge
        .matmul_qk_grouped(
            &w,
            GgmlType::Q6_K,
            GROUPS as u32,
            GROUP_DIM as u32,
            RANK as u32,
            &heads,
            true,
        )
        .expect("again, counted");
    let c = bridge.cost();
    eprintln!("one grouped projection costs {} command buffer(s)", c.command_buffers);
    assert_eq!(
        c.command_buffers, 1,
        "a grouped projection took {} command buffers, not 1",
        c.command_buffers
    );
}
