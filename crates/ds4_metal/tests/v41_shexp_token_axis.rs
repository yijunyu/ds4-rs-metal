//! Does `shared_expert_n` do N tokens in one submission, bit-for-bit equal to
//! N single-token calls -- including the SwiGLU, which is the stage the matvec
//! gates do not touch?
//!
//! The shared expert is three stages and only one of them was already known to
//! widen: gate/up/down are K-quant matvecs (gated in
//! `v41_q5k_matvec_token_axis.rs`), while the SwiGLU between them is
//! `kernel_swiglu_flat_f32`, a FLAT kernel (`src0[i]`, `src1[i]`, `dst[i]` under
//! a 1-D grid bounded by `args.ne0`). N contiguous token rows are therefore
//! `ne0 = n_ff * N` with no kernel change -- but that is a reading of the
//! source, and this is the measurement that licenses it.
//!
//! The failure this catches: if the SwiGLU's `ne0` were left at `n_ff`, the
//! first token's mid vector would be computed and the other N-1 rows would be
//! whatever the pooled buffer held. Every output float would still be finite and
//! the shapes would all be right.
//!
//! Run: cargo test --release -p ds4_metal --test v41_shexp_token_axis -- --nocapture

use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

const QK_K: u64 = 256;
const BLOCK_BYTES: u64 = 176; // Q5_K

fn q5k_weight(rows: usize, in_dim: u64, seed: u32) -> Vec<u8> {
    let blocks = (in_dim / QK_K) as usize;
    let row_bytes = (blocks as u64 * BLOCK_BYTES) as usize;
    let mut w = vec![0u8; rows * row_bytes];
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    for row in 0..rows {
        for b in 0..blocks {
            let o = row * row_bytes + b * BLOCK_BYTES as usize;
            // d = 6.10e-5 (0x0100), dmin = 5.96e-8 (0x0001, subnormal) as f16.
            //
            // Tiny ON PURPOSE, and the diagnostic test below records why. Two
            // earlier revisions of this file used larger scales; the SwiGLU
            // clamp (limit 10) then saturated every row to the same value and
            // the control measured 0 of 20480 -- an identity that agreed
            // because the chain had gone constant, not because the axis worked.
            // The single-token reference calls returned identical values for
            // four clearly different inputs, which is how the saturation was
            // found.
            w[o] = 0x00;
            w[o + 1] = 0x01;
            w[o + 2] = 0x01;
            w[o + 3] = 0x00;
            for k in 0..172 {
                w[o + 4 + k] = (next() & 0xff) as u8;
            }
        }
    }
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_shared_expert_widens_to_n_tokens_bit_for_bit() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    // The Coder export's real shared-expert shape.
    let n_embd = 5120u32;
    let n_ff = 2304u32;
    let n_tokens = 4usize;
    let clamp = 10.0f32;

    let gw = q5k_weight(n_ff as usize, n_embd as u64, 0xa1);
    let uw = q5k_weight(n_ff as usize, n_embd as u64, 0xb2);
    let dw = q5k_weight(n_embd as usize, n_ff as u64, 0xc3);

    // Distinct rows, and values that are not exactly BF16 so the rounds inside
    // the chain actually do something.
    let mut x = Vec::with_capacity(n_tokens * n_embd as usize);
    for t in 0..n_tokens {
        for d in 0..n_embd as usize {
            x.push((((d * 17 + t * 6_151) % 991) as f32 * 1.9e-3 - 0.5 + t as f32 * 0.11) * 1e-3);
        }
    }

    let wide = bridge
        .shared_expert_n(
            &gw,
            PlainWeight::Q5_K,
            &uw,
            PlainWeight::Q5_K,
            &dw,
            PlainWeight::Q5_K,
            &x,
            n_embd,
            n_ff,
            clamp,
            n_tokens as u32,
        )
        .expect("the widened shared expert did not run");

    let mut narrow = Vec::with_capacity(wide.len());
    for t in 0..n_tokens {
        narrow.extend(
            bridge
                .shared_expert(
                    &gw,
                    PlainWeight::Q5_K,
                    &uw,
                    PlainWeight::Q5_K,
                    &dw,
                    PlainWeight::Q5_K,
                    &x[t * n_embd as usize..(t + 1) * n_embd as usize],
                    n_embd,
                    n_ff,
                    clamp,
                )
                .expect("the per-token shared expert did not run"),
        );
    }
    assert_eq!(wide.len(), n_tokens * n_embd as usize);
    assert_eq!(wide.len(), narrow.len());

    let diff = bits(&wide).iter().zip(bits(&narrow).iter()).filter(|(a, b)| a != b).count();
    let finite = wide.iter().filter(|v| v.is_finite() && **v != 0.0).count();

    // The refuting class: a chain that read token 0's input for every row would
    // agree with the wide arm only if the rows were identical.
    let mut row0 = Vec::with_capacity(wide.len());
    for _ in 0..n_tokens {
        row0.extend(
            bridge
                .shared_expert(
                    &gw,
                    PlainWeight::Q5_K,
                    &uw,
                    PlainWeight::Q5_K,
                    &dw,
                    PlainWeight::Q5_K,
                    &x[..n_embd as usize],
                    n_embd,
                    n_ff,
                    clamp,
                )
                .expect("the row-0 reference did not run"),
        );
    }
    let differ_row0 = bits(&wide).iter().zip(bits(&row0).iter()).filter(|(a, b)| a != b).count();

    eprintln!(
        "shared expert token axis: {n_tokens} x {n_embd} -> {} output floats; {diff} differ from \
         {n_tokens} single-token calls; {finite} finite non-zero",
        wide.len()
    );
    eprintln!(
        "  control: {differ_row0} of {} differ from an answer that used token 0's input for all \
         {n_tokens}",
        wide.len()
    );

    assert!(
        finite > wide.len() / 2,
        "only {finite} of {} outputs are finite non-zero, so the chain did not run and any \
         agreement would be vacuous",
        wide.len()
    );
    assert_eq!(
        diff, 0,
        "{diff} of {} floats differ between one {n_tokens}-token call and {n_tokens} \
         single-token calls; the SwiGLU's ne0 or a matvec's token pitch is wrong",
        wide.len()
    );
    assert!(
        differ_row0 > wide.len() / 2,
        "the wide arm differs from a token-0-only answer in only {differ_row0} of {} floats, so \
         the token axis is barely exercised and the identity is near-vacuous",
        wide.len()
    );
}

/// The refusal, asserted rather than assumed: an N-token call on an arm without
/// a token axis must bail, not silently compute token 0 N times.
#[test]
fn the_shared_expert_refuses_n_tokens_on_an_arm_without_a_token_axis() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let n_embd = 256u32;
    let n_ff = 256u32;
    // F16 weights: correct size, and an arm that still launches one vector.
    // F32 and BF16 are now gated, so they would NOT be refused -- using one here
    // would make this test assert the opposite of what the code does.
    let gw = vec![0u8; (n_embd as usize) * (n_ff as usize) * 2];
    let x = vec![0.01f32; 2 * n_embd as usize];
    let err = bridge
        .shared_expert_n(
            &gw,
            PlainWeight::F16,
            &gw,
            PlainWeight::F16,
            &gw,
            PlainWeight::F16,
            &x,
            n_embd,
            n_ff,
            10.0,
            2,
        )
        .expect_err("an F16 chain accepted 2 tokens; it would have computed token 0 twice");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("token axis"),
        "it refused, but not for the token-axis reason: {msg}"
    );
    eprintln!("refused as intended: {msg}");
}

/// Diagnostic: are the four rows actually different? Kept as a test so the
/// answer is reproducible rather than remembered.
#[test]
fn diagnostic_are_the_rows_distinct() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (n_embd, n_ff, n_tokens) = (5120u32, 2304u32, 4usize);
    let gw = q5k_weight(n_ff as usize, n_embd as u64, 0xa1);
    let uw = q5k_weight(n_ff as usize, n_embd as u64, 0xb2);
    let dw = q5k_weight(n_embd as usize, n_ff as u64, 0xc3);
    let mut x = Vec::with_capacity(n_tokens * n_embd as usize);
    for t in 0..n_tokens {
        for d in 0..n_embd as usize {
            x.push((((d * 17 + t * 6_151) % 991) as f32 * 1.9e-3 - 0.5 + t as f32 * 0.11) * 1e-3);
        }
    }
    let wide = bridge
        .shared_expert_n(&gw, PlainWeight::Q5_K, &uw, PlainWeight::Q5_K, &dw, PlainWeight::Q5_K,
                         &x, n_embd, n_ff, 10.0, n_tokens as u32)
        .expect("wide");
    for t in 0..n_tokens {
        let o = t * n_embd as usize;
        eprintln!("row {t}: [{:.6}, {:.6}, {:.6}]", wide[o], wide[o + 1], wide[o + 2]);
    }
    let mut n1 = Vec::new();
    for t in 0..n_tokens {
        n1.extend(bridge.shared_expert(&gw, PlainWeight::Q5_K, &uw, PlainWeight::Q5_K, &dw,
            PlainWeight::Q5_K, &x[t*n_embd as usize..(t+1)*n_embd as usize], n_embd, n_ff, 10.0)
            .expect("n1"));
    }
    for t in 0..n_tokens {
        let o = t * n_embd as usize;
        eprintln!("single {t}: [{:.6}, {:.6}, {:.6}]", n1[o], n1[o + 1], n1[o + 2]);
    }
    // And how much does the INPUT vary?
    for t in 0..n_tokens {
        eprintln!("input {t}: x[0]={:.6} x[100]={:.6}", x[t*n_embd as usize], x[t*n_embd as usize+100]);
    }
}
