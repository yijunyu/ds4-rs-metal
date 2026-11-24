//! Does `attention_project_n` project N token rows in one submission,
//! bit-for-bit equal to N single-row `attention_project_chain` calls?
//!
//! CRSI round 6 (flashrsi/v41-flash-decode/predictions/round6.md): the batched
//! walk shares no attention weight traffic because every projection launches a
//! one-vector grid. The N-row chain reads each weight once for all rows. Three
//! stages are new on a token axis here -- the two row-wise RMS norms
//! (`encode_rms_norm_mul_rows`), the ropes over N x heads, and the N-row KV
//! quantize -- and this is the measurement that licenses them.
//!
//! The control: every row's output must differ from row 0's, or the identity is
//! vacuous (a chain that went constant agrees with itself).
//!
//! Run: cargo test --release -p ds4_metal --test v41_project_token_axis -- --nocapture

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
            // d = 6.10e-5, dmin = 5.96e-8 as f16: small, finite, non-saturating.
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

fn run(compressed: bool) {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let (n_embd, n_lora_q, n_head, head_dim) = (5120u32, 1024u32, 64u32, 512u32);
    let (pos, eps, kv_format) = (37u32, 1e-6f32, 1u32);
    let n_tokens = 4usize;
    let q_dim = (n_head * head_dim) as usize;

    let qa = q5k_weight(n_lora_q as usize, n_embd as u64, 0x11);
    let qb = q5k_weight(q_dim, n_lora_q as u64, 0x22);
    let kv = q5k_weight(head_dim as usize, n_embd as u64, 0x33);
    let qa_norm: Vec<f32> = (0..n_lora_q).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let kv_norm: Vec<f32> = (0..head_dim).map(|i| 0.75 + (i % 5) as f32 * 0.05).collect();

    let mut x = Vec::with_capacity(n_tokens * n_embd as usize);
    for t in 0..n_tokens {
        for d in 0..n_embd as usize {
            x.push(((d * 13 + t * 4_099) % 1_009) as f32 * 1.7e-3 - 0.8 + t as f32 * 0.07);
        }
    }

    let (wqr, wq, wkv) = bridge
        .attention_project_n(
            &x, n_tokens as u32, &qa, PlainWeight::Q5_K, &qa_norm, &qb, PlainWeight::Q5_K, &kv,
            PlainWeight::Q5_K, &kv_norm, n_embd, n_lora_q, n_head, head_dim, pos, compressed,
            eps, kv_format,
        )
        .expect("the N-row project did not run");

    let (mut nqr, mut nq, mut nkv) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..n_tokens {
        let row = &x[t * n_embd as usize..(t + 1) * n_embd as usize];
        let (qr, q, k) = bridge
            .attention_project_chain(
                row, &qa, PlainWeight::Q5_K, &qa_norm, &qb, PlainWeight::Q5_K, &kv,
                PlainWeight::Q5_K, &kv_norm, n_embd, n_lora_q, n_head, head_dim, pos,
                compressed, eps, kv_format,
            )
            .expect("the single-row project did not run");
        nqr.extend(qr);
        nq.extend(q);
        nkv.extend(k);
    }

    for (name, wide, narrow, len) in [
        ("qr", &wqr, &nqr, n_lora_q as usize),
        ("q", &wq, &nq, q_dim),
        ("kv", &wkv, &nkv, head_dim as usize),
    ] {
        assert_eq!(wide.len(), narrow.len(), "{name}: lengths");
        let differ = bits(wide).iter().zip(bits(narrow)).filter(|(a, b)| **a != *b).count();
        let finite_nonzero = wide.iter().filter(|v| v.is_finite() && **v != 0.0).count();
        // Control: rows 1..N against row 0 of the narrow answer.
        let mut control = 0usize;
        for t in 1..n_tokens {
            control += (0..len).filter(|&i| narrow[t * len + i].to_bits() != narrow[i].to_bits()).count();
        }
        eprintln!(
            "compressed={compressed} {name}: {} floats, {differ} differ, {finite_nonzero} finite non-zero, control {control}/{}",
            wide.len(),
            (n_tokens - 1) * len
        );
        assert_eq!(differ, 0, "{name}: the N-row chain disagrees with N single-row calls");
        assert!(finite_nonzero * 2 > wide.len(), "{name}: mostly zero or non-finite -- vacuous");
        assert!(control * 2 > (n_tokens - 1) * len, "{name}: rows barely differ -- vacuous identity");
    }
}

#[test]
fn the_attention_project_widens_to_n_tokens_bit_for_bit() {
    run(false);
}

#[test]
fn the_attention_project_widens_to_n_tokens_bit_for_bit_compressed() {
    run(true);
}
