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

fn q8_weight(rows: usize, in_dim: u64, seed: u32) -> Vec<u8> {
    let blocks = (in_dim / 32) as usize;
    let mut w = vec![0u8; rows * blocks * 34];
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    for b in 0..rows * blocks {
        let o = b * 34;
        // d = 2^-10 as f16 (0x1400): small and finite.
        w[o] = 0x00;
        w[o + 1] = 0x14;
        for k in 0..32 {
            w[o + 2 + k] = (next() & 0xff) as u8;
        }
    }
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn run(compressed: bool) {
    run_kinds(compressed, false)
}

fn run_kinds(compressed: bool, kv_q8: bool) {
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
    let kv = if kv_q8 { q8_weight(head_dim as usize, n_embd as u64, 0x33) } else { q5k_weight(head_dim as usize, n_embd as u64, 0x33) };
    let kv_kind = if kv_q8 { PlainWeight::Q8_0 } else { PlainWeight::Q5_K };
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
            kv_kind, &kv_norm, n_embd, n_lora_q, n_head, head_dim, pos, compressed,
            eps, kv_format,
        )
        .expect("the N-row project did not run");

    let (mut nqr, mut nq, mut nkv) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..n_tokens {
        let row = &x[t * n_embd as usize..(t + 1) * n_embd as usize];
        let (qr, q, k) = bridge
            .attention_project_chain(
                row, &qa, PlainWeight::Q5_K, &qa_norm, &qb, PlainWeight::Q5_K, &kv,
                kv_kind, &kv_norm, n_embd, n_lora_q, n_head, head_dim, pos,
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
            "compressed={compressed} kv_q8={kv_q8} {name}: {} floats, {differ} differ, {finite_nonzero} finite non-zero, control {control}/{}",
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

/// The Coder export's attn_kv is Q8_0 in every layer, so the served shape is
/// Q5_K q_a/q_b with a Q8_0 kv.
#[test]
fn the_attention_project_widens_with_a_q8_0_kv_bit_for_bit() {
    run_kinds(false, true);
    run_kinds(true, true);
}

/// Timing probe, not a gate: does the N-row project amortise weight traffic?
/// The three weights live in ONE registered mapping, as the served path's do,
/// so no call copies them; GPU time comes from the bridge's own charge.
/// Run: cargo test --release -p ds4_metal --test v41_project_token_axis -- --ignored --nocapture
#[test]
#[ignore]
fn probe_the_n_row_project_against_n_single_rows() {
    let Ok(bridge) = V41Bridge::open() else { return };
    let (n_embd, n_lora_q, n_head, head_dim) = (5120u32, 1024u32, 64u32, 512u32);
    let q_dim = (n_head * head_dim) as usize;
    let qa0 = q5k_weight(n_lora_q as usize, n_embd as u64, 0x11);
    let qb0 = q5k_weight(q_dim, n_lora_q as u64, 0x22);
    let kv0 = q5k_weight(head_dim as usize, n_embd as u64, 0x33);
    // One page-aligned mapping holding all three, registered like a model file.
    let page = 16384usize;
    let round_up = |n: usize| (n + page - 1) / page * page;
    let (oa, ob, ok) = (0usize, round_up(qa0.len()), round_up(qa0.len()) + round_up(qb0.len()));
    let total = ok + round_up(kv0.len());
    let layout = std::alloc::Layout::from_size_align(total, page).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    let map: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, total) };
    map[oa..oa + qa0.len()].copy_from_slice(&qa0);
    map[ob..ob + qb0.len()].copy_from_slice(&qb0);
    map[ok..ok + kv0.len()].copy_from_slice(&kv0);
    let map: &[u8] = map;
    unsafe { bridge.register_test_mapping(map) };
    let (qa, qb, kv) = (&map[oa..oa + qa0.len()], &map[ob..ob + qb0.len()], &map[ok..ok + kv0.len()]);
    let mb = (qa.len() + qb.len() + kv.len()) as f64 / 1e6;
    let qa_norm = vec![1.0f32; n_lora_q as usize];
    let kv_norm = vec![1.0f32; head_dim as usize];
    let gpu_ms = |f: &mut dyn FnMut()| {
        bridge.reset_cost();
        let t = std::time::Instant::now();
        f();
        (bridge.cost().gpu_ns as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3)
    };
    for n_tokens in [1usize, 2, 4] {
        let x: Vec<f32> = (0..n_tokens * n_embd as usize).map(|i| ((i % 997) as f32) * 1e-3 - 0.5).collect();
        let (mut wg, mut ng, mut ww, mut nw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for round in 0..31 {
            let (g, w) = gpu_ms(&mut || {
                bridge.attention_project_n(&x, n_tokens as u32, qa, PlainWeight::Q5_K, &qa_norm, qb, PlainWeight::Q5_K, kv, PlainWeight::Q5_K, &kv_norm, n_embd, n_lora_q, n_head, head_dim, 5, false, 1e-6, 1).unwrap();
            });
            let (g2, w2) = gpu_ms(&mut || {
                for r in 0..n_tokens {
                    bridge.attention_project_chain(&x[r * n_embd as usize..(r + 1) * n_embd as usize], qa, PlainWeight::Q5_K, &qa_norm, qb, PlainWeight::Q5_K, kv, PlainWeight::Q5_K, &kv_norm, n_embd, n_lora_q, n_head, head_dim, 5, false, 1e-6, 1).unwrap();
                }
            });
            if round > 0 { wg.push(g); ng.push(g2); ww.push(w); nw.push(w2); }
        }
        for v in [&mut wg, &mut ng, &mut ww, &mut nw] { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); }
        let med = |v: &Vec<f64>| v[v.len() / 2];
        eprintln!("N={n_tokens}: GPU  N-row {:.3} ms vs {n_tokens} x single {:.3} ms, ratio {:.3}  |  wall {:.3} vs {:.3}  |  {:.1} MB weights, N-row {:.0} GB/s of weight",
            med(&wg), med(&ng), med(&wg) / med(&ng), med(&ww), med(&nw), mb, mb / med(&wg));
    }
}

/// A/B in ONE process: the token-looped Q5_K kernel against the grid-y form,
/// alternated call by call (DS4_V41_Q5K_TOK is read per dispatch), so host
/// load lands on both arms alike. Probe, not a gate.
#[test]
#[ignore]
fn probe_token_loop_against_grid_y_alternated() {
    let Ok(bridge) = V41Bridge::open() else { return };
    let (n_embd, n_lora_q, n_head, head_dim) = (5120u32, 1024u32, 64u32, 512u32);
    let q_dim = (n_head * head_dim) as usize;
    let qa0 = q5k_weight(n_lora_q as usize, n_embd as u64, 0x11);
    let qb0 = q5k_weight(q_dim, n_lora_q as u64, 0x22);
    let kv0 = q5k_weight(head_dim as usize, n_embd as u64, 0x33);
    let page = 16384usize;
    let round_up = |n: usize| (n + page - 1) / page * page;
    let (oa, ob, ok) = (0usize, round_up(qa0.len()), round_up(qa0.len()) + round_up(qb0.len()));
    let total = ok + round_up(kv0.len());
    let layout = std::alloc::Layout::from_size_align(total, page).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    let map: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(base, total) };
    map[oa..oa + qa0.len()].copy_from_slice(&qa0);
    map[ob..ob + qb0.len()].copy_from_slice(&qb0);
    map[ok..ok + kv0.len()].copy_from_slice(&kv0);
    let map: &[u8] = map;
    unsafe { bridge.register_test_mapping(map) };
    let (qa, qb, kv) = (&map[oa..oa + qa0.len()], &map[ob..ob + qb0.len()], &map[ok..ok + kv0.len()]);
    let qa_norm = vec![1.0f32; n_lora_q as usize];
    let kv_norm = vec![1.0f32; head_dim as usize];
    for n_tokens in [2usize, 4] {
        let x: Vec<f32> = (0..n_tokens * n_embd as usize).map(|i| ((i % 997) as f32) * 1e-3 - 0.5).collect();
        let mut arms: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for round in 0..61 {
            for arm in 0..3 {
                let arm = (arm + round) % 3; // rotate the order
                unsafe { std::env::set_var("DS4_V41_Q5K_TOK", if arm == 1 { "1" } else { "0" }) };
                bridge.reset_cost();
                if arm < 2 {
                    bridge.attention_project_n(&x, n_tokens as u32, qa, PlainWeight::Q5_K, &qa_norm, qb, PlainWeight::Q5_K, kv, PlainWeight::Q5_K, &kv_norm, n_embd, n_lora_q, n_head, head_dim, 5, false, 1e-6, 1).unwrap();
                } else {
                    for r in 0..n_tokens {
                        bridge.attention_project_chain(&x[r * n_embd as usize..(r + 1) * n_embd as usize], qa, PlainWeight::Q5_K, &qa_norm, qb, PlainWeight::Q5_K, kv, PlainWeight::Q5_K, &kv_norm, n_embd, n_lora_q, n_head, head_dim, 5, false, 1e-6, 1).unwrap();
                    }
                }
                if round > 0 { arms[arm].push(bridge.cost().gpu_ns as f64 / 1e6); }
            }
        }
        for v in arms.iter_mut() { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); }
        let med = |v: &Vec<f64>| v[v.len() / 2];
        let q = |v: &Vec<f64>| (v[v.len() / 4], v[3 * v.len() / 4]);
        eprintln!("N={n_tokens}: GPU median grid-y {:.3} ms {:?} | token-loop {:.3} ms {:?} | {n_tokens} x single {:.3} ms {:?} | tok/grid {:.3}, tok/single {:.3}, grid/single {:.3}",
            med(&arms[0]), q(&arms[0]), med(&arms[1]), q(&arms[1]), med(&arms[2]), q(&arms[2]),
            med(&arms[1]) / med(&arms[0]), med(&arms[1]) / med(&arms[2]), med(&arms[0]) / med(&arms[2]));
    }
    unsafe { std::env::remove_var("DS4_V41_Q5K_TOK") };
}
