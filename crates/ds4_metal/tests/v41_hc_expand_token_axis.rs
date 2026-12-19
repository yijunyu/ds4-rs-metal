//! Does `kernel_dsv4_hc_expand4` really do N tokens, bit-for-bit equal to N
//! single-token dispatches?
//!
//! Rows 61, 63 and 67 concluded from source that the tail widening is host
//! arithmetic: the kernel already computes `n_elem = n_embd * n_tokens` and
//! indexes every input through a per-token stride, while `encode_hc_expand`
//! hardcodes `n_tokens: 1` and launches one row's worth of grid. Row 117 then
//! showed by intervention that the per-slot tail is the whole of the four-slot
//! batched walk's extra 320 command buffers. So the widening is the next
//! increment -- and every one of those three rows says it must be gated by
//! comparing the model's own output, not by a length assert.
//!
//! **This test is the gate's first half, and it needs no model.** It drives the
//! kernel directly at N=4 and compares every output bit against four
//! single-token dispatches of the same kernel on the same rows. If the stride
//! table and the per-token row layout are what rows 63/67 claim, the two are
//! identical. If the `post`/`comb` rows are laid out in the wrong order the
//! kernel still runs and still writes plausible floats -- which is exactly the
//! failure a length check cannot see, and why this compares bits.
//!
//! It is deliberately NOT in `v41_step`: the primitive is proven here first, so
//! that when the caller is rewired a failure means the caller.
//!
//! Run: cargo test --release -p ds4_metal --test v41_hc_expand_token_axis -- --nocapture

use ds4_metal::v41_bridge::{V41Bridge, HcExpandArgs};
use metal::{MTLResourceOptions, MTLSize};

/// The residual width this kernel is actually used on in this model.
const N_EMBD: u32 = 5120;
const N_HC: u32 = 4;

fn mix_hc() -> usize {
    2 * N_HC as usize + (N_HC * N_HC) as usize // 24
}

/// The row-0 `post` and `comb` pointers, as `encode_hc_expand` binds them.
const POST_OFF: u64 = N_HC as u64 * 4; // 16
const COMB_OFF: u64 = 2 * N_HC as u64 * 4; // 32

/// One HC-expand dispatch. `n_tokens` rows, `n_embd` each.
///
/// The argument table is the one `v41_bridge::encode_hc_expand` builds, with
/// only the two scalars rows 67 names changed: `n_tokens` and the element count
/// that drives the grid. Every stride keeps its row-0 value, which works only
/// because the buffers are laid out contiguously per token -- that is the claim
/// under test.
fn expand(
    bridge: &V41Bridge,
    block: &[f32],
    residual: &[f32],
    split: &[f32],
    n_tokens: u32,
) -> Vec<f32> {
    let device = bridge.device();
    let pso = bridge.pipeline("kernel_dsv4_hc_expand4").expect("hc expand4");
    let shared = MTLResourceOptions::StorageModeShared;
    let mk = |v: &[f32]| {
        let b = device.new_buffer((v.len() * 4) as u64, shared);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.contents() as *mut u8, v.len() * 4);
        }
        b
    };
    let bbuf = mk(block);
    let rbuf = mk(residual);
    let sbuf = mk(split);
    let n_out = N_HC as usize * N_EMBD as usize * n_tokens as usize;
    let obuf = device.new_buffer((n_out * 4) as u64, shared);

    let mix = mix_hc();
    let args = HcExpandArgs {
        n_embd: N_EMBD as i64,
        n_hc: N_HC as i64,
        n_tokens: n_tokens as i64,
        nb_block0: 4,
        nb_block1: N_EMBD as u64 * 4,
        nb_add0: 4,
        nb_add1: N_EMBD as u64 * 4,
        nb_res0: 4,
        nb_res1: N_EMBD as u64 * 4,
        nb_res2: N_HC as u64 * N_EMBD as u64 * 4,
        nb_post0: 4,
        nb_post1: mix as u64 * 4,
        nb_comb0: 4,
        nb_comb1: N_HC as u64 * 4,
        nb_comb2: mix as u64 * 4,
        nb0: 4,
        nb1: N_EMBD as u64 * 4,
        nb2: N_HC as u64 * N_EMBD as u64 * 4,
        has_add: 0,
        round_bf16: 0,
        round_block_in: 0,
    };

    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(
        0,
        std::mem::size_of::<HcExpandArgs>() as u64,
        &args as *const HcExpandArgs as *const _,
    );
    enc.set_buffer(1, Some(&bbuf), 0);
    enc.set_buffer(2, Some(&rbuf), 0);
    enc.set_buffer(3, Some(&sbuf), POST_OFF);
    enc.set_buffer(4, Some(&sbuf), COMB_OFF);
    enc.set_buffer(5, Some(&bbuf), 0);
    enc.set_buffer(6, Some(&obuf), 0);
    // `n_elem = n_embd * n_tokens`, exactly as the kernel computes it.
    let n_elem = N_EMBD as u64 * n_tokens as u64;
    let nth = n_elem.min(256).max(1);
    let n_tg = (n_elem + nth - 1) / nth;
    enc.dispatch_thread_groups(MTLSize::new(n_tg, 1, 1), MTLSize::new(nth, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(
        cb.status(),
        metal::MTLCommandBufferStatus::Completed,
        "the HC expand buffer did not complete"
    );
    let mut out = vec![0.0f32; n_out];
    unsafe {
        std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, out.as_mut_ptr(), n_out);
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_hc_expand_widens_to_n_tokens_bit_for_bit() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let n_tokens = 4usize;
    let n_embd = N_EMBD as usize;
    let hc = N_HC as usize;
    let mix = mix_hc();

    // One row per token, each DISTINCT so a stride error cannot alias to the
    // right answer: if the kernel read token 0's row for every token, three of
    // the four outputs would match and one coincidentally would.
    let mut block = Vec::with_capacity(n_tokens * n_embd);
    let mut residual = Vec::with_capacity(n_tokens * hc * n_embd);
    let mut split = Vec::with_capacity(n_tokens * mix);
    for t in 0..n_tokens {
        for d in 0..n_embd {
            block.push((d as f32) * 1e-3 + t as f32 * 0.25);
        }
        for h in 0..hc {
            for d in 0..n_embd {
                residual.push((h as f32) * 0.5 - (d as f32) * 1e-4 + t as f32 * 0.125);
            }
        }
        // The per-token row is [n_hc unused | post n_hc | comb n_hc*n_hc],
        // contiguous, which is what the fixed row-0 offsets plus the per-token
        // stride require.
        for _ in 0..hc {
            split.push(0.0); // read by `hc_weighted_sum_split`, not by this kernel
        }
        for h in 0..hc {
            split.push(0.75 + 0.1 * h as f32 + 0.01 * t as f32); // post
        }
        for a in 0..hc * hc {
            split.push(0.02 * (a as f32 + 1.0) + 0.005 * t as f32); // comb
        }
        assert_eq!(
            split.len(),
            (t + 1) * mix,
            "row {t} did not lay out as one contiguous {mix}-float row"
        );
    }

    // The wide arm: one dispatch for four tokens.
    let wide = expand(&bridge, &block, &residual, &split, n_tokens as u32);

    // The narrow arm: four dispatches, one token each, on the same rows.
    let mut narrow = Vec::with_capacity(wide.len());
    for t in 0..n_tokens {
        let b = &block[t * n_embd..(t + 1) * n_embd];
        let r = &residual[t * hc * n_embd..(t + 1) * hc * n_embd];
        let s = &split[t * mix..(t + 1) * mix];
        narrow.extend(expand(&bridge, b, r, s, 1));
    }

    assert_eq!(wide.len(), narrow.len());
    assert_eq!(
        wide.len(),
        n_tokens * hc * n_embd,
        "the wide arm produced the wrong number of floats"
    );

    let diff = bits(&wide)
        .iter()
        .zip(bits(&narrow).iter())
        .filter(|(a, b)| a != b)
        .count();
    let nonzero = wide.iter().filter(|x| x.is_finite() && **x != 0.0).count();

    eprintln!(
        "hc expand token axis: N={n_tokens} x {n_embd} floats -> {} output floats; \
         {diff} differ from {n_tokens} single-token dispatches; {nonzero} finite non-zero \
         (a kernel that silently did nothing would print 0 here)",
        wide.len()
    );

    // A vacuous pass guard: if the kernel refused (n_hc mismatch, or a grid that
    // covered nothing) every output would be zero and the two arms would agree
    // on all of them without either having computed anything.
    assert!(
        nonzero > wide.len() / 2,
        "only {nonzero} of {} outputs are finite non-zero, so the expand did not run and \
         agreement would be vacuous",
        wide.len()
    );
    assert_eq!(
        diff, 0,
        "{diff} of {} floats differ between one {n_tokens}-token dispatch and {n_tokens} \
         single-token dispatches; the per-token strides and the contiguous row layout do not \
         agree with what the kernel reads",
        wide.len()
    );

    // THE REFUTING CLASS, and it is what makes the equality above mean anything.
    // A kernel that ignored the token axis and read row 0 for every token would
    // still agree with itself, so "wide == narrow" is only evidence if a
    // row-0-only answer would have DISAGREED. Compare the wide arm against four
    // dispatches that all use token 0's rows: if the two were equal, the
    // equality above would be a tautology about a kernel that does one token.
    let mut row0_only = Vec::with_capacity(wide.len());
    for _ in 0..n_tokens {
        row0_only.extend(expand(
            &bridge,
            &block[..n_embd],
            &residual[..hc * n_embd],
            &split[..mix],
            1,
        ));
    }
    let differ_from_row0 = bits(&wide)
        .iter()
        .zip(bits(&row0_only).iter())
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "  control: {differ_from_row0} of {} floats differ from an answer that used token 0's \
         rows for all {n_tokens} (it must be > 0, or the axis is not being exercised)",
        wide.len()
    );
    assert!(
        differ_from_row0 > wide.len() / 2,
        "the wide arm differs from a row-0-only answer in only {differ_from_row0} of {} floats, \
         so the token axis is barely being exercised and the identity above is close to vacuous",
        wide.len()
    );
}

/// The CALLER, not the kernel: `round_then_expand_n` must equal N calls to
/// `round_then_expand` — including the BF16 round, which is the stage the kernel
/// test above does not exercise.
///
/// This is the gate rows 63/67 asked for, because the round is where a widening
/// fails quietly: `encode_bf16` is handed a length, and a length left at one
/// row would round only token 0 while the expand happily wrote all N. Every
/// output float would still be finite and plausible, and only a bitwise
/// comparison against the per-token path catches it.
#[test]
fn the_round_then_expand_caller_widens_bit_for_bit() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let n_tokens = 4usize;
    let n_embd = N_EMBD as usize;
    let hc = N_HC as usize;
    let mix = mix_hc();

    // Values that are NOT exactly representable in BF16, so the round is a real
    // operation on every float and a skipped round cannot hide behind exactness.
    let mut block = Vec::with_capacity(n_tokens * n_embd);
    let mut residual = Vec::with_capacity(n_tokens * hc * n_embd);
    let mut split = Vec::with_capacity(n_tokens * mix);
    for t in 0..n_tokens {
        for d in 0..n_embd {
            block.push(((d * 7919 + t * 104729) % 1000) as f32 * 1.6180339e-4 + t as f32 * 0.031);
        }
        for h in 0..hc {
            for d in 0..n_embd {
                residual.push(((d * 31 + h * 17 + t) % 251) as f32 * 3.7e-4 - 0.05);
            }
        }
        for _ in 0..hc {
            split.push(0.0);
        }
        for h in 0..hc {
            split.push(0.61 + 0.07 * h as f32 + 0.013 * t as f32);
        }
        for a in 0..hc * hc {
            split.push(0.011 * (a as f32 + 1.0) + 0.004 * t as f32);
        }
    }
    assert_eq!(split.len(), n_tokens * mix);

    let (wide_block, wide_resid) = bridge
        .round_then_expand_n(&block, &residual, &split, N_EMBD, N_HC, n_tokens as u32)
        .expect("the widened tail did not run");

    let mut narrow_block = Vec::with_capacity(wide_block.len());
    let mut narrow_resid = Vec::with_capacity(wide_resid.len());
    for t in 0..n_tokens {
        let (b, r) = bridge
            .round_then_expand(
                &block[t * n_embd..(t + 1) * n_embd],
                &residual[t * hc * n_embd..(t + 1) * hc * n_embd],
                &split[t * mix..(t + 1) * mix],
                N_EMBD,
                N_HC,
            )
            .expect("the per-token tail did not run");
        narrow_block.extend(b);
        narrow_resid.extend(r);
    }

    assert_eq!(wide_block.len(), n_tokens * n_embd);
    assert_eq!(wide_resid.len(), n_tokens * hc * n_embd);
    assert_eq!(wide_block.len(), narrow_block.len());
    assert_eq!(wide_resid.len(), narrow_resid.len());

    let block_diff = bits(&wide_block)
        .iter()
        .zip(bits(&narrow_block).iter())
        .filter(|(a, b)| a != b)
        .count();
    let resid_diff = bits(&wide_resid)
        .iter()
        .zip(bits(&narrow_resid).iter())
        .filter(|(a, b)| a != b)
        .count();
    // Did the round actually change anything? If the block came back identical
    // to its input, BF16 rounding was skipped and the comparison proves less.
    let round_changed = bits(&wide_block[..n_embd])
        .iter()
        .zip(bits(&block[..n_embd]).iter())
        .filter(|(a, b)| a != b)
        .count();

    eprintln!(
        "round_then_expand N={n_tokens}: {} block floats, {block_diff} differ; {} residual \
         floats, {resid_diff} differ. The round changed {round_changed} of {n_embd} floats on \
         token 0, so it was exercised rather than skipped.",
        wide_block.len(),
        wide_resid.len()
    );

    assert!(
        round_changed > 0,
        "the BF16 round changed none of token 0's {n_embd} floats, so this comparison is not \
         testing the round at all"
    );
    assert_eq!(
        block_diff, 0,
        "{block_diff} of {} rounded block floats differ between one {n_tokens}-token submission \
         and {n_tokens} single-token submissions; a length left at one row would show exactly \
         this",
        wide_block.len()
    );
    assert_eq!(
        resid_diff, 0,
        "{resid_diff} of {} residual floats differ between the widened and per-token tails",
        wide_resid.len()
    );
}
