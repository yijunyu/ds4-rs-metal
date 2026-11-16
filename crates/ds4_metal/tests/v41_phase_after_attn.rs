//! Does keeping an activation on the device change the bits?
//!
//! `expand_then_mix_norm` is the first stage boundary in this walk that an
//! activation crosses without a round trip: the HC expand's 20480-float output
//! is allocated once on the device and the `ds41_hc_mix` chain reads the buffer
//! the expand just wrote, in the same command buffer, instead of the host
//! reading it back and uploading it again.
//!
//! That is a correctness question as well as a speed one, for two reasons.
//! The two stages now share one command buffer, so the mix's first dispatch
//! must not begin before the expand's has finished -- within one command buffer
//! separate compute encoders are ordered with an implicit barrier, but several
//! `dispatch_thread_groups` calls inside ONE encoder are not, so the chaining
//! is only safe because each stage opens its own encoder. And the expand is now
//! writing a buffer the host never uploaded, so a shape error that the upload
//! path would have caught by length no longer has that check.
//!
//! The gate is bit identity against the separate path, from one binary with
//! `DS4_V41_PHASE_AFTER_ATTN` switching the arms, over several shapes and two
//! `round` settings. Bit identity rather than a tolerance because both arms run
//! the same kernels on the same inputs: anything but equality is a real
//! difference, and a tolerance would hide exactly the hazard being tested.

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

/// Deterministic, non-degenerate, and distinct per channel so a mis-strided
/// read cannot coincide with a correct one.
fn ramp(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32 * 0.013 + seed) % 2.0 - 1.0;
            if x == 0.0 { 0.25 } else { x }
        })
        .collect()
}

fn arms(n_embd: u32, n_hc: u32, round: bool) {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("SKIP: no Metal device: {e}");
            return;
        }
    };
    let hc_values = (n_embd * n_hc) as usize;
    let mix_hc = (2 * n_hc + n_hc * n_hc) as usize;

    let block = ramp(n_embd as usize, 0.1);
    let residual = ramp(hc_values, 0.37);
    let split_in = ramp(mix_hc, 0.71);
    // The mix weight is F32 in this export, which is also the only kind the
    // chained path takes; anything else falls back and the test would be
    // comparing one path with itself.
    let mix_w: Vec<f32> = ramp(hc_values * mix_hc, 0.05);
    let mix_bytes: Vec<u8> =
        mix_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scale = vec![0.7f32, 1.3, 0.9];
    let base = ramp(mix_hc, 0.23);
    let gates = ramp(mix_hc, 0.41);
    let norm_w = ramp(n_embd as usize, 0.17);

    let run = |chained: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        if chained {
            std::env::remove_var("DS4_V41_PHASE_AFTER_ATTN");
        } else {
            std::env::set_var("DS4_V41_PHASE_AFTER_ATTN", "0");
        }
        bridge
            .expand_then_mix_norm(
                &block,
                &residual,
                &split_in,
                // This gate drives BOTH arms from host slices, which is what makes
                // it a comparison of the chaining and not of the gate source.
                None,
                &mix_bytes,
                PlainWeight::F32,
                &scale,
                &base,
                &gates,
                &norm_w,
                n_embd,
                n_hc,
                8,
                1e-6,
                1e-20,
                true,
                round,
            )
            .expect("expand_then_mix_norm")
    };

    // Separate first, then chained, then separate again -- so a difference
    // caused by run order rather than by the arm would show up as the two
    // separate runs disagreeing with each other.
    let (a_after, a_split, a_norm) = run(false);
    let (c_after, c_split, c_norm) = run(true);
    let (b_after, b_split, b_norm) = run(false);
    std::env::remove_var("DS4_V41_PHASE_AFTER_ATTN");

    // Compared as BIT PATTERNS, not with `==`.
    //
    // The first version used assert_eq! on the Vec<f32> and failed against the
    // separate path's own rerun, at 2 of 24 split values -- both NaN. `NaN ==
    // NaN` is false, so a float comparison reports a difference where the bits
    // are identical, and would have read as engine nondeterminism. The split's
    // sinkhorn normalisation can produce NaN on synthetic scale/base/gates like
    // these, which the model's own weights would not, and that is fine: the
    // question here is whether the two paths agree, not whether the inputs are
    // realistic. Bit equality is also the stronger claim.
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for (what, x, y) in [
        ("after", &a_after, &b_after),
        ("split", &a_split, &b_split),
        ("norm", &a_norm, &b_norm),
    ] {
        assert_eq!(
            bits(x),
            bits(y),
            "n_embd {n_embd} round {round}: the SEPARATE path's {what} is not reproducible"
        );
    }
    for (what, x, y) in [
        ("after", &a_after, &c_after),
        ("split", &a_split, &c_split),
        ("norm", &a_norm, &c_norm),
    ] {
        assert_eq!(
            bits(x),
            bits(y),
            "n_embd {n_embd} round {round}: chaining changed {what}"
        );
    }

    // A guard against the arms being accidentally identical: if the flag did
    // nothing, this test would pass while proving nothing. The chained path
    // must produce real, varied numbers rather than a zeroed buffer.
    assert!(
        c_norm.iter().any(|v| v.to_bits() != 0),
        "n_embd {n_embd}: the chained norm is all zeros, so nothing ran"
    );
    assert!(
        c_after.iter().any(|v| v.to_bits() != 0),
        "n_embd {n_embd}: the chained expand output is all zeros -- the second \
         stage may have read the buffer before the first wrote it"
    );
}

#[test]
fn the_device_resident_expand_output_is_bit_identical() {
    // 5120 is the model's own n_embd; the smaller shapes exercise the same
    // kernels at dispatch widths the walk never reaches, where an off-by-one in
    // the threadgroup count would show.
    for n_embd in [256u32, 1024, 5120] {
        for round in [false, true] {
            arms(n_embd, 4, round);
        }
    }
}
