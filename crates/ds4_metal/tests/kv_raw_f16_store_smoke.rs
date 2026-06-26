//! Synthetic unit test for the F16 raw-KV store path (DS4_KV_RAW_F16=1).
//!
//! Antirez stores the RAW KV window at FP16 precision, NOT fp8:
//! `kv_cache_push_raw` (ds4.c:8354) does `dst[i] = f16_to_f32(f32_to_f16(kv[i]))`
//! over the whole row. Our default store fp8-snaps the non-rope prefix; the
//! `DS4_KV_RAW_F16=1` variant makes the whole row a plain FP16 round-trip to
//! match antirez.
//!
//! This test drives the real Metal kernel (`ds4_dsv4_kv_f16_store` via the
//! public `kv_fp8_store_persistent` entry point) and asserts the stored row is
//! BIT-IDENTICAL to the Rust reference `f16_round_trip_f32` (i.e. `f32 as f16
//! as f32`, round-to-nearest-even) for a spread of values — so we KNOW the
//! kernel is correct before any model run.
//!
//! Kept in its own test file so the `DS4_KV_RAW_F16` env read (cached in a
//! process-global OnceLock) is clean: this binary sets the flag exactly once.
//!
//! macOS-only.

#![cfg(target_os = "macos")]

use ds4_engine::attn_dispatch::{f16_round_trip_f32, LayerParams};
use ds4_metal::MetalDispatcher;

fn small_params() -> LayerParams {
    // n_lora_kv == head_dim so the kernel's row_stride = n_nope + n_rot spans
    // the full row (same shape as kv_fp8_store_persistent_smoke).
    LayerParams {
        layer_idx: 0,
        d_embd: 32,
        n_hc: 1,
        n_head: 1,
        head_dim: 16,
        n_rot: 4,
        n_lora_q: 1,
        n_lora_kv: 16,
        hc_sinkhorn_iter: 1,
        hc_eps: 1e-6,
        rms_eps: 1e-5,
        rope_orig_ctx: 4096,
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0,
        rope_ext_factor: 0.0,
        rope_attn_factor: 1.0,
        compress_ratio: 1,
        n_out_group: 1,
    }
}

fn read_buf(buf: &metal::Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), n);
    }
    out
}

#[test]
fn kv_raw_f16_store_is_bit_identical_to_f16_round_trip() {
    // Must be set before the first dispatch (OnceLock cache).
    std::env::set_var("DS4_KV_RAW_F16", "1");

    let disp = MetalDispatcher::new().expect("MetalDispatcher::new");
    let params = small_params();
    let row = params.n_lora_kv as usize;
    let raw_cap = 4u32;

    // A spread across sign, magnitude, and values that are NOT exactly f16-
    // representable (so the round-trip actually rounds): the whole row —
    // prefix AND rope tail — must be a plain f16 round-trip under f16 mode.
    let kv: Vec<f32> = vec![
        0.0, -0.0, 1.0, -1.0, 0.3333333, -0.3333333, 12.3456, -0.007123, 123.5, -456.75, 0.015625,
        3.1415927, -2.7182817, 0.1, 65504.0, -0.001,
    ];
    assert_eq!(kv.len(), row);

    let buf = disp.kv_fp8_store_persistent(3, &params, &kv, raw_cap, 0);
    let full = read_buf(&buf, (raw_cap as usize) * row);
    let stored_row = &full[..row];

    for (i, (&got, &src)) in stored_row.iter().zip(&kv).enumerate() {
        let want = f16_round_trip_f32(src);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "row[{i}]: src={src} got={got} want(f16 round-trip)={want}",
        );
    }
}

#[test]
fn kv_raw_f16_store_slot_isolation() {
    std::env::set_var("DS4_KV_RAW_F16", "1");
    let disp = MetalDispatcher::new().expect("MetalDispatcher::new");
    let params = small_params();
    let row = params.n_lora_kv as usize;
    let raw_cap = 4u32;
    let total = (raw_cap as usize) * row;

    let kv_a: Vec<f32> = (0..row).map(|i| ((i as f32) * 0.31).sin()).collect();
    let kv_b: Vec<f32> = (0..row).map(|i| ((i as f32) * 0.13).cos() * 0.7).collect();

    let _a = disp.kv_fp8_store_persistent(17, &params, &kv_a, raw_cap, 0);
    let after_b = disp.kv_fp8_store_persistent(17, &params, &kv_b, raw_cap, 2);
    let full = read_buf(&after_b, total);

    // Slot 0 still holds f16(kv_a); slot 1 untouched (0); slot 2 = f16(kv_b);
    // slot 3 untouched.
    for (i, &src) in kv_a.iter().enumerate() {
        assert_eq!(
            full[i].to_bits(),
            f16_round_trip_f32(src).to_bits(),
            "slot0[{i}]"
        );
    }
    for i in 0..row {
        assert_eq!(full[row + i], 0.0, "slot1[{i}] should be unwritten");
    }
    for (i, &src) in kv_b.iter().enumerate() {
        assert_eq!(
            full[2 * row + i].to_bits(),
            f16_round_trip_f32(src).to_bits(),
            "slot2[{i}]"
        );
    }
    for i in 0..row {
        assert_eq!(full[3 * row + i], 0.0, "slot3[{i}] should be unwritten");
    }
}
