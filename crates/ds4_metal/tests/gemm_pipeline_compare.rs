//! Compare OUR Q4_K GEMM against ggml's `kernel_mul_mm_q4_K_f32` at the pipeline level.
//!
//! ⚠ NATIVE AGX DISASSEMBLY IS NOT REACHABLE FROM THE CLI — settled, do not re-chase.
//! `xcodebuild -downloadComponent MetalToolchain` (688 MB) was installed and provides `metal`
//! and `metal-objdump`, but a `.metallib` contains **AIR** (device-independent LLVM IR), NOT
//! AGX ISA: the driver JITs to native code at PIPELINE-CREATION time, and that backend — where
//! scheduling and register allocation actually happen — has no CLI surface. `metal-objdump -d`
//! prints IR. Reaching real ISA needs MTLBinaryArchive plus a third-party disassembler
//! (dougallj/applegpu).
//!
//! The AIR diff was also uninformative, in a way worth recording. At matched 32-row tiles:
//!   ggml mul_mm_q4_K_f32   488 lines, 35 loads, 10 stores, 36 br, mac=1
//!   ours mm (32-row)       332 lines, 17 loads,  6 stores, 23 br, mac=1
//! Theirs has MORE of everything and runs 1.54x FASTER — IR instruction count is ANTI-correlated
//! with speed once a JIT sits in between. And mac=1 in both means the loops are still ROLLED at
//! AIR level, so FOR_UNROLL / `#pragma clang loop unroll` never reach the IR; they are front-end
//! hints that only bite after the JIT.
//!
//! So this test uses what IS available and meaningful: the Metal RUNTIME compiler plus pipeline
//! reflection. `maxTotalThreadsPerThreadgroup` is a direct readout of register
//! pressure — the compiler reports how many threads it can co-resident given the registers the
//! kernel needs — and threadgroup memory bounds occupancy the other way.
//!
//! Why this is the right proxy for the residual gap: their kernel measures 13.67 TFLOPS against
//! our 10.85 at the same shape with a BYTE-FOR-BYTE identical inner matmul loop and a dequant
//! path we have now ported. If the remaining difference is occupancy — more concurrent
//! threadgroups hiding memory latency — it shows up here as a maxTPT or tgmem difference.
//! If both are identical, occupancy is EXCLUDED and the cause is instruction selection, which
//! only real disassembly can settle.
//!
//! Set THEIRS_METAL to the preprocessed ggml-metal.metal.
//!
//!   THEIRS_METAL=/tmp/theirs_pp.metal \
//!     cargo test -p ds4_metal --release --test gemm_pipeline_compare -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

#[test]
#[ignore]
fn compare_pipeline_limits() {
    let d = MetalDispatcher::new().expect("dispatcher");
    println!();
    println!(
        "{:>34} {:>8} {:>8} {:>10}",
        "kernel", "maxTPT", "execW", "tgmem_B"
    );

    // Ours, via the dispatcher's own pipeline builders.
    d.report_qwen_gemm_pipeline_stats();

    let Ok(path) = std::env::var("THEIRS_METAL") else {
        eprintln!("\nSKIP theirs: THEIRS_METAL unset");
        return;
    };
    let src = std::fs::read_to_string(&path).expect("read theirs");
    d.report_foreign_mul_mm_stats(&src);
}
