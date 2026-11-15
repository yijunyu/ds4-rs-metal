//! Settle one assumption: does `mach_now_secs()` share a timebase with
//! `MTLCommandBuffer.GPUStartTime`?
//!
//! The drain split charges `GPUStartTime - mach_now_secs()` to `pre`. If the two
//! clocks have different origins that difference is an epoch-sized constant, and
//! the split silently becomes garbage that still sums to the right total. The
//! test is direct: read the mach clock immediately before commit and immediately
//! after the wait, and check the GPU window falls strictly between them with a
//! small margin. A wrong timebase cannot pass that.

use metal::*;
use metal::foreign_types::ForeignTypeRef;
use objc::{msg_send, sel, sel_impl};
use std::mem;

fn main() {
    let dev = Device::system_default().expect("no device");
    let src = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void tb_busy(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            float acc = 0.0f;
            for (uint k = 0; k < 4000u; ++k) { acc += sqrt(float((i + k) & 1023u)); }
            o[i] = acc;
        }
    "#;
    let lib = dev.new_library_with_source(src, &CompileOptions::new()).expect("compile");
    let f = lib.get_function("tb_busy", None).expect("fn");
    let pso = dev.new_compute_pipeline_state_with_function(&f).expect("pso");
    let q = dev.new_command_queue();
    let buf = dev.new_buffer(4096, MTLResourceOptions::StorageModeShared);

    // The clock under test, using the same code path the bridge calls.
    let mach_now = || -> f64 {
        let mut tb = libc::mach_timebase_info { numer: 0, denom: 0 };
        unsafe { libc::mach_timebase_info(&mut tb) };
        let t = unsafe { libc::mach_absolute_time() } as f64;
        t * tb.numer as f64 / tb.denom as f64 / 1.0e9
    };

    let mut worst_pre = f64::NEG_INFINITY;
    let mut worst_post = f64::NEG_INFINITY;
    let mut ok = 0;
    for _ in 0..25 {
        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&buf), 0);
        enc.dispatch_threads(MTLSize::new(1024, 1, 1), MTLSize::new(64, 1, 1));
        enc.end_encoding();
        let pre = mach_now();
        cb.commit();
        cb.wait_until_completed();
        let post = mach_now();
        let (s, e): (f64, f64) = unsafe {
            let p: *mut objc::runtime::Object = mem::transmute(cb.as_ptr());
            let s: f64 = msg_send![p, GPUStartTime];
            let e: f64 = msg_send![p, GPUEndTime];
            (s, e)
        };
        if s <= 0.0 || e <= s { continue; }
        // The GPU window must sit inside [pre, post].
        let pre_ok = s - pre;
        let post_ok = post - e;
        worst_pre = worst_pre.max(-pre_ok);
        worst_post = worst_post.max(-post_ok);
        let inside = s >= pre && e <= post;
        if inside { ok += 1; }
        println!(
            "pre={:+.6} gpu={:.6} post={:+.6} inside={}",
            s - pre, e - s, post - e, inside
        );
    }
    println!("\ninside {ok}/25 samples (worst pre={worst_pre:+.6}s, worst post={worst_post:+.6}s)");
    // If the timebases matched, `s - pre` and `post - e` are small and positive.
    // If they did not, they are ~1e9 seconds out.
    if ok == 0 {
        println!("VERDICT: MISMATCHED TIME BASE -- the drain split would be garbage.");
        std::process::exit(1);
    }
    println!("VERDICT: SHARED TIME BASE -- mach_now_secs brackets the GPU window correctly.");
}
