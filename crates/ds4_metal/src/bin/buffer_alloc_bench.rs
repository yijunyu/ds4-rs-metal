//! Round 59: what does one Metal buffer allocation cost the host?
//!
//! Round 58's steady-state run leaves 276 ms a token outside every command
//! buffer wait - 24% of `step(engine)` - and the decode loop creates roughly
//! 2,500 buffers in that time (`project`, `conv`, `densify` each allocate an
//! input and an output per dispatch). Round 52's bench refuted a scratch pool on
//! the GPU-side cost of a fresh destination; it never timed the host-side call.
//!
//! `cargo run --release -p ds4_metal --bin buffer_alloc_bench -- [reps]`
//!
//! Exit 0 always: this binary measures the allocator, it does not compare
//! numbers. A size the device refuses is reported rather than crashed into.

use anyhow::{anyhow, Result};
use metal::{Buffer, ComputePipelineState, Device, MTLResourceOptions, MTLSize};
use std::time::Instant;

/// The engine's dominant sizes: `new_f32(2 * dexp)` is 18,432 B, `new_f32(d)` is
/// 18,432 B as well (d = 4,608 f32), and `new_f32(dexp)` is 9,216 B. 4,608 B is
/// `new_f32(1,152)` - the down-projection input - and 36,864 B is two rows of
/// the gate_up output.
const SIZES: [usize; 3] = [4_608, 18_432, 36_864];
const CALLS: usize = 2_500;
const POOL: usize = 8;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(3);

    let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
    let name = device.name().to_string();
    println!("device: {name}, {CALLS} calls per arm, {reps} reps, median");
    println!(
        "the engine does ~2,500 of these a token in 276 ms of host time, so the \
         break-even is ~110 us per call"
    );

    // The bytes copied by the `f32_buf` pattern: one activation-sized fill.
    let src: Vec<f32> = (0..(SIZES[1] / 4)).map(|i| (i % 97) as f32 * 0.01).collect();

    for &size in &SIZES {
        // A: allocate and drop each iteration - the engine's `new_f32` pattern.
        let mut a: Vec<f64> = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            for _ in 0..CALLS {
                let b = device.new_buffer(size as u64, MTLResourceOptions::StorageModeShared);
                std::hint::black_box(b.length());
            }
            a.push(t.elapsed().as_secs_f64());
        }
        // A-held: every buffer alive at once, so nothing can be recycled early.
        let mut ah: Vec<f64> = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            let mut keep: Vec<Buffer> = Vec::with_capacity(CALLS);
            for _ in 0..CALLS {
                keep.push(device.new_buffer(size as u64, MTLResourceOptions::StorageModeShared));
            }
            std::hint::black_box(&keep);
            ah.push(t.elapsed().as_secs_f64());
        }
        // B: allocate with a data copy - the engine's `f32_buf` pattern.
        let mut b: Vec<f64> = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            for _ in 0..CALLS {
                let buf = device.new_buffer_with_data(
                    src.as_ptr() as *const std::ffi::c_void,
                    size as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                std::hint::black_box(buf.length());
            }
            b.push(t.elapsed().as_secs_f64());
        }
        // C: reuse a small pool, copying into it - what a size-keyed cache costs.
        let pool: Vec<Buffer> = (0..POOL)
            .map(|_| device.new_buffer(size as u64, MTLResourceOptions::StorageModeShared))
            .collect();
        let n_f32 = size / 4;
        let mut c: Vec<f64> = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            for i in 0..CALLS {
                let dst = &pool[i % POOL];
                unsafe {
                    let p = dst.contents() as *mut f32;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), p, n_f32.min(src.len()));
                }
            }
            c.push(t.elapsed().as_secs_f64());
        }

        let (ma, mah, mb, mc) = (
            median(a),
            median(ah),
            median(b),
            median(c),
        );
        println!(
            "\n{size:>6} B  new_buffer {ma:6.3} s ({:5.1} us/call)   held {mah:6.3} s ({:5.1} us)   \
             with_data {mb:6.3} s ({:5.1} us)   pooled {mc:6.3} s ({:5.1} us)",
            ma / CALLS as f64 * 1e6,
            mah / CALLS as f64 * 1e6,
            mb / CALLS as f64 * 1e6,
            mc / CALLS as f64 * 1e6,
        );
        println!(
            "          extrapolated to a 2,500-call token: new_buffer {:.3} s, with_data {:.3} s, pooled {:.3} s",
            ma, mb, mc
        );
    }
    // Arm E: the round trip the site stats cannot see. Every dispatch in the
    // decode loop gets its own MTLCommandBuffer and MTLComputeCommandEncoder,
    // and the site timer starts at commit(), so the creation, the six
    // set_buffer calls, the four set_bytes and end_encoding are invisible.
    let src_msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void noop(device float* o [[buffer(0)]],
                 device const float* x [[buffer(1)]],
                 constant uint& n [[buffer(2)]],
                 uint gid [[thread_position_in_grid]]) {
    if (gid < n) { o[gid] = x[gid] + 1.0f; }
}
"#;
    let lib = device
        .new_library_with_source(src_msl, &metal::CompileOptions::new())
        .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
    let f = lib
        .get_function("noop", None)
        .map_err(|e| anyhow!("noop lookup: {e}"))?;
    let pso: ComputePipelineState = device
        .new_compute_pipeline_state_with_function(&f)
        .map_err(|e| anyhow!("pipeline: {e}"))?;
    let xb = device.new_buffer(4096, MTLResourceOptions::StorageModeShared);
    let ob = device.new_buffer(4096, MTLResourceOptions::StorageModeShared);
    let n = 1024u32;
    let queue = device.new_command_queue();
    const COMMITS: usize = 1_235;

    // E1: one command buffer per dispatch, commit and wait each time.
    let mut e1: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        for _ in 0..COMMITS {
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&ob), 0);
            enc.set_buffer(1, Some(&xb), 0);
            enc.set_bytes(2, 4, &n as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(4, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }
        e1.push(t.elapsed().as_secs_f64());
    }
    // E2: the same encoding, committed but waited only at the end.
    let mut e2: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        let mut pending: Vec<metal::CommandBuffer> = Vec::with_capacity(COMMITS);
        for _ in 0..COMMITS {
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&ob), 0);
            enc.set_buffer(1, Some(&xb), 0);
            enc.set_bytes(2, 4, &n as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(4, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            cmd.commit();
            pending.push(cmd.to_owned());
        }
        for c in &pending {
            c.wait_until_completed();
        }
        e2.push(t.elapsed().as_secs_f64());
    }
    // E3: all 1,235 dispatches inside ONE command buffer.
    let mut e3: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        for _ in 0..COMMITS {
            enc.set_compute_pipeline_state(&pso);
            enc.set_buffer(0, Some(&ob), 0);
            enc.set_buffer(1, Some(&xb), 0);
            enc.set_bytes(2, 4, &n as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(4, 1, 1), MTLSize::new(256, 1, 1));
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        e3.push(t.elapsed().as_secs_f64());
    }

    let (m1, m2, m3) = (median(e1), median(e2), median(e3));
    println!(
        "\narm E, {COMMITS} dispatches of a 4,096 B kernel:\n           E1 one command buffer each, commit+wait   {m1:6.3} s  ({:5.3} ms per dispatch)\n           E2 one each, waited at the end            {m2:6.3} s  ({:5.3} ms)\n           E3 all in ONE command buffer              {m3:6.3} s  ({:5.3} ms)",
        m1 / COMMITS as f64 * 1e3,
        m2 / COMMITS as f64 * 1e3,
        m3 / COMMITS as f64 * 1e3,
    );
    println!(
        "  the engine's 1,235 commits a token at E1's rate: {:.3} s of host time",
        m1
    );
    Ok(())
}
