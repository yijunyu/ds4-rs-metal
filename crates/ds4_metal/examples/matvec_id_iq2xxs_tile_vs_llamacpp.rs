//! Is tile-rs's emitted `mul_mv_id_iq2_xxs_f32` the same kernel llama.cpp runs, and is it
//! as fast?
//!
//! The question came from the operator on 2026-12-08: the MSL backend turns out to carry
//! 38 matvec arms, 13 of them gather-indexed expert matvecs, and the emitter's own
//! generated source cites this repository's `moe.metal` as the source of its tables. So
//! the arm is a TRANSCRIPTION of the kernel llama.cpp already runs, and the two things
//! worth knowing about a transcription are whether it computes the same numbers and
//! whether it costs the same.
//!
//! THE ORACLE IS LLAMA.CPP'S OWN KERNEL, not a CPU reference. That is deliberate: the
//! question is equivalence to the kernel the arm was transcribed from, and a CPU
//! reference would additionally be re-validating llama.cpp, which nobody asked. The risk
//! of an oracle that is a second GPU kernel is that two kernels can agree by both being
//! skipped, so a NEGATIVE CONTROL runs as well: one weight byte is flipped and the
//! comparison must then FAIL. A comparison that cannot fail has not passed.
//!
//! Both kernels come from source, not from this file:
//!   * llama.cpp:  ggml/src/ggml-metal/kernels/mul_mv.metal, compiled to a metallib with
//!                 xcrun and loaded by host_name `kernel_mul_mv_id_iq2_xxs_f32`.
//!   * tile-rs:    emitted by `tile <spec>.mlir -t msl -O0`, included verbatim alongside.
//!
//! -O0 matters: at the default -O2 an armless intrinsic is dead-op-eliminated before the
//! emitter's refusal guard sees it, and emits a silent COPY at exit 0 (tile-rs backlog
//! #044). This kernel has a real arm either way, but censusing at -O2 is unsafe.
//!
//! NOT TESTED HERE, ON PURPOSE: the `i02 == -1` path. llama.cpp zero-fills the row when a
//! token routes to no expert; the emitted arm has no such branch and would index src0s at
//! a negative expert. Running that would read far out of bounds, and an out-of-bounds
//! Metal dispatch can wedge the GPU until a reboot. It is reported by reading the source.
//!
//! Build the oracle first:
//!   cd ~/llama-inkling-wt/ggml/src/ggml-metal/kernels
//!   xcrun metal -std=metal3.0 -c mul_mv.metal -I . -I .. -I ../../../include -I ../../ \
//!        -o /tmp/llamacpp_mulmv.air
//!   xcrun metallib /tmp/llamacpp_mulmv.air -o /tmp/llamacpp_mulmv.metallib
//!
//! Then:
//!   cargo run --release -p ds4_metal --example matvec_id_iq2xxs_tile_vs_llamacpp

#[cfg(not(target_os = "macos"))]
fn main() { eprintln!("macOS-only (Metal). Skipping."); }

#[cfg(target_os = "macos")]
mod imp {
    use metal::{Device, MTLResourceOptions, MTLSize, ComputePipelineState, Library, Buffer,
                FunctionConstantValues, MTLDataType};
    use std::time::Instant;

    // llama.cpp's N_R0_IQ2_XXS / N_SG_IQ2_XXS, ggml-metal-impl.h:76-77. The emitted arm
    // hardcodes the same two numbers, which is one of the things being checked.
    const NR0: u64 = 4;
    const NSG: u64 = 2;
    // ggml-metal-device.cpp:1432 -- 256 ulong grid entries plus 128 sign bytes.
    const SHMEM: u64 = 256 * 8 + 128;

    // Shapes. ne00 is chosen ABOVE the split threshold on purpose: llama.cpp switches to
    // N_R0_IQ2_XXS_SPLIT=8 when ne00/32 < 32 and divides 32 evenly
    // (ggml-metal-device.cpp:1433-1437), and the emitted arm has no split path, so a
    // smaller ne00 would compare two different kernels and call the difference a result.
    // Overridable, because a ratio measured at one shape is a claim about that shape.
    //   TILE_NE00=4096 TILE_NE01=5632 TILE_NEI0=8 TILE_NEXP=32 cargo run ...
    fn env_u64(k: &str, d: u64) -> u64 {
        std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    const QK_K: u64 = 256;
    const IQ2XXS_BLOCK: u64 = 66; // half d + ushort qs[32]

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KargsMulMvId {
        nei0: i32, nei1: i32,
        nbi1: u64,
        ne00: i32, ne01: i32, ne02: i32,
        nb00: u64, nb01: u64, nb02: u64,
        ne10: i32, ne11: i32, ne12: i32, ne13: i32,
        nb10: u64, nb11: u64, nb12: u64,
        ne0: i32, ne1: i32,
        nb1: u64,
        nr0: i32,
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 }
        fn byte(&mut self) -> u8 { (self.next() >> 33) as u8 }
        fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / 16777216.0) * 2.0 - 1.0 }
    }

    fn pipeline(dev: &Device, lib: &Library, name: &str) -> ComputePipelineState {
        let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("no function {name}: {e}"));
        dev.new_compute_pipeline_state_with_function(&f).unwrap()
    }

    /// llama.cpp specializes its mul_mv kernels with function constants based at
    /// FC_MUL_MV = 600 (ggml-metal-impl.h:111). For the `_id` path the host sets exactly
    /// five of them -- nsg, ne12, r2, r3, split -- and deliberately not nxpsg
    /// (ggml-metal-device.cpp:1249-1253). Values here mirror a decode dispatch:
    /// nsg = N_SG_IQ2_XXS = 2, ne12 = r2 = r3 = 1, and split = false because ne00/32 = 64
    /// is not below the split threshold of 32.
    fn pipeline_fc(dev: &Device, lib: &Library, name: &str) -> ComputePipelineState {
        const FC_MUL_MV: u64 = 600;
        let cv = FunctionConstantValues::new();
        let nsg: i16 = NSG as i16;
        let one: i16 = 1;
        let split: bool = false;
        cv.set_constant_value_at_index(&nsg   as *const i16 as *const _, MTLDataType::Short, FC_MUL_MV + 0);
        cv.set_constant_value_at_index(&one   as *const i16 as *const _, MTLDataType::Short, FC_MUL_MV + 2);
        cv.set_constant_value_at_index(&one   as *const i16 as *const _, MTLDataType::Short, FC_MUL_MV + 3);
        cv.set_constant_value_at_index(&one   as *const i16 as *const _, MTLDataType::Short, FC_MUL_MV + 4);
        cv.set_constant_value_at_index(&split as *const bool as *const _, MTLDataType::Bool,  FC_MUL_MV + 5);
        let f = lib.get_function(name, Some(cv))
            .unwrap_or_else(|e| panic!("no specialized function {name}: {e}"));
        dev.new_compute_pipeline_state_with_function(&f).unwrap()
    }

    fn read_f32(b: &Buffer, n: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
    }

    pub fn main() {
        let ne00 = env_u64("TILE_NE00", 2048);   // contraction dim, K
        let ne01 = env_u64("TILE_NE01", 2048);   // rows per expert, N
        let nei0 = env_u64("TILE_NEI0", 8);      // experts used per token
        let nei1 = env_u64("TILE_NEI1", 1);      // tokens
        let nexp = env_u64("TILE_NEXP", 16);     // experts in the layer
        assert!(ne00 % QK_K == 0, "ne00 must be a multiple of 256");
        let nb32 = ne00 / 32;
        assert!(!(nb32 < 32 && 32 % nb32 == 0),
                "ne00/32 = {nb32} puts llama.cpp on its SPLIT path (N_R0_IQ2_XXS_SPLIT), \
                 which the emitted arm has no equivalent for -- that would compare two \
                 different kernels. Use ne00 >= 1024.");
        assert!(ne01 % (NSG * NR0) == 0, "ne01 must be a multiple of {}", NSG * NR0);

        let dev = Device::system_default().expect("no Metal device");
        println!("device: {}", dev.name());

        let nb01 = (ne00 / QK_K) * IQ2XXS_BLOCK;   // bytes per row of one expert
        let nb02 = ne01 * nb01;                    // bytes per expert
        let nb11 = ne00 * 4;                       // bytes per activation row
        let nbi1 = nei0 * 4;

        let w_bytes = (nexp * nb02) as usize;
        let a_bytes = (nei1 * nb11) as usize;
        let d_len   = (nei1 * nei0 * ne01) as usize;

        let opt = MTLResourceOptions::StorageModeShared;
        let w = dev.new_buffer(w_bytes as u64, opt);
        let a = dev.new_buffer(a_bytes as u64, opt);
        let ids = dev.new_buffer(nei1 * nbi1, opt);
        let dst_ref = dev.new_buffer((d_len * 4) as u64, opt);
        let dst_til = dev.new_buffer((d_len * 4) as u64, opt);

        let mut rng = Lcg(0x5EED_1234_ABCD_0001);
        unsafe {
            let p = w.contents() as *mut u8;
            for i in 0..w_bytes { *p.add(i) = rng.byte(); }
            // The scale is a half at the top of each 66-byte block; random bytes there can
            // land on inf/nan and turn the comparison into a nan-vs-nan tie. Write a sane
            // positive half (0x2E66 ~ 0.0999) instead, so every row carries real values.
            let mut off = 0usize;
            while off < w_bytes { *p.add(off) = 0x66; *p.add(off + 1) = 0x2E; off += IQ2XXS_BLOCK as usize; }

            let q = a.contents() as *mut f32;
            for i in 0..(a_bytes / 4) { *q.add(i) = rng.unit(); }

            let r = ids.contents() as *mut i32;
            for i in 0..(nei1 * nei0) as usize { *r.add(i) = (rng.next() % nexp) as i32; }
        }

        let args = KargsMulMvId {
            nei0: nei0 as i32, nei1: nei1 as i32, nbi1,
            ne00: ne00 as i32, ne01: ne01 as i32, ne02: 1,
            nb00: 2, nb01, nb02,
            ne10: ne00 as i32, ne11: 1, ne12: 1, ne13: 1,
            nb10: 4, nb11, nb12: nb11,
            ne0: ne01 as i32, ne1: nei0 as i32,
            nb1: ne01 * 4,
            nr0: NR0 as i32,
        };
        let argbuf = dev.new_buffer_with_data(
            &args as *const _ as *const _, std::mem::size_of::<KargsMulMvId>() as u64, opt);

        let lib_ref = dev.new_library_with_file("/tmp/llamacpp_mulmv.metallib")
            .expect("build /tmp/llamacpp_mulmv.metallib first -- see the header of this file");
        let pso_ref = pipeline_fc(&dev, &lib_ref, "kernel_mul_mv_id_iq2_xxs_f32");

        let src_til = include_str!("tile_mul_mv_id_iq2_xxs_f32.metal");
        let lib_til = dev.new_library_with_source(src_til, &metal::CompileOptions::new())
            .expect("tile-rs emitted source did not compile");
        let pso_til = pipeline(&dev, &lib_til, "ds4_kernel_mul_mv_id_iq2_xxs_f32");

        let q = dev.new_command_queue();
        let grid = MTLSize::new(ne01 / (NSG * NR0), 1, nei0 * nei1);
        let tg   = MTLSize::new(32, NSG, 1);
        println!("shape: ne00={ne00} ne01={ne01} nei0={nei0} nei1={nei1} experts={nexp}");
        println!("grid: {}x{}x{}  threadgroup: {}x{}x{}  nb01={nb01} nb02={nb02}",
                 grid.width, grid.height, grid.depth, tg.width, tg.height, tg.depth);
        println!("weights touched per dispatch: {:.2} MB",
                 (nei0 * ne01 * nb01) as f64 / 1.048576e6);

        // `batch` dispatches go into ONE command buffer, committed and waited on once.
        // At batch=1 this measures submit+wait latency and almost nothing else: 8.25 MB in
        // 350 us is 24 GB/s on a part with roughly thirty times that bandwidth, so the
        // fixed cost dominates and BOTH kernels pay it, which drives any ratio to 1.0
        // whatever the kernels do. The ratio has to be re-read at a batch size where the
        // kernel is the cost.
        let run_ref = |iters: usize, batch: usize| -> f64 {
            let t = Instant::now();
            for _ in 0..iters {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&pso_ref);
                e.set_buffer(0, Some(&argbuf), 0);
                e.set_buffer(1, Some(&w), 0);
                e.set_buffer(2, Some(&a), 0);
                e.set_buffer(3, Some(&dst_ref), 0);
                e.set_buffer(4, Some(&ids), 0);
                e.set_threadgroup_memory_length(0, SHMEM);
                for _ in 0..batch { e.dispatch_thread_groups(grid, tg); }
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            t.elapsed().as_secs_f64() / (iters * batch) as f64
        };

        let run_til = |iters: usize, batch: usize| -> f64 {
            let scal: [u32; 11] = [ne00 as u32, ne01 as u32, ne01 as u32, nei0 as u32, 1,
                                   nei0 as u32, nbi1 as u32, nb01 as u32, nb02 as u32,
                                   nb11 as u32, nb11 as u32];
            let t = Instant::now();
            for _ in 0..iters {
                let cb = q.new_command_buffer();
                let e = cb.new_compute_command_encoder();
                e.set_compute_pipeline_state(&pso_til);
                e.set_buffer(0, Some(&w), 0);
                e.set_buffer(1, Some(&a), 0);
                e.set_buffer(2, Some(&ids), 0);
                e.set_buffer(3, Some(&dst_til), 0);
                for (i, v) in scal.iter().enumerate() {
                    e.set_bytes(4 + i as u64, 4, v as *const u32 as *const _);
                }
                for _ in 0..batch { e.dispatch_thread_groups(grid, tg); }
                e.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            t.elapsed().as_secs_f64() / (iters * batch) as f64
        };

        run_ref(1, 1); run_til(1, 1);
        let r = read_f32(&dst_ref, d_len);
        let t = read_f32(&dst_til, d_len);

        let cmp = |x: &[f32], y: &[f32]| -> (f64, f64, usize) {
            let mut maxabs = 0f64; let mut maxrel = 0f64; let mut nz = 0usize;
            for i in 0..x.len() {
                if x[i] != 0.0 { nz += 1; }
                let d = (x[i] as f64 - y[i] as f64).abs();
                if d > maxabs { maxabs = d; }
                let den = (x[i] as f64).abs().max(1e-6);
                if d / den > maxrel { maxrel = d / den; }
            }
            (maxabs, maxrel, nz)
        };
        let (ma, mr, nz) = cmp(&r, &t);
        println!();
        println!("== equivalence ==");
        println!("  elements        {d_len}  ({nz} non-zero in the oracle)");
        println!("  max |abs diff|  {ma:.6e}");
        println!("  max  rel diff   {mr:.6e}");
        let agree = ma == 0.0;
        println!("  verdict         {}", if agree { "BIT-IDENTICAL" }
                                         else if mr < 1e-5 { "agrees within 1e-5" }
                                         else { "DISAGREE" });

        // NEGATIVE CONTROL. Flip one weight byte, re-run the ORACLE only, and require the
        // oracle's own output to move. If it does not, the comparison above proves nothing
        // -- it would be two kernels agreeing on a dispatch that never read the weights.
        // The byte must sit inside an expert the ids actually route to. Flipping one in
        // expert 0 looked like a control and was not: with 64 experts and 4 used, expert 0
        // is usually unrouted, the oracle's output does not move, and the run then reports
        // its own control INVALID rather than quietly passing. Read ids[0] and flip there.
        let routed = unsafe { *(ids.contents() as *const i32) } as usize;
        let flip = routed * nb02 as usize + (nb01 as usize) / 2 + 7;
        unsafe { let p = w.contents() as *mut u8; *p.add(flip) ^= 0xFF; }
        run_ref(1, 1);
        let r2 = read_f32(&dst_ref, d_len);
        let moved = r.iter().zip(r2.iter()).filter(|(a, b)| a != b).count();
        println!();
        println!("== negative control (one weight byte flipped) ==");
        println!("  byte flipped inside expert {routed} (ids[0]), offset {flip}");
        println!("  oracle outputs changed: {moved} of {d_len}");
        println!("  verdict  {}", if moved > 0 { "the comparison CAN fail, so passing it means something" }
                                  else { "INVALID: the comparison is insensitive to the weights" });
        unsafe { let p = w.contents() as *mut u8; *p.add(flip) ^= 0xFF; }
        run_ref(1, 1);

        println!();
        println!("== timing, read at four batch sizes ==");
        println!("  a ratio taken at one setting is not a ratio; batch=1 is dominated by");
        println!("  submit+wait, which both kernels pay equally\n");
        let bytes = (nei0 * ne01 * nb01) as f64;
        println!("  {:>5}  {:>12} {:>9}  {:>12} {:>9}  {:>7}", "batch",
                 "llama.cpp us", "GB/s", "tile-rs us", "GB/s", "ratio");
        for &(batch, iters) in &[(1usize, 200usize), (8, 100), (64, 40), (256, 16)] {
            run_ref(2, batch); run_til(2, batch);
            // best of three passes per setting: the minimum is the least contaminated
            // sample on a box that is quiet but not exclusively ours.
            let mut ra = f64::MAX; let mut rb = f64::MAX;
            for _ in 0..5 {
                ra = ra.min(run_ref(iters, batch));
                rb = rb.min(run_til(iters, batch));
            }
            println!("  {:>5}  {:>12.1} {:>9.1}  {:>12.1} {:>9.1}  {:>7.3}",
                     batch, ra * 1e6, bytes / ra / 1e9, rb * 1e6, bytes / rb / 1e9, rb / ra);
        }
    }
}

#[cfg(target_os = "macos")]
fn main() { imp::main(); }
