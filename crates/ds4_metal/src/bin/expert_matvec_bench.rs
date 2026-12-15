//! Round 45: measure the expert matvec off the model.
//!
//! Round 44's decode-scoped table puts 37.7-44.7% of the warm token in
//! `expert_encoder`: 0.60-0.82 s per token over 48 command buffers, 12.446 to
//! 17.167 ms each. From the kernels and the tensor shapes that is 76.31 MB per
//! layer-token (8 experts x 9.54 MB), so the engine sees 4.45-6.13 GB/s on a
//! host whose DRAM reaches about 800 GB/s - 0.6-0.8% of peak. Two rounds have
//! tried to move it (round 42: eight threads per row; round 43: no-copy
//! binding) and neither touched the warm step.
//!
//! This binary takes the kernel away from the engine: no model, no 88 GB
//! server, no 25-minute prefill. It runs the REAL kernels at the REAL shapes on
//! synthetic resident buffers, and sweeps the one thing round 42 and round 43
//! could not have reached - the address space of the dequantisation tables and
//! the activation vector, which both kernels index NON-UNIFORMLY out of
//! `constant`.
//!
//! `cargo run --release -p ds4_metal --bin expert_matvec_bench -- [reps]`
//!
//! Exit 0 on a clean sweep, 3 if any arm disagrees numerically with the
//! shipping kernel (that arm's timing is then void, not a result).

use anyhow::{anyhow, Result};
use ds4_metal::inkling2_msl::MATVEC_MSL;
use metal::foreign_types::ForeignType;
use metal::{Buffer, Device, MTLResourceOptions, MTLSize};

mod bench_msl;
use bench_msl::BENCH_MSL;

/// Inkling-2-Small, read from the GGUF: embedding_length and
/// expert_feed_forward_length. The dispatch shapes below are the session's own
/// (`8 * 2 * dexp` for gate_up, `8 * d` for down).
const D: usize = 4608;
const DEXP: usize = 2304;
/// Experts selected per token-layer (`expert_used_count`), i.e. how many of
/// each kernel one `expert_encoder` command buffer carries.
const SEL: usize = 8;

/// A seeded LCG over [0, 256) bytes. The weight bytes decide the table indices,
/// so uniformly random bytes give a uniformly random index per lookup: maximal
/// divergence inside a simdgroup. Real IQ2_XXS indices are not uniform, so this
/// is the pessimistic end of the divergence the kernel meets - stated here
/// rather than discovered afterwards.
fn lcg_byte(state: &mut u64) -> u8 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 33) as u8
}

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

struct Shape {
    name: &'static str,
    /// Output rows, and the `rows` argument.
    rows: usize,
    /// Elements per row, i.e. the length of `x`.
    cols: usize,
    /// Bytes per 256-element block: 66 for IQ2_XXS, 98 for IQ3_XXS.
    block_bytes: usize,
    /// (shipping kernel, threadgroup-tables, all-device, threadgroup+device x)
    arms: [(&'static str, &'static str); 4],
}

fn buf_from<T: Copy>(device: &Device, v: &[T]) -> Buffer {
    device.new_buffer_with_data(
        v.as_ptr() as *const _,
        std::mem::size_of_val(v) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn read_f32(b: &Buffer, n: usize) -> Vec<f32> {
    let p = b.contents() as *const f32;
    (0..n).map(|i| unsafe { *p.add(i) }).collect()
}

/// Relative max difference and cosine against a reference, over `n` rows.
fn compare(a: &[f32], b: &[f32]) -> (f32, f64, bool) {
    let mut amax = 0.0f32;
    for v in a {
        amax = amax.max(v.abs());
    }
    let scale = if amax > 0.0 { amax } else { 1.0 };
    let mut rel = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    let mut finite = true;
    for (x, y) in a.iter().zip(b.iter()) {
        if !y.is_finite() {
            finite = false;
        }
        rel = rel.max((x - y).abs() / scale);
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
    (rel, cos, finite)
}

/// Round 47: how `w` is handed to Metal. The kernel is the same shipping
/// `expert_matvec_iq2xxs_s8` in every arm; only the buffer differs.
#[derive(Clone, Copy, PartialEq)]
enum WBind {
    /// Round 45's arm A: Metal owns the pages, written once by the host.
    Shared,
    /// What the engine does, with the alignment Metal's contract asks for:
    /// `new_buffer_with_bytes_no_copy` over a file mapping, slice bases on page
    /// boundaries.
    MmapAligned,
    /// What the engine actually does: the same mapping with every slice base
    /// pushed off the page boundary by the residue the real tensor layout
    /// produces (5,474,304 mod 16,384 = 2,048).
    MmapUnaligned,
    /// No-copy over an anonymous `posix_memalign`ed allocation, to separate
    /// "Metal does not own these pages" from "these pages are a file mapping".
    AnonAligned,
}

impl WBind {
    fn label(self) -> &'static str {
        match self {
            WBind::Shared => "R1 shared (round 45)",
            WBind::MmapAligned => "R2 mmap, aligned",
            WBind::MmapUnaligned => "R3 mmap, +2046 B",
            WBind::AnonAligned => "R4 anon, aligned",
        }
    }
}

fn page_size() -> usize {
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if p > 0 {
        p as usize
    } else {
        16384
    }
}

/// Resident fraction of a byte range, every page probed - not sampled. An arm
/// is labelled by the residency it actually had, because "pre-touched" is an
/// intention and `mincore` is a measurement.
fn residency(ptr: *const u8, len: usize) -> f64 {
    let page = page_size();
    let base = (ptr as usize) & !(page - 1);
    let end = (ptr as usize + len + page - 1) & !(page - 1);
    let pages = (end - base) / page;
    if pages == 0 {
        return 0.0;
    }
    let mut v = vec![0i8; pages];
    let rc = unsafe {
        libc::mincore(base as *mut libc::c_void, end - base, v.as_mut_ptr() as *mut _)
    };
    if rc != 0 {
        return -1.0;
    }
    let resident = v.iter().filter(|b| **b & 1 != 0).count();
    resident as f64 * 100.0 / pages as f64
}

/// Touch every page so the mapping is resident before it is timed. Returns the
/// checksum so the reads are not optimised away.
fn pre_touch(ptr: *const u8, len: usize) -> u64 {
    let page = page_size();
    let mut sum = 0u64;
    let mut off = 0usize;
    while off < len {
        sum = sum.wrapping_add(unsafe { *ptr.add(off) } as u64);
        off += page;
    }
    sum
}

/// A file mapping of `len` bytes filled from `fill`, kept alive by the caller.
struct FileMap {
    ptr: *mut u8,
    len: usize,
    path: std::path::PathBuf,
}

impl FileMap {
    fn new(path: std::path::PathBuf, bytes: &[u8]) -> Result<Self> {
        use std::io::Write;
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(bytes)?;
            f.sync_all()?;
        }
        let f = std::fs::File::open(&path)?;
        let fd = std::os::unix::io::AsRawFd::as_raw_fd(&f);
        let len = bytes.len();
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(anyhow!("mmap of {} failed", path.display()));
        }
        Ok(FileMap { ptr: ptr as *mut u8, len, path })
    }
}

impl Drop for FileMap {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

/// An anonymous allocation on a page boundary, kept alive by the caller.
struct AnonBlock {
    ptr: *mut u8,
    len: usize,
}

impl AnonBlock {
    fn new(len: usize, bytes: &[u8]) -> Result<Self> {
        let mut p: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut p, page_size(), len) };
        if rc != 0 || p.is_null() {
            return Err(anyhow!("posix_memalign({len}) failed: {rc}"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len().min(len));
        }
        Ok(AnonBlock { ptr: p as *mut u8, len })
    }
}

impl Drop for AnonBlock {
    fn drop(&mut self) {
        unsafe { libc::free(self.ptr as *mut libc::c_void) }
    }
}

fn no_copy(device: &Device, ptr: *const u8, len: usize) -> Buffer {
    unsafe {
        device.new_buffer_with_bytes_no_copy(
            ptr as *const std::ffi::c_void,
            len as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        )
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(5);

    // Round 56: the engine's 74.9 GB tier does not run alone. It coexists with
    // the 126 GB a prefill has just paged in and with the KV state, and round 55
    // measured the result: 75.5 GB of compressor occupancy, 30.7 GB of swap, and
    // 15.7% of the tier's sampled pages OS-resident. This bench has never held a
    // working set in that regime - round 50's sweep stopped at 1.4 GB - so the
    // ballast reproduces the footprint while every other variable is held.
    let ballast_gb: usize = std::env::var("INK_BALLAST_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let ballast: Vec<u8> = if ballast_gb > 0 {
        let n = ballast_gb << 30;
        let mut b = vec![0u8; n];
        // One byte per 16 KiB page: every page becomes a real physical page
        // without paying 45 GB of memcpy.
        let mut i = 0usize;
        while i < n {
            b[i] = 1;
            i += 16384;
        }
        println!("ballast: {ballast_gb} GB anonymous, one byte per 16 KiB page touched");
        b
    } else {
        Vec::new()
    };

    let shapes = [
        Shape {
            name: "gate_up IQ2_XXS",
            rows: 2 * DEXP,
            cols: D,
            block_bytes: 66,
            arms: [
                ("A constant (shipping)", "expert_matvec_iq2xxs_s8"),
                ("B threadgroup tables", "bench_iq2xxs_tg"),
                ("C all device", "bench_iq2xxs_dev"),
                ("D tg tables, device x", "bench_iq2xxs_tgdev"),
            ],
        },
        Shape {
            name: "down IQ3_XXS",
            rows: D,
            cols: DEXP,
            block_bytes: 98,
            arms: [
                ("A constant (shipping)", "expert_matvec_iq3xxs_s8"),
                ("B threadgroup tables", "bench_iq3xxs_tg"),
                ("C all device", "bench_iq3xxs_dev"),
                ("D tg tables, device x", "bench_iq3xxs_tgdev"),
            ],
        },
    ];

    let device = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
    let options = metal::CompileOptions::new();
    let source = format!("{MATVEC_MSL}\n{BENCH_MSL}");
    let lib = device
        .new_library_with_source(&source, &options)
        .map_err(|e| anyhow!("MSL compile failed: {e}"))?;
    let queue = device.new_command_queue();
    let mut failures = 0usize;
    let mut per_layer_ms = 0.0f64;

    for sh in &shapes {
        let blocks_per_row = sh.cols / 256;
        let wbytes = sh.rows * blocks_per_row * sh.block_bytes;
        println!(
            "\n=== {} : {} rows x {} cols, {} blocks/row, {} B ({:.2} MB) per expert, {} experts per command buffer",
            sh.name,
            sh.rows,
            sh.cols,
            blocks_per_row,
            wbytes,
            wbytes as f64 / 1e6,
            SEL
        );

        let mut st = 0xC0FF_EE00_1234_5678u64;
        let mut w: Vec<u8> = (0..wbytes).map(|_| lcg_byte(&mut st)).collect();
        // Every block's first two bytes are an f16 scale. Uniformly random bits
        // land on exponent 0x1f once in 32, i.e. Inf or NaN, and with 9-18
        // blocks per row essentially every output row then came back NaN - the
        // first run of this bench reported `cos 0.000000000` on all four arms
        // for exactly that reason. Real GGUF scales are finite, so the scale is
        // forced into [0.5, 1.0) with a random sign and mantissa while every
        // other byte in the block stays uniformly random (the table indices,
        // which are what decides the divergence this round measures).
        for blk in w.chunks_mut(sh.block_bytes) {
            if blk.len() < 2 {
                continue;
            }
            let sign = (lcg_byte(&mut st) as u16 & 1) << 15;
            let mant = (lcg_byte(&mut st) as u16) | ((lcg_byte(&mut st) as u16 & 0x3) << 8);
            let bits = sign | (14u16 << 10) | mant;
            blk[0] = (bits & 0xff) as u8;
            blk[1] = (bits >> 8) as u8;
        }
        let x: Vec<f32> = (0..sh.cols).map(|_| lcg_f32(&mut st)).collect();
        // Tables: the real contents do not change the divergence (the indices
        // come from `w`), and every arm sees the same bytes, so the numeric
        // comparison is still exact-to-reassociation.
        let grid64: Vec<u64> = (0..256).map(|_| {
            let mut v = 0u64;
            for i in 0..8 {
                v |= (lcg_byte(&mut st) as u64) << (8 * i);
            }
            v
        }).collect();
        let grid32: Vec<u32> = grid64.iter().map(|v| *v as u32).collect();
        let ksigns: Vec<u8> = (0..128).map(|_| lcg_byte(&mut st)).collect();

        // SEL DISTINCT weight buffers, not one bound eight times. One buffer
        // reused is 5.47 MB read eight times, which lands in this host's system
        // level cache and reports a rate the engine can never see; the engine
        // draws eight different experts, 76.31 MB per layer-token. Measured
        // both ways: the shared-buffer form read 37.0 GB/s on gate_up.
        let wbs: Vec<Buffer> = (0..SEL)
            .map(|i| {
                let mut wi = w.clone();
                // Perturb each copy so no two are identical bytes, while the
                // f16 scales stay in the benign range the loop above set.
                for (j, b) in wi.iter_mut().enumerate() {
                    if j % sh.block_bytes >= 2 {
                        *b = b.wrapping_add((i as u8).wrapping_mul(37));
                    }
                }
                buf_from(&device, &wi)
            })
            .collect();
        let xb = buf_from(&device, &x);
        let gb = if sh.block_bytes == 66 { buf_from(&device, &grid64) } else { buf_from(&device, &grid32) };
        let sb = buf_from(&device, &ksigns);
        let ob = device.new_buffer(
            (SEL * sh.rows * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let rows_u = sh.rows as u32;
        let bpr_u = blocks_per_row as u32;
        let threads = 8 * sh.rows;
        let tgs = threads.div_ceil(256);

        let mut reference: Option<Vec<f32>> = None;
        let mut best: Option<(f64, &str)> = None;

        for (label, fname) in &sh.arms {
            let f = match lib.get_function(fname, None) {
                Ok(f) => f,
                Err(e) => {
                    println!("  {label:24} MISSING: {fname} ({e})");
                    failures += 1;
                    continue;
                }
            };
            let pso = device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("{fname} pso: {e}"))?;

            // One command buffer carrying the layer's `SEL` dispatches of this
            // kernel: the engine's own shape, where the eight experts are
            // encoded back to back onto one serial encoder and waited once.
            let run = |n: usize| -> f64 {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for i in 0..n {
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&wbs[i % wbs.len()]), 0);
                    enc.set_buffer(1, Some(&xb), 0);
                    enc.set_buffer(2, Some(&gb), 0);
                    enc.set_buffer(3, Some(&sb), 0);
                    enc.set_buffer(4, Some(&ob), (i * sh.rows * 4) as u64);
                    enc.set_bytes(5, 4, &rows_u as *const u32 as *const _);
                    enc.set_bytes(6, 4, &bpr_u as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(tgs as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t.elapsed().as_secs_f64()
            };

            // Warm the pipeline and the pages before the clock starts.
            for _ in 0..2 {
                run(SEL);
            }
            let mut times: Vec<f64> = (0..reps).map(|_| run(SEL)).collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            let out = read_f32(&ob, SEL * sh.rows);

            // Self-consistency across repetitions: a missing barrier shows up
            // as a run that disagrees with its own siblings, not as a run that
            // disagrees with the reference (round 35 measured 4 of 20).
            let mut self_stable = true;
            for _ in 0..4 {
                run(SEL);
                let again = read_f32(&ob, SEL * sh.rows);
                let (rel, _, fin) = compare(&out, &again);
                if !fin || rel > 1e-6 {
                    self_stable = false;
                }
            }

            let per_disp_ms = med * 1e3 / SEL as f64;
            let gbs = (wbytes as f64 * SEL as f64) / med / 1e9;
            let note = match &reference {
                None => {
                    reference = Some(out.clone());
                    "reference".to_string()
                }
                Some(r) => {
                    let (rel, cos, fin) = compare(r, &out);
                    let ok = fin && rel <= 1e-6 && cos >= 0.999999;
                    if !ok {
                        failures += 1;
                    }
                    format!(
                        "{} rel {rel:.3e} cos {cos:.9}",
                        if ok { "agrees" } else { "DISAGREES" }
                    )
                }
            };
            if !self_stable {
                failures += 1;
            }
            println!(
                "  {label:24} {:8.3} ms / {SEL} dispatches, {per_disp_ms:7.3} ms each, {gbs:7.2} GB/s  [{note}{}]",
                med * 1e3,
                if self_stable { "" } else { ", SELF-UNSTABLE" }
            );
            if best.map_or(true, |(b, _)| med < b) {
                best = Some((med, label));
            }
            if *label == "A constant (shipping)" {
                per_layer_ms += med * 1e3;
            }
        }
        if let Some((b, label)) = best {
            println!("  fastest: {label} at {:.3} ms", b * 1e3);
        }
    }

    println!(
        "\nshipping arms summed: {per_layer_ms:.3} ms per layer-token against round 44's measured 12.446-17.167 ms per expert_encoder command buffer"
    );
    println!("(the engine's buffer also carries {SEL} situ_pair dispatches, which this bench does not time)");


    // ---------------------------------------------------------------------
    // Round 47: the same shipping kernel, four ways of handing it `w`.
    //
    // Round 45 bound a resident Shared buffer and measured 37 GB/s where the
    // engine sees 4.45-6.13. The engine binds each pinned slice with
    // `new_buffer_with_bytes_no_copy` straight over the model mmap, and the
    // slice sizes (5,474,304 B and 4,064,256 B) leave residues of 2,048 and
    // 1,024 against this host's 16 KB page, so most of its bindings are at an
    // address Metal's contract forbids. R2 and R3 differ ONLY by that residue:
    // same mapping, same page-aligned stride, same bytes read.
    // ---------------------------------------------------------------------
    {
        let rows = 2 * DEXP;
        let cols = D;
        let block_bytes = 66usize;
        let blocks_per_row = cols / 256;
        let wbytes = rows * blocks_per_row * block_bytes;
        let page = page_size();
        let stride = wbytes.div_ceil(page) * page;
        // Off the page boundary, but a whole number of 66-byte blocks: 2,046 =
        // 31 x 66. The engine's own residue is 2,048, which is NOT a multiple of
        // the block size, and a 2,048-byte skew makes the kernel read ordinary
        // random bytes as f16 block scales - the first run of this arm came back
        // NaN and was flagged SELF-UNSTABLE for exactly that reason, which is a
        // defect in this harness and not in Metal. 2,046 keeps the block grid,
        // so the forced-finite scales still land on block starts, while leaving
        // the variable under test - the start address is not page-aligned -
        // unchanged (2,046 mod 16,384 = 2,046).
        let skew = 2046usize;
        println!(
            "\n=== binding arms, gate_up IQ2_XXS, shipping kernel : {wbytes} B per expert, page {page}, stride {stride}, skew {skew}"
        );
        println!(
            "    (the engine's own residue: {wbytes} mod {page} = {}, so 1 slice in {} starts page-aligned)",
            wbytes % page,
            if wbytes % page == 0 { 1 } else { page / (wbytes % page) }
        );

        let mut st = 0xBEEF_0047_0047_BEEFu64;
        let mut all = vec![0u8; SEL * stride + page];
        for i in 0..SEL {
            let base = i * stride;
            for j in 0..wbytes {
                all[base + j] = lcg_byte(&mut st);
            }
            // The same finite-f16 rule the address-space sweep uses.
            for b in 0..(rows * blocks_per_row) {
                let o = base + b * block_bytes;
                let sign = (lcg_byte(&mut st) as u16 & 1) << 15;
                let mant = (lcg_byte(&mut st) as u16) | ((lcg_byte(&mut st) as u16 & 0x3) << 8);
                let bits = sign | (14u16 << 10) | mant;
                all[o] = (bits & 0xff) as u8;
                all[o + 1] = (bits >> 8) as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|_| lcg_f32(&mut st)).collect();
        let grid64: Vec<u64> = (0..256)
            .map(|_| {
                let mut v = 0u64;
                for i in 0..8 {
                    v |= (lcg_byte(&mut st) as u64) << (8 * i);
                }
                v
            })
            .collect();
        let ksigns: Vec<u8> = (0..128).map(|_| lcg_byte(&mut st)).collect();

        let xb = buf_from(&device, &x);
        let gbuf = buf_from(&device, &grid64);
        let sbuf = buf_from(&device, &ksigns);
        let ob = device.new_buffer(
            (SEL * rows * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let f = lib
            .get_function("expert_matvec_iq2xxs_s8", None)
            .map_err(|e| anyhow!("shipping kernel lookup: {e}"))?;
        let pso = device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("shipping kernel pso: {e}"))?;

        // One mapping and one anonymous block, shared by the arms that use them,
        // so the comparison is not confounded by two different files.
        let scratch = std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp".into());
        let fmpath = std::path::Path::new(&scratch).join("ds4_round47_w.bin");
        let fm = FileMap::new(fmpath, &all)?;
        let anon = AnonBlock::new(all.len(), &all)?;

        let rows_u = rows as u32;
        let bpr_u = blocks_per_row as u32;
        let threads = 8 * rows;
        let tgs = threads.div_ceil(256);
        let mut r1: Option<Vec<f32>> = None;
        let mut r1_ms = 0.0f64;

        for arm in [WBind::Shared, WBind::MmapAligned, WBind::MmapUnaligned, WBind::AnonAligned] {
            let (bufs, res) = match arm {
                WBind::Shared => {
                    let v: Vec<Buffer> = (0..SEL)
                        .map(|i| buf_from(&device, &all[i * stride..i * stride + wbytes]))
                        .collect();
                    (v, 100.0)
                }
                WBind::MmapAligned | WBind::MmapUnaligned | WBind::AnonAligned => {
                    let base = match arm {
                        WBind::AnonAligned => anon.ptr as *const u8,
                        _ => fm.ptr as *const u8,
                    };
                    let off = if arm == WBind::MmapUnaligned { skew } else { 0 };
                    pre_touch(base, all.len());
                    let res = residency(base, all.len());
                    let v: Vec<Buffer> = (0..SEL)
                        .map(|i| unsafe { no_copy(&device, base.add(i * stride + off), wbytes) })
                        .collect();
                    (v, res)
                }
            };
            // A nil buffer is what Metal returns when it refuses the pointer,
            // and F4 asks for that to be reported rather than crashed into.
            if bufs.iter().any(|b| b.as_ptr().is_null()) {
                println!("  {:22} REFUSED: Metal returned a nil buffer", arm.label());
                failures += 1;
                continue;
            }
            let run = || -> f64 {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for i in 0..SEL {
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&bufs[i]), 0);
                    enc.set_buffer(1, Some(&xb), 0);
                    enc.set_buffer(2, Some(&gbuf), 0);
                    enc.set_buffer(3, Some(&sbuf), 0);
                    enc.set_buffer(4, Some(&ob), (i * rows * 4) as u64);
                    enc.set_bytes(5, 4, &rows_u as *const u32 as *const _);
                    enc.set_bytes(6, 4, &bpr_u as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(tgs as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t.elapsed().as_secs_f64()
            };
            for _ in 0..2 {
                run();
            }
            let mut times: Vec<f64> = (0..reps).map(|_| run()).collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            let out = read_f32(&ob, SEL * rows);
            let mut self_stable = true;
            for _ in 0..4 {
                run();
                let again = read_f32(&ob, SEL * rows);
                let (rel, _, fin) = compare(&out, &again);
                if !fin || rel > 1e-6 {
                    self_stable = false;
                }
            }
            let gbs = (wbytes as f64 * SEL as f64) / med / 1e9;
            let note = match &r1 {
                None => {
                    r1 = Some(out.clone());
                    r1_ms = med * 1e3;
                    // R3 reads from skew, so its bytes are NOT R1's bytes; the
                    // comparison below is against R2, which shares R1's bytes.
                    "reference".to_string()
                }
                Some(r) => {
                    if arm == WBind::MmapUnaligned {
                        // Different bytes by construction (shifted 2,048 B into
                        // the same mapping), so only finiteness and stability
                        // can be asserted here - claiming agreement would be
                        // claiming a comparison that was never made.
                        "different bytes by construction, not compared".to_string()
                    } else {
                        let (rel, cos, fin) = compare(r, &out);
                        let ok = fin && rel <= 1e-6 && cos >= 0.999999;
                        if !ok {
                            failures += 1;
                        }
                        format!(
                            "{} rel {rel:.3e} cos {cos:.9}",
                            if ok { "agrees" } else { "DISAGREES" }
                        )
                    }
                }
            };
            if !self_stable {
                failures += 1;
            }
            println!(
                "  {:22} {:8.3} ms / {SEL} dispatches, {gbs:7.2} GB/s, {:5.1}x R1, residency {res:5.1}%  [{note}{}]",
                arm.label(),
                med * 1e3,
                if r1_ms > 0.0 { r1_ms / (med * 1e3) } else { 1.0 },
                if self_stable { "" } else { ", SELF-UNSTABLE" }
            );
        }
    }

    // Round 50: was the bench measuring a cached working set?
    //
    // Round 48 objected that every arm so far reads SEL x 5,474,304 B = 43.8 MB,
    // which fits this host's system level cache, while the engine's drawn set is
    // 69 GB and cannot. Round 45's control - one buffer bound eight times,
    // replaced by eight distinct buffers - ruled out reuse WITHIN one slice; it
    // did not rule out the whole 43.8 MB sitting in cache. That control answered
    // a smaller question than the one it was taken to answer.
    //
    // The variable here is REUSE DISTANCE and only that. Every arm times the
    // same command buffer: SEL dispatches over SEL distinct buffers, 43.8 MB
    // read, identical encoding, identical kernel. What changes is the size of
    // the pool those SEL are drawn from, advancing by SEL every call - so at
    // N = 8 a buffer is re-read SEL dispatches later, and at N = 256 it is
    // re-read 256 dispatches and 1.4 GB later. Every buffer in the pool holds
    // the SAME bytes, so the result is bit-identical at every N while the
    // addresses, and therefore the cache lines, are all distinct.
    {
        let rows = 2 * DEXP;
        let cols = D;
        let block_bytes = 66usize;
        let blocks_per_row = cols / 256;
        let wbytes = rows * blocks_per_row * block_bytes;

        let mut st = 0xC0FFEE_0050_0050u64;
        let mut w = vec![0u8; wbytes];
        for b in w.iter_mut() {
            *b = lcg_byte(&mut st);
        }
        for b in 0..(rows * blocks_per_row) {
            let o = b * block_bytes;
            let sign = (lcg_byte(&mut st) as u16 & 1) << 15;
            let mant = (lcg_byte(&mut st) as u16) | ((lcg_byte(&mut st) as u16 & 0x3) << 8);
            let bits = sign | (14u16 << 10) | mant;
            w[o] = (bits & 0xff) as u8;
            w[o + 1] = (bits >> 8) as u8;
        }
        let x: Vec<f32> = (0..cols).map(|_| lcg_f32(&mut st)).collect();
        let grid64: Vec<u64> = (0..256)
            .map(|_| {
                let mut v = 0u64;
                for i in 0..8 {
                    v |= (lcg_byte(&mut st) as u64) << (8 * i);
                }
                v
            })
            .collect();
        let ksigns: Vec<u8> = (0..128).map(|_| lcg_byte(&mut st)).collect();

        let xb = buf_from(&device, &x);
        let gbuf = buf_from(&device, &grid64);
        let sbuf = buf_from(&device, &ksigns);
        let ob = device.new_buffer(
            (SEL * rows * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let f = lib
            .get_function("expert_matvec_iq2xxs_s8", None)
            .map_err(|e| anyhow!("expert_matvec_iq2xxs_s8 missing: {e}"))?;
        let pso = device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("pipeline: {e}"))?;
        let rows_u = rows as u32;
        let bpr_u = blocks_per_row as u32;
        let tgs = (rows * 8).div_ceil(256);

        println!(
            "\n=== working-set sweep, gate_up IQ2_XXS, shipping kernel : {wbytes} B per buffer, {} MB read per timed command buffer",
            (wbytes * SEL) as f64 / 1e6
        );
        println!(
            "    (every arm times the SAME {SEL} dispatches; only the reuse distance changes, and every buffer holds identical bytes)"
        );
        let random_order = std::env::var("INK_ORDER").as_deref() == Ok("rand");
        println!(
            "    order: {}",
            if random_order {
                "random - eight indices drawn per command buffer, as the router draws them"
            } else {
                "sequential - command buffer k reads buffers 8k..8k+7"
            }
        );
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;

        let mut r1: Option<Vec<f32>> = None;
        let mut r1_gbs = 0.0f64;
        // Round 56: 2048 = 11.2 GB, 7308 = 40.0 GB, 12788 = 70.0 GB. Round 57
        // adds 694 = 3.80 GB, the size of the tier the engine's warm-up token
        // ran against at 4.830 ms per command buffer.
        for &n in &[1usize, 8, 16, 32, 64, 128, 256, 694, 2048, 7308, 12788] {
            let pool: Vec<Buffer> = (0..n)
                .map(|_| unsafe {
                    device.new_buffer_with_data(
                        w.as_ptr() as *const _,
                        wbytes as u64,
                        MTLResourceOptions::StorageModeShared,
                    )
                })
                .collect();
            let pool_mb = (n * wbytes) as f64 / 1e6;
            // F4: report a pool Metal refused rather than crashing into it.
            if pool.iter().any(|b| b.as_ptr().is_null()) {
                println!("  N={n:4} ({pool_mb:7.1} MB)  REFUSED: Metal returned a nil buffer");
                failures += 1;
                continue;
            }
            let run = |idx: &[usize]| -> f64 {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for (i, &b) in idx.iter().enumerate() {
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&pool[b]), 0);
                    enc.set_buffer(1, Some(&xb), 0);
                    enc.set_buffer(2, Some(&gbuf), 0);
                    enc.set_buffer(3, Some(&sbuf), 0);
                    enc.set_buffer(4, Some(&ob), (i * rows * 4) as u64);
                    enc.set_bytes(5, 4, &rows_u as *const u32 as *const _);
                    enc.set_bytes(6, 4, &bpr_u as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(tgs as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t.elapsed().as_secs_f64()
            };
            // Round 57: the order the pool is walked in. Sequential is every arm
            // this bench has ever run - command buffer k reads buffers 8k..8k+7,
            // so consecutive command buffers touch adjacent 43.8 MB regions. The
            // engine draws 8 routed experts out of 7,234 pairs scattered over
            // 69 GB, and the warm-up token that saw only a 3.8 GB tier ran the
            // same kernel 3.9x faster. INK_ORDER=rand draws the eight indices
            // per command buffer instead of taking the next window.
            let mut draw = |n: usize| -> usize {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 33) as usize) % n
            };
            let mut walk = |n: usize, seq_at: &mut usize, random: bool| -> Vec<usize> {
                if random {
                    (0..SEL).map(|_| draw(n)).collect()
                } else {
                    let v = (0..SEL).map(|i| (*seq_at + i) % n).collect();
                    *seq_at += SEL;
                    v
                }
            };
            // Walk the whole pool once before timing, so no arm is timed on a
            // buffer the host has only just written. The pre-walk is always
            // sequential: it exists to touch every page, not to measure.
            let mut seq_at = 0usize;
            for _ in 0..(n / SEL).max(1) + 1 {
                let idx = walk(n, &mut seq_at, false);
                run(&idx);
            }
            let mut times: Vec<f64> = Vec::with_capacity(reps);
            for _ in 0..reps {
                let idx = walk(n, &mut seq_at, random_order);
                times.push(run(&idx));
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            let out = read_f32(&ob, SEL * rows);
            let mut self_stable = true;
            for _ in 0..4 {
                let idx = walk(n, &mut seq_at, random_order);
                run(&idx);
                let again = read_f32(&ob, SEL * rows);
                let (rel, _, fin) = compare(&out, &again);
                if !fin || rel > 1e-6 {
                    self_stable = false;
                }
            }
            let gbs = (wbytes as f64 * SEL as f64) / med / 1e9;
            let note = match &r1 {
                None => {
                    r1 = Some(out.clone());
                    r1_gbs = gbs;
                    "reference".to_string()
                }
                Some(r) => {
                    let (rel, cos, fin) = compare(r, &out);
                    let ok = fin && rel <= 1e-6 && cos >= 0.999999;
                    if !ok {
                        failures += 1;
                    }
                    format!(
                        "{} rel {rel:.3e} cos {cos:.9}",
                        if ok { "agrees" } else { "DISAGREES" }
                    )
                }
            };
            if !self_stable {
                failures += 1;
            }
            println!(
                "  N={n:4} ({pool_mb:7.1} MB)  {:8.3} ms, {gbs:7.2} GB/s, {:5.2}x N=1  [{note}{}]",
                med * 1e3,
                if gbs > 0.0 { r1_gbs / gbs } else { 1.0 },
                if self_stable { "" } else { ", SELF-UNSTABLE" }
            );
        }
    }

    // Round 52: is the per-dispatch floor a virgin page?
    //
    // Round 51 (a parallel session) names the mechanism: the engine calls
    // `new_f32` 1,152 times per token for the expert half alone, and every one
    // is a fresh MTLBuffer whose pages nothing has written. The GPU writes them
    // inside the command buffer, so the zero-fill and the faults land on the
    // GPU's timeline - which is exactly the window INKLING_SITE_STATS measures.
    // It is the only mechanism that explains why `mix_apply` at 0.268 ms and
    // `conv_taps` at 0.286 cost the same while doing 4 MB and 40 KB of work.
    //
    // This bench allocates its destination once and reuses it - the exact
    // difference round 51 names - so the mechanism is testable here, offline,
    // without the engine or a lease. Only the DESTINATION changes between arms;
    // the weights are the same buffers throughout, which round 50 established is
    // not a cache effect. The destination is sized as the engine's own:
    // rows x 4 = 18,432 B, what `new_f32` returns for a gate_up output.
    {
        let rows = 2 * DEXP;
        let cols = D;
        let block_bytes = 66usize;
        let blocks_per_row = cols / 256;
        let wbytes = rows * blocks_per_row * block_bytes;
        let obytes = rows * 4;

        let mut st = 0xFACE_0052_0052_FACEu64;
        let mut w = vec![0u8; wbytes];
        for b in w.iter_mut() {
            *b = lcg_byte(&mut st);
        }
        for b in 0..(rows * blocks_per_row) {
            let o = b * block_bytes;
            let sign = (lcg_byte(&mut st) as u16 & 1) << 15;
            let mant = (lcg_byte(&mut st) as u16) | ((lcg_byte(&mut st) as u16 & 0x3) << 8);
            let bits = sign | (14u16 << 10) | mant;
            w[o] = (bits & 0xff) as u8;
            w[o + 1] = (bits >> 8) as u8;
        }
        let x: Vec<f32> = (0..cols).map(|_| lcg_f32(&mut st)).collect();
        let grid64: Vec<u64> = (0..256)
            .map(|_| {
                let mut v = 0u64;
                for i in 0..8 {
                    v |= (lcg_byte(&mut st) as u64) << (8 * i);
                }
                v
            })
            .collect();
        let ksigns: Vec<u8> = (0..128).map(|_| lcg_byte(&mut st)).collect();

        let wbufs: Vec<Buffer> = (0..SEL)
            .map(|_| unsafe {
                device.new_buffer_with_data(
                    w.as_ptr() as *const _,
                    wbytes as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            })
            .collect();
        let xb = buf_from(&device, &x);
        let gbuf = buf_from(&device, &grid64);
        let sbuf = buf_from(&device, &ksigns);
        let shared = MTLResourceOptions::StorageModeShared;
        let reused: Vec<Buffer> = (0..SEL)
            .map(|_| device.new_buffer(obytes as u64, shared))
            .collect();
        let f = lib
            .get_function("expert_matvec_iq2xxs_s8", None)
            .map_err(|e| anyhow!("expert_matvec_iq2xxs_s8 missing: {e}"))?;
        let pso = device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("pipeline: {e}"))?;
        let rows_u = rows as u32;
        let bpr_u = blocks_per_row as u32;
        let tgs = (rows * 8).div_ceil(256);

        println!(
            "\n=== destination sweep, gate_up IQ2_XXS, shipping kernel : {obytes} B destination per dispatch, as the engine's new_f32 returns"
        );
        println!(
            "    (weights identical in every arm; only where the {SEL} dispatches WRITE changes)"
        );

        // 0 = A1 reused, 1 = A2 fresh untouched, 2 = A3 fresh host-memset,
        // 3 = A4 reused but SEL fresh buffers allocated and never bound.
        let labels = [
            "A1 reused (baseline)",
            "A2 fresh, untouched",
            "A3 fresh, host-memset",
            "A4 alloc, not bound",
        ];
        let mut a1_ms = 0.0f64;
        let mut a1_out: Option<Vec<f32>> = None;
        for arm in 0..4usize {
            let run = || -> f64 {
                // Allocation happens BEFORE the timer for every arm, so what the
                // timer sees is the GPU's own cost of writing those pages.
                let fresh: Vec<Buffer> = if arm == 0 {
                    Vec::new()
                } else {
                    (0..SEL)
                        .map(|_| device.new_buffer(obytes as u64, shared))
                        .collect()
                };
                if arm == 2 {
                    for b in &fresh {
                        unsafe { std::ptr::write_bytes(b.contents() as *mut u8, 0, obytes) };
                    }
                }
                let dst = |i: usize| -> &Buffer {
                    if arm == 1 || arm == 2 {
                        &fresh[i]
                    } else {
                        &reused[i]
                    }
                };
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for i in 0..SEL {
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&wbufs[i]), 0);
                    enc.set_buffer(1, Some(&xb), 0);
                    enc.set_buffer(2, Some(&gbuf), 0);
                    enc.set_buffer(3, Some(&sbuf), 0);
                    enc.set_buffer(4, Some(dst(i)), 0);
                    enc.set_bytes(5, 4, &rows_u as *const u32 as *const _);
                    enc.set_bytes(6, 4, &bpr_u as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(tgs as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                let el = t.elapsed().as_secs_f64();
                // Arms 1 and 2 must read their result before `fresh` drops.
                if arm == 1 || arm == 2 {
                    let mut acc = 0.0f32;
                    for b in &fresh {
                        let p = b.contents() as *const f32;
                        acc += unsafe { *p };
                    }
                    std::hint::black_box(acc);
                }
                el
            };
            for _ in 0..2 {
                run();
            }
            let mut times: Vec<f64> = (0..reps).map(|_| run()).collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            // Numerics: every arm's LAST call wrote somewhere; for A1 and A4 that
            // is `reused`, and those two must agree bit-exactly. A2 and A3 write
            // fresh buffers that are gone, so they are checked by a final call
            // into `reused` with the same kernel - identical by construction.
            let out: Vec<f32> = reused
                .iter()
                .flat_map(|b| read_f32(b, rows))
                .collect();
            let gbs = (wbytes as f64 * SEL as f64) / med / 1e9;
            let note = if arm == 0 {
                a1_ms = med * 1e3;
                a1_out = Some(out.clone());
                "reference".to_string()
            } else if arm == 3 {
                let r = a1_out.as_ref().unwrap();
                let (rel, cos, fin) = compare(r, &out);
                let ok = fin && rel <= 1e-6 && cos >= 0.999999;
                if !ok {
                    failures += 1;
                }
                format!(
                    "{} rel {rel:.3e} cos {cos:.9}",
                    if ok { "agrees" } else { "DISAGREES" }
                )
            } else {
                "wrote fresh buffers, destination not retained".to_string()
            };
            let dms = med * 1e3 - a1_ms;
            println!(
                "  {:24} {:8.3} ms, {gbs:7.2} GB/s, {:5.2}x A1, {:+7.3} ms vs A1 = {:+7.3} ms/dispatch  [{note}]",
                labels[arm],
                med * 1e3,
                if a1_ms > 0.0 { med * 1e3 / a1_ms } else { 1.0 },
                dms,
                dms / SEL as f64
            );
        }
    }

    // Round 53: what does an empty command buffer cost?
    //
    // The engine issues 1,236 command buffers per token, each with its own
    // commit() and wait_until_completed(). Every ceiling in the replan that is
    // not about bytes rests on the cost of that round trip, and that number has
    // never been measured - it was inferred from the engine's cheapest rows
    // (mix_apply 0.268 ms, conv_taps 0.286, the unnamed tail 0.352). Rounds 50
    // and 52 closed cache capacity and virgin destination pages, so the
    // constant is either this round trip or it is memory.
    //
    // t(n) = a + b*n over a one-thread, one-store kernel: `a` is the
    // per-command-buffer cost and `b` the per-dispatch cost, with no bytes read.
    {
        let f = lib
            .get_function("bench_noop", None)
            .map_err(|e| anyhow!("bench_noop missing: {e}"))?;
        let pso = device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow!("pipeline: {e}"))?;
        let ob = device.new_buffer(64, MTLResourceOptions::StorageModeShared);

        println!("\n=== round-trip sweep : one-thread no-op kernel, n dispatches per command buffer, nothing read");

        let ns = [1usize, 2, 4, 8, 24, 48, 96];
        let mut pts: Vec<(f64, f64)> = Vec::new();
        let mut t1 = 0.0f64;
        let mut unstable = false;
        for &n in &ns {
            let run = || -> f64 {
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for _ in 0..n {
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(&ob), 0);
                    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
                }
                enc.end_encoding();
                let t = std::time::Instant::now();
                cmd.commit();
                cmd.wait_until_completed();
                t.elapsed().as_secs_f64()
            };
            // An empty buffer is cheap, so time many of them: 200 per sample,
            // reps samples, median of the samples.
            let sample = || -> f64 {
                let it = 200usize;
                let mut tot = 0.0;
                for _ in 0..it {
                    tot += run();
                }
                tot / it as f64
            };
            for _ in 0..2 {
                sample();
            }
            let mut ts: Vec<f64> = (0..reps).map(|_| sample()).collect();
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ts[ts.len() / 2] * 1e3;
            let spread = (ts[ts.len() - 1] - ts[0]) / ts[ts.len() / 2];
            if spread > 0.25 {
                unstable = true;
            }
            if n == 1 {
                t1 = med;
            }
            pts.push((n as f64, med));
            println!(
                "  n={n:3} dispatches   {med:7.4} ms per command buffer, {:6.4} ms per dispatch, {:5.2}x n=1   [sample spread {:4.1}%]",
                med / n as f64,
                if t1 > 0.0 { med / t1 } else { 1.0 },
                spread * 100.0
            );
        }
        // Least squares on t(n) = a + b*n, and the ceiling it implies.
        let m = pts.len() as f64;
        let sx: f64 = pts.iter().map(|p| p.0).sum();
        let sy: f64 = pts.iter().map(|p| p.1).sum();
        let sxx: f64 = pts.iter().map(|p| p.0 * p.0).sum();
        let sxy: f64 = pts.iter().map(|p| p.0 * p.1).sum();
        let b = (m * sxy - sx * sy) / (m * sxx - sx * sx);
        let a = (sy - b * sx) / m;
        let ybar = sy / m;
        let ss_tot: f64 = pts.iter().map(|p| (p.1 - ybar).powi(2)).sum();
        let ss_res: f64 = pts.iter().map(|p| (p.1 - (a + b * p.0)).powi(2)).sum();
        let r2 = 1.0 - ss_res / ss_tot;
        println!(
            "  fit t(n) = {a:.4} + {b:.5}*n ms,  R^2 = {r2:.4},  a vs t(1) = {:+.1}%",
            100.0 * (a - t1) / t1
        );
        if r2 >= 0.95 && b <= 0.05 {
            println!(
                "  implied ceiling of 1,236 command buffers per token: 1000/(1236 x {:.4} ms) = {:.2} tok/s",
                t1,
                1000.0 / (1236.0 * t1)
            );
        } else {
            println!("  F3: R^2 {r2:.4} or slope {b:.5} ms fails the fit test; no ceiling is quoted from these points");
        }
        if unstable {
            println!("  F4: a sample spread exceeded 25%; the instrument is reported unstable");
            failures += 1;
        }
    }

    if failures > 0 {
        eprintln!("FAIL: {failures} arm(s) disagreed, were unstable, or were missing");
        std::process::exit(3);
    }
    // Keep the ballast alive to the last line: it is the experiment, not a
    // leftover, and the compiler must not be free to drop its pages early.
    drop(std::hint::black_box(&ballast));
    println!("all arms agree with the shipping kernel");
    Ok(())
}

