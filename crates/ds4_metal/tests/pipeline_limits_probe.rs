//! What do the attention kernels actually cost in registers and occupancy?
//!
//! Attention runs ~3x below our GEMM. Four structural explanations have been measured and
//! rejected (S/P round trip, half KV ring, occupancy via smaller KB, V-from-ring with a larger
//! KB), and a per-block-overhead model derived from one datapoint predicted a win that was
//! wrong in sign. So stop hypothesising and ask the COMPILER: maxTotalThreadsPerThreadgroup is
//! its own report of how many threads fit given the registers a kernel allocates.
//!
//!   cargo test -p ds4_metal --release --test pipeline_limits_probe -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

#[test]
#[ignore]
fn pipeline_occupancy_limits() {
    let d = MetalDispatcher::new().expect("dispatcher");
    println!(
        "\n{:34} {:>8} {:>8} {:>10}  {}",
        "pipeline", "maxTPT", "execW", "tgMem", "note"
    );
    for (name, maxt, w, mem) in d.probe_pipeline_limits() {
        // maxTPT of 1024 = unconstrained by registers. Our attention dispatches 128 threads,
        // so a limit at or above 128 does not block the dispatch — but a LOW ceiling still
        // means high per-thread register use, hence fewer simdgroups resident per core.
        let note = if maxt >= 1024 {
            "registers not limiting"
        } else if maxt >= 512 {
            "moderate register use"
        } else if maxt >= 256 {
            "HIGH register use"
        } else {
            "VERY HIGH — occupancy capped"
        };
        println!("{name:34} {maxt:>8} {w:>8} {mem:>9}B  {note}");
    }
    println!(
        "\n  Attention dispatches 128 threads/threadgroup; the GEMMs dispatch 128 (mm) or 32."
    );
}
