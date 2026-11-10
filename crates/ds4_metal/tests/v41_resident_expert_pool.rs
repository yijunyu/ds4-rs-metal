//! Would a RESIDENT expert pool let the MoE read in place, and drop the slab copy?
//!
//! The walk copies six experts into an allocated slab every layer -- 1.80 GB and
//! 58 ms a token -- because reading them in place through a no-copy window over
//! the file measured 3.46x slower end to end. The slab is therefore load-bearing,
//! and the open question is WHY the in-place read is slow, because the answer
//! decides whether the copy can be removed.
//!
//! Three arms were already available and they narrow it to one question:
//!
//! | arm | mapping | bound size | access | token |
//! |---|---|---|---|---|
//! | slab (default) | anonymous | 14.5 MB | packed 0..5 | 0.4 s |
//! | slab + `MOE_SLAB_PAD=900 MB` | anonymous | 900 MB | packed 0..5 | 0.4 s |
//! | `MOE_SLAB=0` | file-backed | 885 MB | scattered of 384 | 2.8 s |
//!
//! The padded arm rules out the bound range's SIZE: 900 MB of anonymous memory
//! binds as cheaply as 14.5 MB. And GPU-busy time is ~100 ms in every arm, so
//! the 2.4 extra seconds are not the kernel either -- `routed_moe` shows 51 ms a
//! layer of HOST time.
//!
//! But those three cannot separate the two remaining explanations, because every
//! fast arm is also a PACKED arm. Either the file-backed mapping is what costs,
//! or scattering the reads across 384 experts is. This is the missing fourth
//! row: ANONYMOUS memory, the full 885 MB bound, SCATTERED ids -- one layer's
//! three expert tensors copied into owned buffers and read exactly as the
//! file-backed arm reads them.
//!
//! If the owned arm is fast, the penalty is file-backing and a resident pool
//! removes the 58 ms a token. If it is slow, the scatter is the cost, the slab
//! is the right answer, and residency buys nothing -- which is what the previous
//! session concluded from DENSE tensors of 9.7-34.4 MB, a range 26-90x smaller
//! than what the MoE binds, so that conclusion does not reach this case.
//!
//! A probe, not a gate: it prints, and asserts only that the two arms agree
//! numerically. A timing assertion on a shared box is a flake.

#![cfg(target_os = "macos")]

use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::V41Source;
use std::path::PathBuf;

/// Entropy for the selection sequence. A FIXED seed is the bug this probe's
/// comment describes, and it has bitten this campaign before in the engram
/// harness, so the seed comes from the OS and not from a literal.
fn getrandom(buf: &mut [u8]) {
    use std::io::Read;
    std::fs::File::open("/dev/urandom").expect("urandom").read_exact(buf).expect("entropy");
}

fn iq1s_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn a_resident_expert_pool_read_in_place_against_a_file_backed_one() {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was measured.", dir.display());
        return;
    }
    // The in-place path, in both arms. Set before the bridge reads it.
    std::env::set_var("DS4_V41_MOE_SLAB", "0");

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    // SAFETY: `g` owns the mappings and is declared before `bridge`.
    let slices = g.shard_slices();
    for sl in &slices {
        unsafe { bridge.register_mapping(sl) };
    }

    // Layer 0, the shape the walk runs: 5120 -> 2304 -> 5120, 6 of 384.
    const LAYER: usize = 0;
    let (gate_ty, up_ty, down_ty) = src.expert_types(LAYER).expect("expert types");
    assert_eq!(gate_ty, up_ty, "gate and up must share a type for the paired arm");
    let quant = MoeExpertQuant { gate_up: gate_ty, down: down_ty };
    let names = [
        format!("blk.{LAYER}.ffn_gate_exps.weight"),
        format!("blk.{LAYER}.ffn_up_exps.weight"),
        format!("blk.{LAYER}.ffn_down_exps.weight"),
    ];
    let mapped: Vec<&[u8]> = names
        .iter()
        .map(|n| src.span(n).unwrap_or_else(|e| panic!("{n}: {e}")).bytes)
        .collect();
    let total: usize = mapped.iter().map(|b| b.len()).sum();
    eprintln!(
        "layer {LAYER}: gate/up {:?}, down {:?}, {} MB bound a role, {:.2} GB a layer",
        gate_ty,
        down_ty,
        mapped[0].len() / 1_000_000,
        total as f64 / 1e9
    );

    // Six experts scattered across the 384, which is what a real route looks
    // like -- NOT 0..5, since packing is precisely the variable under test.
    //
    // ⛔AND A FRESH SIX EVERY REP. The first version of this probe pinned one
    // selection and repeated it, which measured a RE-READ of 14.5 MB already
    // wired by the previous rep: 1.02 ms a layer, against the 51.36 ms a layer
    // the same code path shows in the full walk. A 50x disagreement with a
    // number already in hand is the tell. Each rep must touch pages this
    // process has not touched, because that is what a token does -- 40 layers x
    // 6 of 384, scattered over 115 GB, none of it the same twice.
    let mut seed = {
        let mut b = [0u8; 8];
        getrandom(&mut b);
        u64::from_le_bytes(b) | 1
    };
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let fresh = |n: &mut dyn FnMut() -> u64| -> Vec<i32> {
        let mut v: Vec<i32> = Vec::new();
        while v.len() < 6 {
            let e = (n() % 384) as i32;
            if !v.contains(&e) {
                v.push(e);
            }
        }
        v
    };
    let weights = vec![1.0f32 / 6.0; 6];
    let x = vec![0.01f32; 5120];
    let (mid, out, nexp) = (2304u32, 5120u32, 384u32);
    let clamp = 7.0f32;

    let run = |spans: [ExpertSpan<'_>; 3], selected: &[i32]| -> (Vec<f32>, f64, u64) {
        bridge.reset_cost();
        let t = std::time::Instant::now();
        let r = bridge
            .routed_moe_ids(
                quant, spans[0], spans[1], spans[2], selected, 0, &x, &weights, mid, out,
                nexp, clamp, None
            )
            .expect("routed moe");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        (r.out, ms, bridge.cost().gpu_ns)
    };
    fn span_of(b: &[u8]) -> ExpertSpan<'_> {
        ExpertSpan { bytes: b, offset: 0 }
    }

    // Arm B's buffers are allocated and written ONCE, before the timed reps.
    // That is not a thumb on the scale, it is the design under test: a resident
    // pool pays its wiring at load and keeps it, which is exactly the property
    // being priced.
    let owned: Vec<Vec<u8>> = mapped.iter().map(|b| b.to_vec()).collect();
    for o in &owned {
        unsafe { bridge.register_mapping(o) };
    }

    // Counterbalanced per selection, so neither arm always runs first on pages
    // the other then finds warm.
    const REPS: usize = 8;
    let mut a_ms = Vec::new();
    let mut a_gpu = Vec::new();
    let mut b_ms = Vec::new();
    let mut b_gpu = Vec::new();
    let mut a_out = Vec::new();
    let mut b_out = Vec::new();
    for i in 0..REPS {
        let sel = fresh(&mut next);
        let file = [span_of(mapped[0]), span_of(mapped[1]), span_of(mapped[2])];
        let anon = [span_of(&owned[0]), span_of(&owned[1]), span_of(&owned[2])];
        let (ao, am, ag, bo, bm, bg) = if i % 2 == 0 {
            let (ao, am, ag) = run(file, &sel);
            let (bo, bm, bg) = run(anon, &sel);
            (ao, am, ag, bo, bm, bg)
        } else {
            let (bo, bm, bg) = run(anon, &sel);
            let (ao, am, ag) = run(file, &sel);
            (ao, am, ag, bo, bm, bg)
        };
        a_ms.push(am);
        a_gpu.push(ag as f64 / 1e6);
        b_ms.push(bm);
        b_gpu.push(bg as f64 / 1e6);
        a_out = ao;
        b_out = bo;
    }

    let (am, bm) = (median(a_ms.clone()), median(b_ms.clone()));
    let (ag, bg) = (median(a_gpu.clone()), median(b_gpu.clone()));
    eprintln!("  file-backed, scattered : {am:7.2} ms a layer   GPU {ag:6.2} ms");
    eprintln!("  owned/anon, scattered  : {bm:7.2} ms a layer   GPU {bg:6.2} ms");
    eprintln!("  file-backed / owned    : {:.2}x", am / bm);
    eprintln!(
        "  a token at 40 layers   : {:.2} s vs {:.2} s   (the slab path is ~0.40 s)",
        am * 40.0 / 1e3,
        bm * 40.0 / 1e3
    );

    // Arm C: the same call, but walking ALL 40 LAYERS so the token binds every
    // expert tensor the way the real walk does -- 120 windows over ~106 GB,
    // against the 2.65 GB the two arms above bind between them.
    //
    // This is here because arms A and B agree at 1.05x and both run at ~1.2 ms
    // a layer, while the identical code path inside the full walk costs 51.36 ms
    // a layer. A 40x disagreement with a number already in hand cannot be left
    // standing, and the candidate explanation is the only thing that differs:
    // the TOTAL no-copy range bound across a token. If per-layer cost climbs as
    // the layers accumulate, the cost is residency pressure and not the mapping,
    // the read pattern, or any single window's size.
    eprintln!("  --- arm C: all 40 layers, TWICE, binding every expert tensor ---");
    // TWO PASSES, because one cannot distinguish the two live explanations.
    //
    // Pass 1 binds each layer's windows for the first time and reads them once.
    // Pass 2 reads the SAME 120 windows again, now already bound and already
    // touched, with the aggregate footprint unchanged at ~106 GB.
    //
    //   pass 2 cheap  => the cost is FIRST TOUCH of a newly bound window, and
    //                    the walk re-pays it every token only because something
    //                    evicts between tokens -- which is what a residency set
    //                    exists to prevent.
    //   pass 2 costly => the cost is per USE at a large aggregate footprint, and
    //                    pinning cannot help, least of all for mmap views which
    //                    a residency set must never hold anyway.
    //
    // Needed because the per-layer sweep refuted the shape I first wrote down:
    // the step is at LAYER 1, ~5.3 GB bound, not at the 48-64 GiB where this
    // machine's recorded residency-set step sits. Layer 0 looked free only
    // because arms A and B had just used it sixteen times -- which is itself the
    // hint that a REPEATED touch is the cheap one.
    let mut per_layer = Vec::new();
    let mut pass2 = Vec::new();
    for pass in 0..2u32 {
    for il in 0..40usize {
        let (gt, ut, dt) = match src.expert_types(il) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("    layer {il}: {e}");
                continue;
            }
        };
        if gt != ut {
            continue;
        }
        let q = MoeExpertQuant { gate_up: gt, down: dt };
        let n = [
            format!("blk.{il}.ffn_gate_exps.weight"),
            format!("blk.{il}.ffn_up_exps.weight"),
            format!("blk.{il}.ffn_down_exps.weight"),
        ];
        let m: Vec<&[u8]> = n.iter().map(|x| src.span(x).expect("span").bytes).collect();
        let sel = fresh(&mut next);
        bridge.reset_cost();
        let t = std::time::Instant::now();
        bridge
            .routed_moe_ids(
                q, span_of(m[0]), span_of(m[1]), span_of(m[2]), &sel, 0, &x, &weights, mid,
                out, nexp, clamp, None
            )
            .expect("routed moe");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if pass == 0 {
            per_layer.push(ms);
        } else {
            pass2.push(ms);
        }
    }
    }
    for (il, (a, b)) in per_layer.iter().zip(&pass2).enumerate() {
        if il % 8 == 0 || il == 39 {
            eprintln!(
                "    layer {il:2}: pass1 {a:7.2} ms   pass2 {b:7.2} ms   (bound ~{:5.1} GB)",
                (il + 1) as f64 * 2.65
            );
        }
    }
    if !pass2.is_empty() {
        // ⭐The controlled comparison, and it was not planned: LAYER 0, the same
        // window and the same bytes, read once when ~2.6 GB was bound and again
        // when ~106 GB was. Warmth is held -- it had already been used sixteen
        // times before pass 1 -- so the footprint is the only thing that
        // changed, and it is worth ~30x.
        eprintln!(
            "  ⭐layer 0, SAME window: {:.2} ms at ~2.6 GB bound -> {:.2} ms at ~106 GB, {:.0}x",
            per_layer[0],
            pass2[0],
            pass2[0] / per_layer[0]
        );
        eprintln!(
            "  PASS 1 median {:.2} ms   PASS 2 median {:.2} ms   {:.1}x",
            median(per_layer.clone()),
            median(pass2.clone()),
            median(per_layer.clone()) / median(pass2.clone())
        );
    }
    if per_layer.len() >= 8 {
        // The shape is a STEP, not a ramp: the first layer bound is free and
        // everything after it pays, so a first-half/second-half comparison
        // would hide the finding. Layer 0 against the median of the rest is the
        // contrast that matters.
        let rest = median(per_layer[1..].to_vec());
        eprintln!(
            "  layer 0 (2.65 GB bound) {:.2} ms   vs median of layers 1-39 {:.2} ms   {:.0}x",
            per_layer[0],
            rest,
            rest / per_layer[0]
        );
        eprintln!(
            "  whole-token sum over 40 layers: {:.2} s   (the walk's slab=0 showed 2.05 s)",
            per_layer.iter().sum::<f64>() / 1e3
        );
    }

    // The only assertion: the two arms are the same computation. If this fails
    // the timing above compares two different things.
    assert_eq!(a_out.len(), b_out.len());
    let worst = a_out
        .iter()
        .zip(&b_out)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst == 0.0,
        "the two arms disagree by {worst}; they are not the same computation"
    );
}
