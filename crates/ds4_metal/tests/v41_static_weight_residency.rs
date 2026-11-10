//! Does a no-copy window over the mmap cost a Q6_K matvec anything, the way it
//! cost the routed MoE 3.46x?
//!
//! The routed experts were 32x faster read out of an allocated slab than out of
//! a no-copy window over the file, and that measurement is why the slab exists.
//! Every OTHER weight in the walk is still read through a window: the attention
//! projections, the attention output and the shared expert are about 5.0 GB of
//! Q6_K a token between them. If the same penalty applies to them, copying them
//! into allocated buffers once would be the largest remaining lever; if it does
//! not, the penalty is specific to the MoE's access pattern and the census's
//! arithmetic needs another explanation.
//!
//! So this measures ONE real tensor two ways, with everything else held: the
//! same kernel, the same shape, the same bytes, the same bridge.
//!
//! It is a probe, not a gate: it prints, and asserts only that the three paths
//! agree numerically, because a timing assertion on a shared machine is a flake.
//!
//! MEASURED 2026-10-22 on M1 Ultra, UD-IQ1_S on internal NVMe: file-backed
//! against anonymous is 1.14x, 1.08x and 0.97x over 9 reps. So the lever is
//! RULED OUT -- the MoE's 32x was specific to its access pattern (eight rows a
//! threadgroup at a ~1000-byte stride), not to file-backing as such. Keep this
//! probe: it is the thing that would notice if that ever stopped being true.

#![cfg(target_os = "macos")]

use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};
use ds4_metal::v41_gpu::V41Source;
use std::path::PathBuf;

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
fn file_backed_and_anonymous_no_copy_views_cost_the_same() {
    let dir = iq1s_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}. Nothing was measured.", dir.display());
        return;
    }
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

    // Three real tensors spanning the shapes the walk actually runs, all Q6_K
    // in this export: the shared expert's gate, its down, and attn_q_b.
    let cases: &[(&str, u32, u32)] = &[
        ("blk.0.ffn_gate_shexp.weight", 5120, 2304),
        ("blk.0.ffn_down_shexp.weight", 2304, 5120),
        ("blk.0.attn_q_b.weight", 1280, 32768),
    ];
    const REPS: usize = 9;

    println!(
        "{:<30} {:>7} {:>9} {:>9} {:>10} {:>9}",
        "tensor", "MB", "mmap ms", "fresh ms", "heap ms", "mmap/heap"
    );
    for (name, in_dim, out_dim) in cases {
        let Ok(sp) = src.span(name) else {
            eprintln!("SKIP {name}: not in this export");
            continue;
        };
        let w = sp.bytes;
        let x: Vec<f32> = (0..*in_dim).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
        let mb = w.len() as f64 / 1e6;

        // The window path: `weight_buffer` finds the registered mapping and
        // hands the kernel a no-copy view.
        let mut win = Vec::new();
        let mut first = None;
        for _ in 0..REPS {
            let t = std::time::Instant::now();
            let got = bridge
                .matmul_plain(w, PlainWeight::Q6_K, *in_dim, *out_dim, &x)
                .expect("the window matvec ran");
            win.push(t.elapsed().as_secs_f64() * 1e3);
            if first.is_none() {
                first = Some(got);
            }
        }

        // The copied path: the same bytes in a Vec the bridge has NOT been told
        // about, so `weight_buffer` falls through to `new_buffer_with_data`.
        // That is the one difference between the two arms.
        let owned = w.to_vec();
        let mut cop = Vec::new();
        let mut second = None;
        for _ in 0..REPS {
            let t = std::time::Instant::now();
            let got = bridge
                .matmul_plain(&owned, PlainWeight::Q6_K, *in_dim, *out_dim, &x)
                .expect("the copied matvec ran");
            cop.push(t.elapsed().as_secs_f64() * 1e3);
            if second.is_none() {
                second = Some(got);
            }
        }

        // The arm that actually answers the question. Registering the OWNED
        // copy makes `weight_buffer` treat it like any other mapping, so this
        // is also a no-copy view and also cached -- the only remaining
        // difference from the first arm is that the pages are anonymous heap
        // rather than file-backed. That is the mechanism the MoE slab was built
        // on, isolated.
        //
        // SAFETY: `owned` outlives the bridge's use of it within this loop
        // iteration, and the registration is dropped with the bridge at the end
        // of the test.
        unsafe { bridge.register_mapping(&owned) };
        let mut res = Vec::new();
        let mut third = None;
        for _ in 0..REPS {
            let t = std::time::Instant::now();
            let got = bridge
                .matmul_plain(&owned, PlainWeight::Q6_K, *in_dim, *out_dim, &x)
                .expect("the resident matvec ran");
            res.push(t.elapsed().as_secs_f64() * 1e3);
            if third.is_none() {
                third = Some(got);
            }
        }

        let (a, b, c) = (median(win), median(cop), median(res));
        println!(
            "{:<30} {:>7.1} {:>9.2} {:>9.2} {:>10.2} {:>8.2}x",
            name.trim_start_matches("blk.0."),
            mb,
            a,
            b,
            c,
            a / c
        );
        let t3 = third.unwrap();
        // The only assertion: the two arms must compute the same thing, or the
        // timing comparison is between two different operations.
        let (p, q) = (first.unwrap(), second.unwrap());
        assert_eq!(p.len(), q.len());
        let worst = p
            .iter()
            .zip(&q)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(worst, 0.0, "{name}: the window and the copy disagree by {worst}");
        let worst3 = p.iter().zip(&t3).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
        assert_eq!(worst3, 0.0, "{name}: the mmap view and the heap view disagree by {worst3}");
    }
    println!(
        "\n`fresh ms` allocates and copies on every call, so it is the floor a naive copy would\n\
         hit, not a candidate. `heap ms` is the real comparison: a cached no-copy view over\n\
         ANONYMOUS pages against one over FILE-BACKED pages, same kernel, same bytes. The last\n\
         column is what moving these weights into resident buffers would buy -- above 1.0 it is\n\
         a lever, at or below 1.0 it is ruled out."
    );
}
