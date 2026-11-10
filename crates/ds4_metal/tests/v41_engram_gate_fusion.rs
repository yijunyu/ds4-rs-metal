//! Unsloth's `engram_gate` is our `engram_q_norm * engram_k_norm`, bit-exactly.
//!
//! WHY THIS MATTERS. UD-IQ1_S is the only V4.1-1017 export whose backbone fits
//! this machine's RAM (114.0 GiB of 128), so it is the one that makes a decode
//! KPI a statement about the engine rather than about a disk. But its tensor set
//! does not match the reference's: where `ds4.c` reads `blk.N.engram_q_norm` and
//! `blk.N.engram_k_norm`, both `[5120, 4]` F32, Unsloth ships a single
//! `blk.N.engram_gate` of the same shape. The first reading of that was "a
//! required tensor is missing, and which parameterization is right is a question
//! for upstream".
//!
//! It is not missing. It is pre-multiplied, and that is exactly enough, because
//! `kernel_dsv41_engram_add` accumulates
//!
//!     dot += h * (q_weight[wi] * k_weight[wi]) * k
//!
//! so the two scales enter ONLY as their elementwise product and never apart —
//! a property `v41_engram.rs` already pins by asserting that swapping them is a
//! no-op. A per-channel product is all the kernel can distinguish, so folding
//! them in the converter loses nothing.
//!
//! This gate checks the arithmetic claim on the real files, and checks the three
//! neighbouring fusions too. "Our hypothesis matched" is worth little on its
//! own; "our hypothesis matched 40,960 of 40,960 and the three nearest
//! alternatives matched 0" is worth something.
//!
//! CONSEQUENCE for the loader: bind `engram_gate` as one scale and a vector of
//! 1.0 as the other. `gate * 1.0 == gate` in f32 for every finite value, so the
//! kernel then computes precisely what it would have from the unfused pair.
use ds4_engine::gguf::{GgmlType, GgufFile};
use std::path::PathBuf;

const N: usize = 5120 * 4;

fn local_export() -> PathBuf {
    std::env::var("DS4_V41_LOCAL_GGUF").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(
            "/Volumes/Data/deepseek-v41-1017-experiment/\
             DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf",
        )
    })
}

/// Shard 2 holds layers 0..17, so both engram layers' small tensors are in it.
fn unsloth_shard2() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_SHARD2").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!(
            "{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S/\
             DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00002-of-00005.gguf"
        ))
    })
}

/// Read one F32 tensor by SEEKING to it.
///
/// The first version of this called `std::fs::read(path)`. On the local export
/// that is a 365.7 GB allocation on a 128 GiB machine: it had to be killed
/// before it drove the box into swap, which on this hardware has previously cost
/// minutes of unresponsiveness. These tensors are 80 KB each inside files of
/// hundreds of gigabytes, so the only correct access is a seek.
///
/// Refuses a non-F32 type rather than reinterpreting bytes, and refuses a
/// surprising element count, since both are cheaper to check than to debug.
fn read_f32(path: &PathBuf, name: &str) -> Vec<f32> {
    use std::io::{Read, Seek, SeekFrom};
    let g = GgufFile::open(path).unwrap_or_else(|e| panic!("open {}: {e:#}", path.display()));
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("{} has no {name}", path.display()));
    assert_eq!(t.ttype, GgmlType::F32, "{name} is {:?}, expected F32", t.ttype);
    let n: usize = t.dims.iter().product::<u64>() as usize;
    assert_eq!(n, N, "{name} has {n} elements, expected {N}");
    let mut f = std::fs::File::open(path).expect("open for reading");
    f.seek(SeekFrom::Start(g.tensor_data_offset + t.offset))
        .expect("seek to the tensor");
    let mut buf = vec![0u8; n * 4];
    f.read_exact(&mut buf).expect("read the tensor");
    buf.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn unsloth_engram_gate_is_the_product_of_the_reference_pair() {
    let (local, unsloth) = (local_export(), unsloth_shard2());
    for p in [&local, &unsloth] {
        if !p.exists() {
            eprintln!("SKIPPED, not on this host: {}", p.display());
            return;
        }
    }
    let mut layers_checked = 0;
    for blk in [1u32, 14u32] {
        let q = read_f32(&local, &format!("blk.{blk}.engram_q_norm.weight"));
        let k = read_f32(&local, &format!("blk.{blk}.engram_k_norm.weight"));
        let gate = read_f32(&unsloth, &format!("blk.{blk}.engram_gate.weight"));

        let product_exact = (0..N).filter(|&i| q[i] * k[i] == gate[i]).count();
        // The controls. Without them "the product matched" is one guess that fit.
        let q_only = (0..N).filter(|&i| q[i] == gate[i]).count();
        let k_only = (0..N).filter(|&i| k[i] == gate[i]).count();
        let sum = (0..N).filter(|&i| q[i] + k[i] == gate[i]).count();

        println!(
            "blk.{blk}: q*k {product_exact}/{N}  q {q_only}  k {k_only}  q+k {sum}"
        );
        assert_eq!(
            product_exact, N,
            "blk.{blk}: engram_gate is not the elementwise product of the reference pair"
        );
        for (what, c) in [("q alone", q_only), ("k alone", k_only), ("q+k", sum)] {
            assert_eq!(
                c, 0,
                "blk.{blk}: {what} also matches {c} of {N} elements, so this test is not \
                 discriminating between fusions"
            );
        }

        // The binding the loader will use: gate as one scale, ones as the other.
        let ones = vec![1.0f32; N];
        assert!(
            (0..N).all(|i| gate[i] * ones[i] == q[i] * k[i]),
            "blk.{blk}: feeding gate against a vector of ones does not reproduce q*k"
        );
        layers_checked += 1;
    }
    assert_eq!(layers_checked, 2, "both engram layers must be checked");
}

/// The fusion is only sound because the kernel cannot tell the scales apart.
///
/// `v41_engram.rs` asserts that on the device, by swapping the two and
/// requiring the output hash to be unchanged. This states the dependency in the
/// place someone would look when changing the loader: if that swap test ever
/// starts failing, the kernel has stopped using the scales only as a product and
/// a pre-fused `engram_gate` is no longer enough.
#[test]
fn the_fusion_depends_on_the_kernels_swap_symmetry() {
    let src = include_str!("v41_engram.rs");
    assert!(
        src.contains("swapping the q and k norms changed the result"),
        "v41_engram.rs no longer asserts that the gate scales commute; the pre-fused \
         engram_gate in UD-IQ1_S is only valid while it does"
    );
}
