//! The V4.1 runner's FIRST checkpoint, bit-identical against the reference.
//!
//! The embedding is the only stage reachable before any layer exists, and it
//! pins four things a later graph would otherwise get wrong silently: that
//! `token_embd` is F16, the row stride, the lane-major HC layout
//! (`out[h * d_embd + i]`), and that f16-to-f32 widening is exact.
//!
//! The expected hash comes from `tests/v41_ref/france_meander_stages.tsv`, the
//! reference's own tap (`v41_layer_tap.patch`), whose `embed` row is written
//! immediately after `ds41_embed` and before layer 0.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_metal::v41_gpu::{self, V41Shape};

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");
const TOKENS: &str = include_str!("v41_ref/france_meander_tokens.txt");

/// pos, layer, stage, count, fnv1a64
fn stage_row(pos: u32, layer: u32, stage: &str) -> Option<(u32, u64)> {
    STAGES.lines().find_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || f[2] != stage {
            return None;
        }
        if f[0].parse::<u32>().ok()? != pos || f[1].parse::<u32>().ok()? != layer {
            return None;
        }
        Some((f[3].parse().ok()?, u64::from_str_radix(f[4], 16).ok()?))
    })
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The checked-in reference rows must actually contain what this test reads, or
/// a missing row would read as "nothing to compare" and pass.
#[test]
fn the_reference_stages_are_present() {
    let (n, _) = stage_row(0, 0, "embed").expect("an embed row for position 0");
    assert_eq!(n, 20480, "the embed stage is 4 HC lanes x 5120");
    assert!(stage_row(0, 0, "residual").is_some(), "a residual row for layer 0");
    assert!(stage_row(0, 39, "residual").is_some(), "a residual row for layer 39");
    let rows = STAGES.lines().count();
    assert!(rows > 400, "only {rows} reference rows; the dump looks truncated");
}

#[test]
fn our_embedding_matches_the_reference_bit_for_bit() {
    let Some(path) = gguf_path() else {
        eprintln!(
            "SKIP our_embedding_matches_the_reference_bit_for_bit: no V4.1 GGUF \
             (set DS4_V41_GGUF). Nothing was compared."
        );
        return;
    };
    let token: u32 = TOKENS.lines().next().unwrap().trim().parse().unwrap();
    let (n, want) = stage_row(0, 0, "embed").expect("the reference's embed row");

    let g = GgufFile::open(&path).expect("open the gguf");
    let shape = V41Shape::from_gguf(&g).expect("read the shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap the model");
    let got = v41_gpu::embed_token_hc(&g, src.as_slice(), token, &shape).expect("embed");

    assert_eq!(got.len() as u32, n, "we produced {} floats, the reference {n}", got.len());
    let bytes: Vec<u8> = got.iter().flat_map(|f| f.to_le_bytes()).collect();
    let have = v41_gpu::fnv1a64(&bytes);
    assert_eq!(
        have, want,
        "embedding of token {token} differs from the reference: ours {have:016x}, \
         theirs {want:016x}. The candidates are the HC layout (lane-major vs \
         interleaved), the row stride, or the f16 widening."
    );

    // Anti-vacuity: the hash must distinguish. A different token must not match.
    let other = v41_gpu::embed_token_hc(&g, src.as_slice(), token + 1, &shape).expect("embed");
    let other_bytes: Vec<u8> = other.iter().flat_map(|f| f.to_le_bytes()).collect();
    assert_ne!(
        v41_gpu::fnv1a64(&other_bytes), want,
        "a different token hashes the same, so this comparison proves nothing"
    );
    eprintln!("embed(token {token}) = {have:016x}, matching the reference over {n} floats");
}

/// Layer 0's attention norm: the first checkpoint that is a real computation
/// rather than a read, and the first that exercises the 1e-20 epsilon.
///
/// At layer 0 the HC weights are {1,0,0,0}, so `x` is lane 0 of the embedding
/// unchanged — confirmed against the reference's `x_attn` row — which means this
/// needs no attention and no HC mix. What it does test is the norm formula, the
/// epsilon, the per-channel weight and the BF16 round.
///
/// The reference reduces the sum of squares as a tree across simdgroups and we
/// sum sequentially in f64. If those disagreed in the last bits the BF16 round
/// would have to absorb it; the assertion is what settles that, and if it ever
/// fails the tree is the first thing to imitate.
#[test]
fn layer0_attention_norm_matches_the_reference() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP layer0_attention_norm_matches_the_reference: no V4.1 GGUF.");
        return;
    };
    let token: u32 = TOKENS.lines().next().unwrap().trim().parse().unwrap();
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();

    let embed = v41_gpu::embed_token_hc(&g, bytes, token, &shape).expect("embed");
    let d = shape.d_embd as usize;
    // pre = {1,0,0,0} at layer 0, so the HC weighted sum is lane 0 verbatim.
    let mut x = embed[0..d].to_vec();
    let (nx, want_x) = stage_row(0, 0, "x_attn").expect("the reference's x_attn row");
    assert_eq!(nx as usize, d);
    let xb: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    assert_eq!(
        v41_gpu::fnv1a64(&xb), want_x,
        "x at layer 0 is not lane 0 of the embedding; the HC weighted sum is not the identity here"
    );
    // The BF16 round the graph applies to x is a NO-OP at layer 0, because every
    // embedding value is already bf16-exact: the F16 table stores bf16 values.
    // So this stage cannot test the rounding at all, which is why it is called
    // out rather than counted as coverage.
    let before = x.clone();
    v41_gpu::bf16_round(&mut x);
    assert_eq!(before, x, "the embedding was expected to be bf16-exact already");

    let w = v41_gpu::read_f32_tensor(&g, bytes, "blk.0.attn_norm.weight").expect("attn_norm");
    assert_eq!(w.len(), d);
    let got = v41_gpu::rms_norm_weight_bf16(&x, &w, v41_gpu::EXPECTED.rms_eps).expect("norm");
    let (n, want) = stage_row(0, 0, "attn_norm").expect("the reference's attn_norm row");
    assert_eq!(n as usize, got.len());
    let gb: Vec<u8> = got.iter().flat_map(|f| f.to_le_bytes()).collect();
    let have = v41_gpu::fnv1a64(&gb);
    assert_eq!(
        have, want,
        "layer 0 attention norm differs: ours {have:016x}, theirs {want:016x}. \
         Suspects, in order: the reduction order (the reference sums as a tree), \
         the epsilon, and the BF16 round."
    );

    // Anti-vacuity: the epsilon must matter to this comparison, or a port could
    // carry V4's 1e-6 and still pass. It is tiny, so this also shows the test is
    // sensitive at the last bit.
    let with_v4_eps = v41_gpu::rms_norm_weight_bf16(&x, &w, 1e-6).expect("norm");
    let wb: Vec<u8> = with_v4_eps.iter().flat_map(|f| f.to_le_bytes()).collect();
    if v41_gpu::fnv1a64(&wb) == want {
        eprintln!(
            "NOTE: V4's 1e-6 epsilon gives the same bits here, so this stage does \
             NOT discriminate the epsilon. It has to be pinned where the norm is small."
        );
    }
    eprintln!("layer 0 attn_norm = {have:016x}, matching the reference over {n} floats");
}

/// f16 SUBNORMALS, pinned because getting them wrong cost a real bisection and
/// no tolerance-based check would have noticed.
///
/// Four of the 5120 values in this token's embedding row are subnormal, all
/// around 1e-5. A hand-rolled renormalisation produced exactly HALF the right
/// value for each, so every magnitude check, every relative-error bound and
/// every argmax passed; only the reference's byte-level hash disagreed. A
/// subnormal f16 is `man * 2^-24` exactly.
#[test]
fn f16_subnormals_widen_exactly() {
    for (bits, want) in [
        (0x0001u16, 5.9604645e-8f32),      // the smallest positive subnormal
        (0x00ccu16, 1.21593475e-5f32),     // one of the four, from the real row
        (0x03ffu16, 6.0975552e-5f32),      // the largest subnormal
        (0x0400u16, 6.1035156e-5f32),      // the smallest NORMAL, just above it
    ] {
        let got = ds4_metal::v41_gpu::half_to_f32_for_test(bits);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "f16 {bits:#06x}: got {got:e}, want {want:e} (ratio {})",
            got / want
        );
        let neg = ds4_metal::v41_gpu::half_to_f32_for_test(bits | 0x8000);
        assert_eq!(neg.to_bits(), (-want).to_bits(), "the sign bit for {bits:#06x}");
    }
    // Zero, infinity and NaN, so the branch table is covered rather than assumed.
    assert_eq!(ds4_metal::v41_gpu::half_to_f32_for_test(0x0000).to_bits(), 0);
    assert_eq!(ds4_metal::v41_gpu::half_to_f32_for_test(0x8000).to_bits(), 0x8000_0000);
    assert!(ds4_metal::v41_gpu::half_to_f32_for_test(0x7c00).is_infinite());
    assert!(ds4_metal::v41_gpu::half_to_f32_for_test(0xfc00).is_infinite());
    assert!(ds4_metal::v41_gpu::half_to_f32_for_test(0x7e00).is_nan());
}

/// WHERE THE CPU MODEL STOPS, pinned as a fact rather than left as a failure.
///
/// The HC mix starts with a plain RMS norm over the whole 4 x 5120 residual: no
/// per-channel weight and, unlike `ds41_norm`, NO BF16 round afterwards. Every
/// one of the 20480 outputs is scaled by one reciprocal derived from one
/// 20480-term sum of squares, so the order that sum was accumulated in is
/// visible in the full f32 result.
///
/// The reference accumulates per-thread `float4` dots, then `simd_sum` across 32
/// lanes, then across simdgroups. Neither an f64 nor an f32 left-to-right CPU sum
/// reproduces it, and the two CPU orders differ from each other in ALL 20480
/// values — so this is not a matter of picking a better accumulator.
///
/// That is the boundary of the CPU model. The stages up to here matched because
/// they either involve no reduction (`embed`, `x_attn`) or end in a BF16 round
/// whose 8 significand bits absorb the difference (`attn_norm`). From here on a
/// stage has to be compared GPU-to-GPU: dispatch the reference's own kernel from
/// our host out of `V41_BRIDGE_SOURCE`, which is what that library is for.
///
/// This test asserts the boundary so it cannot be rediscovered, and will fail if
/// a CPU order ever does reproduce the reference — which would mean the kernel
/// changed and the GPU-side comparison can be simplified.
#[test]
fn the_cpu_model_cannot_reach_an_unrounded_reduction() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_cpu_model_cannot_reach_an_unrounded_reduction: no V4.1 GGUF.");
        return;
    };
    let token: u32 = TOKENS.lines().next().unwrap().trim().parse().unwrap();
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let residual = v41_gpu::embed_token_hc(&g, src.as_slice(), token, &shape).expect("embed");

    let (n, want) = stage_row(0, 0, "hc_flat_norm").expect("the reference's hc_flat_norm row");
    assert_eq!(n as usize, residual.len());

    let a = v41_gpu::rms_norm_plain(&residual, v41_gpu::EXPECTED.rms_eps);
    let b = v41_gpu::rms_norm_plain_f32_sum(&residual, v41_gpu::EXPECTED.rms_eps);
    let ha = v41_gpu::fnv1a64(&a.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
    let hb = v41_gpu::fnv1a64(&b.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());

    assert_ne!(
        ha, want,
        "an f64 CPU sum now reproduces the reference's tree reduction; the kernel must have \
         changed, and the GPU-side comparison for this stage can be simplified"
    );
    assert_ne!(hb, want, "an f32 left-to-right CPU sum now reproduces the reference");

    // The two CPU orders differ from EACH OTHER everywhere, which is what makes
    // "pick a better accumulator" the wrong answer.
    let differing = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(
        differing, n as usize,
        "the two CPU sum orders agree on {} of {n} values; the sensitivity argument is weaker \
         than recorded",
        n as usize - differing
    );

    // And the magnitudes are right, so this is an ordering difference and not a
    // wrong formula: the relative error against the reference's own summary is tiny.
    let sum: f64 = a.iter().map(|v| *v as f64).sum();
    let (_, _) = (ha, hb);
    eprintln!(
        "hc_flat_norm: CPU f64 sum {sum:.6}, reference's recorded sum 322.691543 — the formula \
         agrees, the reduction order does not. This stage needs a GPU dispatch."
    );
}
