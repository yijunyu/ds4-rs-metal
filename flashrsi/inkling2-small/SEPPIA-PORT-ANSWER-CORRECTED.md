# Can seppia's CUDA kernels be migrated to tile-rs and run on the Metal hosts?

Operator question, 2026-12-08. **This document corrects an earlier answer of mine that
was wrong in its load-bearing sentence**, and it was the operator's refusal to accept it
("don't give up that quick: can't you implement matvec with the tile-rs codegen with an
existing metal implementation of matvec as a target?") that reopened it.

## What I said, and why it was wrong

I reported that the port was closed on evidence, because `tile --list-ops` scores msl
`matvec` as `-`, and the skill's own probe script returned

    REFUSED  msl / __tile_matvec_f32 -- mlir_to_msl has no arm for `__tile_matvec_f32`.

Both measurements were real and neither supports the conclusion I drew. `--list-ops`
says so in its own footer, which I read past:

> The denominator is this probe's 32 ops, NOT the whole intrinsic surface, which is much
> larger. ... single-backend kernel families (the DS4 `_scalar` group and friends) are
> deliberately outside it, not overlooked.

The dash is about the **portable, tile-level** `__tile_matvec_f32`. The msl matvec
capability lives entirely in a single-backend kernel family that the probe excludes by
design. I read a coverage score over a 32-op probe as a coverage score over a backend.

## What is actually there: 38 arms

Censused 2026-12-08 against the installed binary (`~/.cargo/bin/tile`, 11 Nov 12:41,
built from `~/tile-rs/crates/tile_cli`, features `[]` -- note this is NOT the artifact the
tile-rs skill's provenance block names). All 48 `__tile_matvec*` / `__tile_mul_mv*`
intrinsics tile_std declares, each given a minimal kernel, emitted at **-O0** (see the
defect section: -O2 is not safe to census at), both calling conventions tried:

| verdict | count |
|---|---|
| real arm, compiles under `xcrun metal -std=metal3.0` | **36** |
| real arm, emits Metal that does NOT compile | 2 |
| honest REFUSED, no arm | 7 |
| **silent COPY** -- compiles, runs, computes something else | 3 |
| total | 48 |

Thirteen of the 38 are **gather-indexed expert matvecs** -- `__tile_mul_mv_id_*` for
iq2_xxs, q2_K, q4_K, q6_K_down, q8_0 and mxfp4 -- and four of those fuse the pair plus
SwiGLU (`__tile_mul_mv_id_q4_K_pair_swiglu_f32`,
`__tile_mul_mv_id_iq2_xxs_pair_swiglu_f32`, `__tile_mul_mv_id_mxfp4_pair_swiglu_f32`).

That is seppia's decode shape exactly. The census of seppia's own decode kernels found
they take `(const uint8_t* w, const void* ws, const float* wfactor, const int32_t* idx,
const float* wts)` -- a gather-indexed, block-quantised expert matvec with per-block
scales. `__tile_mul_mv_id_iq2_xxs_f32` emits 11,569 bytes of Metal that reads the expert
index out of `ids`, stages the iq2_xxs grid and sign tables into threadgroup memory,
dequantises per block, keeps four row accumulators and reduces with `simd_sum`.

## The operator's premise was already satisfied

The question was whether the arm could be implemented against an existing Metal matvec as
the target. It was, and the target was **this repository's own kernel**. The emitter says
so in the code it generates:

    // iq2_xxs lookup tables (verbatim from antirez ds4 moe.metal:8-88).

So there is nothing to implement for the decode path. What blocks a seppia port is not the
Metal side.

## What does block it, stated precisely

1. **No CUDA ingress.** The `gpu` form is `read: no`; the only lift that exists is AscendC
   `.cce`. seppia's 351 `__global__` kernels cannot be read in. This is unchanged and it
   is the real wall.
2. **The speedup does not survive the trip.** seppia's 97 inline-PTX sites use
   `mma.sync`, `ldmatrix`, `cp.async`, `ld.global.nc.L1::no_allocate`, `griddepcontrol`
   and thread-block clusters; 861 fp8/bf16 sites across 44 files. Metal has no equivalent
   for fp8 (e4m3/e5m2), `ldmatrix`, `cp.async`, cache-policy loads, `griddepcontrol` or
   clusters. Ten files use fp8 AND (asm or cluster).
3. So the honest framing is not "port seppia". The destination kernels already exist and
   were written from this repo's Metal. Porting would mean **re-deriving by hand, 351
   times, kernels whose Metal equivalents are already here** -- and the question worth
   asking instead is whether any of the 38 arms beats what llama.cpp already runs, which
   is a measurement, not a port.

## Not proven, and it matters

* **Numerical correctness of all 38 is unverified**, and `tile -r` refuses to be the
  judge, honestly: "no operation this harness has a reference for. It knows matmul,
  softmax, ..., matvec, rms_norm and absmax. Running it would produce numbers with
  nothing to compare them against, which is worse than not running it." It has a generic
  `matvec` reference and none for the indexed block-quantised family. 36 arms compile
  under Apple's own compiler; that is a syntax judgement, not a numerical one.
* **Nothing here was timed.** No claim is made that any arm is fast, or wired into
  anything that runs.

## Three defects found on the way, filed as backlog #044

See `~/tile-rs/docs/cli/backlog/044-*.md`. In brief, the #005 guarantee that no emitter
can silently emit a wrong kernel is **off by default** in the shipping binary:

* `-O1`/`-O2` dead-op-elimination deletes the call to an armless intrinsic before the
  guard scans for it. **-O2 is the default**, so the honest exit-3 refusal only happens
  if you ask for -O0.
* `reject_unknown_intrinsics` is a 359-entry prefix list, and one entry is the 10-character
  `"__tile_mul"`, which admits the whole `mul_mv` family. Three armless `mul_mv_id_*`
  names emit a silent COPY at every -O level -- writing `p1`, an INPUT, and never touching
  the real destination.
* Two arms emit Metal that cannot compile, because the signature machinery and the arm
  body disagree about which buffer is the destination. Same defect as #023, whose
  workaround is that `emulate_msl.rs` SKIPS matvec -- so nothing in the suite compiles them.

The root cause is a line problem, not a code problem: #005 closed with a deliberately
STRUCTURAL guard, `reject_unhandled_compute`, chosen over "a second list of handled names,
which would drift out of step with `classify_body` the first time anyone added an
intrinsic." `git log -S` shows that function has **never existed in `~/tile-rs`**. It
lives only in `~/tile-cli-wt` on branch `tile-cli`, which is not the line the installed
binary is built from. What ships is the list; it drifted exactly as predicted; and #005
reads as closed.

## The method note worth keeping

Every wrong step in my first answer came from reading a tool's summary as the answer to my
question rather than as the answer to the tool's question. The dash answered a 32-op
probe. The exit code answered "did the pipeline run". `EMIT` answered "did bytes get
written". In this census the three disagreed with the emitted text 14 times out of 48, and
the emitted text was right every time. The control that settles it is independent and
cheap: `xcrun metal -c`, a judge the tool does not own.

---

## Addendum: the timed comparison, run on the quiet box (2026-12-08)

The operator asked for it, so the question "is the transcription faithful and does it cost
the same" now has an answer rather than an argument. Harness:
`crates/ds4_metal/examples/matvec_id_iq2xxs_tile_vs_llamacpp.rs`; raw output in
`benchmarks/matvec-id-iq2xxs/2026-12-08-m1ultra.txt`.

**The oracle is llama.cpp's own kernel**, compiled from
`~/llama-inkling-wt/ggml/src/ggml-metal/kernels/mul_mv.metal` with `xcrun metal` and
loaded by host name `kernel_mul_mv_id_iq2_xxs_f32`, specialized with the same five
function constants the ggml host sets for the `_id` path (`FC_MUL_MV + 0,2,3,4,5`:
nsg=2, ne12=1, r2=1, r3=1, split=false). Not a CPU reference and not a transcription: the
question is equivalence to the kernel it was copied from, so that kernel is the judge.

`ne00` is kept at or above 1024 deliberately. llama.cpp switches to
`N_R0_IQ2_XXS_SPLIT = 8` when `ne00/32 < 32` and 32 divides it evenly
(`ggml-metal-device.cpp:1433-1437`), and the emitted arm has no split path -- the probe
specimen I first used, `ne00 = 256`, lands squarely in it, so a comparison there would
have been two different kernels with the difference reported as a result. The harness
asserts against it.

### Equivalence: bit-identical at three shapes

| ne00 | ne01 | experts used / total | weights per dispatch | max abs diff | control |
|---|---|---|---|---|---|
| 2048 | 2048 | 8 / 16 | 8.25 MB | **0.0** | 1 of 16384 outputs moved |
| 4096 | 5632 | 8 / 32 | 45.38 MB | **0.0** | 1 of 45056 outputs moved |
| 1024 | 1408 | 4 / 64 | 1.42 MB | **0.0** | 1 of 5632 outputs moved |

Not "agrees within tolerance" -- **bit-identical**, every element, all three shapes.

The control column is the part that makes the first column mean anything, and it earned
its place by failing first. The flip was initially placed in expert 0, and at 32 and 64
experts expert 0 is usually unrouted, so the oracle's output did not move and the run
printed **"INVALID: the comparison is insensitive to the weights"** for two of the three
shapes -- while still printing BIT-IDENTICAL above it. Reading `ids[0]` and flipping
inside the expert the dispatch actually routes to fixed it. A comparison that cannot fail
has not passed, and this one said so about itself.

### Speed: parity, and the first reading was worthless

| batch | shape 1 ratio | shape 2 ratio | shape 3 ratio |
|---|---|---|---|
| 1 | 1.029 | 1.065 | 0.953 |
| 8 | 0.998 | 1.222 | 0.981 |
| **64** | **1.002** | **1.015** | **0.984** |
| **256** | **1.006** | **1.025** | **0.978** |

`ratio = tile-rs / llama.cpp`, wall time per dispatch, min of five passes.

**batch=1 is not a kernel measurement.** 8.25 MB in 350 us is 24.7 GB/s on a part with
roughly thirty times that bandwidth: it measures `commit() + wait_until_completed()`, both
kernels pay it identically, and it drives any ratio toward 1.0 no matter what the kernels
do. That is the inverse of the trap in `ratio-must-be-re-run-at-a-second-setting` -- there
a ratio cancelled a load-dependent factor; here a constant factor swamped the difference.
Batching the dispatches into one command buffer moves the same shape from 24.7 GB/s to
206 GB/s, and only then is the kernel the thing being timed.

At the kernel-dominated settings the answer is **parity within +/-2.5%, with no consistent
winner**: tile-rs is 1.5-2.5% slower at the largest shape and 1.6-2.2% faster at the
smallest. The batch=8 column is the noisiest and shape 2's 1.222 there is an outlier that
did not survive at 64 or 256.

The GB/s figures are **effective, not DRAM**: the same few megabytes are re-read every
dispatch and live in cache. They are comparable between the two kernels, which is the
question, and are not a bandwidth result for a cold 190 GB model.

### What this settles

The emitted arm **is** llama.cpp's kernel: same numbers to the bit, same cost to within
noise. So there is no speed to be won by routing this kernel through tile-rs, and equally
no correctness risk in having done so. Combined with the rest of this document:

* the decode kernel is **not** where the campaign's 0.011-0.5 tok/s comes from -- at
  parity with llama.cpp, the kernel is doing what llama.cpp does, and the campaign's own
  finding is that the page-cache hit rate on a 190.6 GB model over a 128 GB box picks the
  end;
* so **no port of seppia can help**, and this is now measured rather than argued. The
  destination kernel already exists, already matches, and already costs the same.

### One behavioural difference, reported by reading and NOT by running

llama.cpp zero-fills the output row when `i02 == -1` (a token routed to no expert):

    if (i02 == -1) { ... dst_f32[i0] = 0.0f; ... return; }

The emitted arm has no such branch. It would index `src0s` at a negative expert and read
far out of bounds. **That was not executed**: an out-of-bounds Metal dispatch can wedge the
GPU until a reboot, which this box has already paid for once this campaign (a 250 s test
that became 1782 s at 4% utilisation). The harness documents the gap and declines to
demonstrate it.

---

## Addendum 2: I compared the wrong two things (2026-12-08)

The operator's correction: *"we are not converting llama.cpp, but seppia's kernels, so
matvec from seppia should be looked at instead of that of llama.cpp's."*

That is right, and it lands on the comparison above. What the timed run established is
that **tile-rs's arm equals the kernel llama.cpp already runs** -- a useful fact, and not
the question. The question is whether seppia's kernels can be expressed, and seppia's
matvec was never looked at. It is now.

### Provenance first, because mine was broken

The census quoted earlier in this document was taken, before a compaction, on a clone that
no longer exists: what survived in this session's scratchpad was eight files -- the README,
DESIGN.md, CMakeLists.txt and one 903-byte header -- fetched from the GitHub page, plus the
saved page itself. **There was no local source to re-verify any number against**, and
CMakeLists lists 35 `.cu` targets where the census claimed 73 files, which read like a
contradiction and briefly had me retracting the whole census.

Re-cloned `github.com/sfumato-ai/seppia` and re-measured with `find -print0 | xargs -0`
and three controls (a token certain to match, a token certain to be absent, and a large
baseline):

| | census before compaction | re-measured 2026-12-08 |
|---|---|---|
| `.cu` + `.cuh` files | 73 | **75** |
| lines in them | 51,242 | **51,382** |
| `__global__` | 351 | **352** |
| `__shfl` | 481 sites / 43 files | **481 / 43** |
| `asm volatile` | 97 / 19 | **97 / 19** |
| `__launch_bounds__` | 325 / 47 | **325 / 47** |
| cluster | 86 / 9 | **86 / 9** |

So the census was sound and my alarm was the error -- the numbers reproduce to within a
day's drift. The real defect was that **a census was quoted all day with no recorded
location for its denominator**, so it could not be checked without being redone. The
35-vs-75 gap is simply that CMakeLists names translation units, not every compiled header.

### seppia has no matvec. It has NVFP4 and MXFP8 expert projections.

`src/kernels/moe/` holds `up.cu`, `down.cu`, `up_120a.cu`, `down_120a.cu`, `exl3_moe.cu`,
`wgemm.cu`, `route.cu`, `cache.cu`. Nothing in the repository declares a kernel named
matvec, gemv or mul_mv. The MoE weight format is exactly two values
(`src/kernels/moe/wgemm.cu:23-24`):

    constexpr int k_fmt_nvfp4 = 0;
    constexpr int k_fmt_mxfp8 = 1;

and their layouts are stated in the same file (`wgemm.cu:449-450`):

| format | codes | block scale | extra |
|---|---|---|---|
| **NVFP4** | `k/2` bytes -- 4-bit E2M1 | `k/16` bytes -- **FP8 E4M3**, one per 16 weights | a global `factor` |
| **MXFP8** | `k` bytes -- **FP8 E4M3** | `k/32` bytes, one per 32 weights | -- |

Dequant runs through `make_nvfp4_lut`, `mxfp8_scale_bf16x2` and `mxfp8_pair_bf16x2`
(`moe_device.cuh:329-358`), i.e. packed bf16 pair arithmetic over native `__nv_fp8_e4m3`.

### So the overlap with tile-rs's 38 arms is empty

tile-rs's 13 gather-indexed arms are all **GGUF** formats: iq2_xxs, q2_K, q4_K, q6_K_down,
q8_0, mxfp4. Set against seppia's two:

* **MXFP8 against anything tile-rs has: nothing.** Metal has no fp8 type. tile-rs does
  carry E4M3FN support in the MSL emitter -- but it is a **software helper**
  (`emit_e4m3fn_helpers`, `dsv4_e4m3fn_dequant`, clamping to +/-448) and it exists for
  **KV-cache quantize/store only** (`Dsv4KvFp8Store`, `Dsv4Fp8KvQuantize`). There is no
  fp8 weight path, and only two fp8 intrinsics are declared in all of tile_std, both KV.
* **NVFP4 against tile-rs's mxfp4: the near miss, and it is still a miss.** Both are 4-bit
  E2M1 codes, which is why `mxfp4` looks like the answer. But MXFP4 is OCP MX -- an E8M0
  power-of-two scale per **32** weights -- while NVFP4 is NVIDIA's: an **E4M3** scale per
  **16**, plus a global factor. Different block size, different scale type, extra term. The
  nearest arm computes a different function.

And the decode path's CUDA features, whole repo, re-measured:

| feature | sites / files | Metal |
|---|---|---|
| `__shfl` | 481 / 43 | `simd_shuffle`, both 32 wide -- **portable** |
| `__launch_bounds__` | 325 / 47 | `[[max_total_threads_per_threadgroup]]` -- **portable** |
| `cp.async` | **274 / 24** | **none** -- write the staging by hand |
| `mma_m16n8k` | **123 / 23** | `simdgroup_matrix` is 8x8 and has no fp8 form -- **shape mismatch** |
| `asm volatile` | 97 / 19 | inline PTX -- **none** |
| cluster | 86 / 9 | **none** |
| `ldmatrix` | **79 / 14** | **none** |
| `L2::` cache policy | 23 / 6 | **none** |
| `__nv_fp8` | 9 / 4 | software emulation only |
| `griddepcontrol` | 6 / 3 | **none** |

### The verdict, now resting on seppia instead of on llama.cpp

The earlier conclusion survives, but its reason changes and gets sharper. It is not that
"tile-rs has no matvec arm" (false, 38 of them) and not that "the arms are at parity so
there is nothing to win" (true, but about llama.cpp). It is that **tile-rs's arms and
seppia's kernels do not meet**: every arm decodes a GGUF format, every seppia expert
weight is NVFP4 or MXFP8, and the one 4-bit arm that looks like a match is a different
4-bit format. Porting seppia's MoE decode means writing **new** msl arms for NVFP4 and
MXFP8 -- fp8 block scales on a GPU with no fp8 -- on top of the 274 `cp.async` and 123
`mma_m16n8k` sites that have no Metal expression at all.

What the llama.cpp comparison does contribute is the cost of the alternative: the GGUF
decode kernel on this backend already runs at llama.cpp's own speed, bit for bit. So the
Metal side is not where anything is being lost, and seppia's 718 tok/s is a claim about an
NVIDIA GPU with fp8 units, `cp.async` and `ldmatrix`, none of which this hardware has.
