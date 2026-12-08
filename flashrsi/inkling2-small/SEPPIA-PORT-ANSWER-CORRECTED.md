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
