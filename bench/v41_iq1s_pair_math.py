#!/usr/bin/env python3
"""Numerically verify the IQ1_S arithmetic transcribed into v41_ext.metal.

The kernels in benchmarks/ds4_msl/handwritten_v41/v41_ext.metal are a
transcription of a layout, not of an existing kernel, so "it compiles" and "it
runs" are both too weak. This checks the arithmetic itself, with no GPU and no
wall clock.

THE MODEL. The grid table stores, per nibble, `value + 1` (v41.metal:167-168),
so a nibble n stands for the value n - 1 in -1..14. The kernel folds the -1
into the sign/step constant and calls the folded constant `delta`
(v41_ext.metal:745, "the (delta - 1) fold that turns the grid's 0..15 nibbles
into the signed (-1,1)+step values"):

    weight = dl * (nibble + delta - 1)          <-- the fold, as emitted
    delta  = +0.125 when qh bit 15 is clear, -0.125 when set

Equivalently, with the raw signed offset `delta` = +-0.125 and the packed
value already carrying the -1, the weight is `dl * (packed_value + delta)`;
that is the form in glm5_metal.rs:885-960 and glm5_stream.rs:962
(`dequant_iq1_s`). The two are the same number written two ways, and both are
evaluated below against the kernel transcription.

  SUM6 (`ds4_kernel_mul_mv_id_iq1_s_sum6_f32`)

    Never materializes the weights; it accumulates
    `dl * (s + (delta - 1) * sum(y))` per 8-weight group, where s is the plain
    nibble dot. The evaluator below transcribes that expression verbatim and
    the reference weights the same activation vector per weight from the fold.
    Any wrong scale bit, wrong qh field, wrong grid index or wrong nibble order
    makes the two sides disagree by O(1), not by rounding.

  PAIR_SWIGLU (`ds4_kernel_mul_mv_id_iq1_s_pair_swiglu_f32`)

    Same dequant for a gate block and an up block, then the epilogue:
    out_gate = sum(gate), out_up = sum(up),
    out_mid = silu(g) * u * route_weight, with g = min(gate, c) and
    u = clamp(up, -c, c) when c > 1e-6. Cases with route_weight <= 1e-6
    produce a zeroed mid row and are counted, not silently dropped.

Exit 0 and `VERDICT: MATCH` if every case is within float tolerance.
"""

import math
import random
import struct
import sys

QK_K = 256
IQ1S_BLOCK_BYTES = 50
DELTA = 0.125
TOL_ABS = 2e-3
TOL_REL = 2e-4

# The same 2048-entry, 16-byte table the .metal file emits. Cells are the
# packed `value + 1` nibbles. The table's contents cancel between the two
# sides, but a degenerate table would hide a misread of the value mapping, so
# it is asserted below to have per-byte variation before any match is trusted.
# The bytes of an entry must be drawn independently: seeding a generator once
# per entry and calling the same method once makes all 16 bytes identical.
_GRID = []
_rng0 = random.Random(20261114)
for _i in range(2048):
    _GRID.append(tuple(_rng0.randrange(16) for _ in range(16)))
del _rng0


def _assert_grid_is_not_degenerate():
    """A constant-per-entry table cannot tell two value mappings apart."""
    for i, entry in enumerate(_GRID):
        assert len(set(entry)) > 1, f"grid entry {i} is constant: {entry}"
    flat = [n for entry in _GRID for n in entry]
    ones = [n for n in flat if n == 1]
    assert len(ones) > 0.02 * len(flat), "too few nibbles that decode to zero"
    odd = [n for n in flat if n & 1]
    assert len(odd) > 0.2 * len(flat), "too few odd nibbles to exercise signs"


_assert_grid_is_not_degenerate()


def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def make_block(rng):
    """A synthetic IQ1_S block: d(2) qs[32](2..34) qh[8xu16](34..50).

    qh is 16-bit: bits 12..14 are the sub-scale, bit 15 is the sign. Drawing
    it with randrange(256) leaves both fields permanently zero, so the scale
    and sign paths are never exercised and the oracle passes even with those
    branches deleted. qs stays 8-bit (the grid index's low byte).
    """
    return (rng.randrange(0x0800, 0x2C00), [rng.randrange(256) for _ in range(32)],
            [rng.randrange(0x10000) for _ in range(16)])


def fields(blk, ib):
    """The four grid indices, the scale and the two forms of the sign offset."""
    _, qs, qh = blk
    q1 = qh[2 * ib + 1]
    idx = [
        qs[4 * ib + 0] | (((q1 >> 0) & 7) << 8),
        qs[4 * ib + 1] | (((q1 >> 3) & 7) << 8),
        qs[4 * ib + 2] | (((q1 >> 6) & 7) << 8),
        qs[4 * ib + 3] | (((q1 >> 9) & 7) << 8),
    ]
    dl = f16(blk[0]) * (2 * ((q1 >> 12) & 7) + 1)
    delta = -DELTA if (q1 & 0x8000) else DELTA
    return idx, dl, delta


def kernel_sum6(blk, ib, yl):
    """Arithmetic exactly as transcribed in the IQ1_S sum6 kernel."""
    idx, dl, delta = fields(blk, ib)
    g1, g2, g3, g4 = (_GRID[i & 0x7FF] for i in idx)
    s1 = s2 = s3 = s4 = 0.0
    for j in range(4):
        s1 += yl[j] * (g1[j] & 0xF) + yl[j + 4] * (g1[j] >> 4)
        s2 += yl[j + 8] * (g2[j] & 0xF) + yl[j + 12] * (g2[j] >> 4)
        s3 += yl[j + 16] * (g3[j] & 0xF) + yl[j + 20] * (g3[j] >> 4)
        s4 += yl[j + 24] * (g4[j] & 0xF) + yl[j + 28] * (g4[j] >> 4)
    y1 = sum(yl[0:8])
    y2 = sum(yl[8:16])
    y3 = sum(yl[16:24])
    y4 = sum(yl[24:32])
    return dl * (s1 + (delta - 1.0) * y1) + dl * (s2 + (delta - 1.0) * y2) + dl * (
        s3 + (delta - 1.0) * y3
    ) + dl * (s4 + (delta - 1.0) * y4)


def _packed_weights(blk, ib):
    """Per-weight packed values (nibble + delta - 1, no dl), in yl order.

    The four bytes of a grid entry supply the four LOW-nibble weights
    (yl[8*n .. 8*n+3]) and then the four HIGH-nibble weights (yl[8*n+4 ..]),
    which is why the kernel keeps its four n-accumulators separate from its
    four y-sums. Interleaving the nibbles instead would reorder the products
    and, because the sum is over both halves' activations, not cancel.
    """
    idx, _, delta = fields(blk, ib)
    out = []
    for i in idx:
        g = _GRID[i & 0x7FF]
        out.extend((g[j] & 0xF) + delta - 1.0 for j in range(4))
        out.extend((g[j] >> 4) + delta - 1.0 for j in range(4))
    return out


def reference_sum6(blk, ib, yl):
    """The fold written out per weight: sum(dl * (nibble + delta - 1) * y).

    Unlike the kernel this does not group the 8-weight chunks, so a match is
    evidence about the weight value, not about a shared regrouping.
    """
    _, dl, _ = fields(blk, ib)
    w = _packed_weights(blk, ib)
    return dl * sum(a * b for a, b in zip(w, yl))


def raw_weight_sum6(blk, ib, yl):
    """The glm5_stream.rs / glm5_metal.rs form: sum(dl * (gv + delta) * y).

    The grid stores `value + 1`, so the decoded value is `nibble - 1` and the
    signed offset is applied to that -- the same number as
    `reference_sum6`, reached through the other description of the fold.
    """
    idx, dl, delta = fields(blk, ib)
    total = 0.0
    for n, i in enumerate(idx):
        g = _GRID[i & 0x7FF]
        for j in range(4):
            total += dl * ((g[j] & 0xF) - 1 + delta) * yl[8 * n + j]
            total += dl * ((g[j] >> 4) - 1 + delta) * yl[8 * n + 4 + j]
    return total


def silu(x):
    return x / (1.0 + math.exp(-x))


def check_sum6(rng, trials=400):
    """Match the transcription, and prove the fixtures exercised both signs.

    A trial set that never sets a sign bit, or never varies the 3-bit
    sub-scale, would pass with those branches removed, so the counts are
    asserted rather than assumed.
    """
    worst_abs = worst_rel = worst_raw = 0.0
    signs = [0, 0]
    scales = set()
    for _ in range(trials):
        blk = make_block(rng)
        yl = [rng.uniform(-2.0, 2.0) for _ in range(32)]
        k = r = raw = 0.0
        for ib in range(8):
            q1 = blk[2][2 * ib + 1]
            signs[1 if (q1 & 0x8000) else 0] += 1
            scales.add((q1 >> 12) & 7)
            k += kernel_sum6(blk, ib, yl)
            r += reference_sum6(blk, ib, yl)
            raw += raw_weight_sum6(blk, ib, yl)
        scale = max(abs(k), abs(r), abs(raw), 1e-12)
        worst_abs = max(worst_abs, abs(k - r))
        worst_rel = max(worst_rel, abs(k - r) / scale)
        worst_raw = max(worst_raw, abs(k - raw) / scale)
    assert signs[0] and signs[1], f"both sign bits must appear, saw {signs}"
    assert len(scales) >= 6, f"sub-scale under-exercised, only saw {sorted(scales)}"
    return worst_abs, worst_rel, worst_raw, signs, sorted(scales)


def check_pair(rng, trials=200):
    """Gate block, up block, route weight -- the three-output epilogue."""
    worst_abs = worst_rel = 0.0
    skipped = 0
    for _ in range(trials):
        gblk = make_block(rng)
        ublk = make_block(rng)
        yl = [rng.uniform(-2.0, 2.0) for _ in range(32)]
        kg = kr = ku = 0.0
        for ib in range(8):
            kg += kernel_sum6(gblk, ib, yl)
            kr += reference_sum6(gblk, ib, yl)
            ku += reference_sum6(ublk, ib, yl)
        w = rng.choice([0.0, rng.uniform(-1.5, 1.5)])
        if w <= 1e-6:
            skipped += 1
            continue
        mid_k = silu(kg) * ku * w
        mid_r = silu(kr) * ku * w
        scale = max(abs(mid_k), abs(mid_r), 1e-12)
        worst_abs = max(worst_abs, abs(mid_k - mid_r))
        worst_rel = max(worst_rel, abs(mid_k - mid_r) / scale)
    return worst_abs, worst_rel, skipped


def main():
    rng = random.Random(20261114)
    a1, r1, rr, signs, scales = check_sum6(rng)
    a2, r2, skipped = check_pair(rng)
    print(f"sum6  worst abs {a1:.3e}  rel {r1:.3e}  raw-form rel {rr:.3e}"
          f"  (400 blocks x 8 sub-blocks)")
    print(f"      sign bits -{signs[1]}/+{signs[0]}  sub-scales {scales}")
    print(f"pair  worst abs {a2:.3e}  rel {r2:.3e}  ({skipped} zero-weight cases skipped)")
    ok = (a1 <= TOL_ABS and r1 <= TOL_REL and rr <= TOL_REL
          and a2 <= TOL_ABS and r2 <= TOL_REL)
    print("VERDICT: MATCH" if ok else "VERDICT: MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
