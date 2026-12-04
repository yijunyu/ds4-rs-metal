#!/bin/sh
# The KPI reader for the v41-mem contract: consecutive probes UNDER 150 s, the
# fast-phase gate the v41 protocol names before it will take a C.
#
# WHY THIS EXISTS. v41-flash-decode measured C NONE twice -- 6000 s across two
# probes, empty logs, still in warm-up, with and without a leased slot. The
# phase is the export read: 182.7 GB on /Volumes/T7 Shield with
# DS4_V41_SLAB_PREAD=0, a slab miss faulting from disk inside the token loop,
# swap climbing 1195 -> 1572 MB in one probe. The mechanism is the page cache,
# and the fix is not the kernel and not windowing: docs/DS4_FULL_RESIDENCY_PLAN.md
# names GPU-residency -- one resident command buffer per token carrying the
# compressor flash + comp rows, with per-tensor <=4 GB no-copy views and a
# residency set -- and records that step 2 is EXHAUSTED for @3000 in the v41
# context.
#
# HOW THE COUNT IS READ. It runs the probe twice, each under a 3000 s cap, in
# /Users/yijun/ds4-rs-metal, and counts a probe as fast only when it prints its
# prefill seconds and those are under 150. A probe that times out or prints
# nothing is not fast: zero findings is not a pass, and the reader exits 2 when
# the run itself is broken rather than reading 0 as a measurement.
#
# OPENED is the denominator: two consecutive fast probes, the protocol's gate.
# A target move needs a reason (a recipe that makes the phase unmeasurable, or
# a bar the protocol itself changes), not a round.

exec python3 - "$@" <<'PY'
import subprocess, re, sys, pathlib

DS4 = pathlib.Path("/Users/yijun/ds4-rs-metal")
GGUF = "/Volumes/T7 Shield/LLMs/DeepSeek-V4-Flash-MXFP4.gguf"
PROBES = 2
CAP = 3000


def probe():
    r = subprocess.run(
        ["timeout", str(CAP), "python3", "bench/v41_coder_round.py",
         "--runs", "1", "--dry-run"],
        capture_output=True, text=True, cwd=DS4,
        env={**__import__("os").environ, "DS4_GGUF": GGUF},
    )
    m = re.search(r"prefill[^\n]*?([0-9]+(?:\.[0-9]+)?)\s*s", r.stdout + r.stderr)
    if r.returncode == 124 or not m:
        return None
    return float(m.group(1))


fast = 0
streak = 0
detail = []
for i in range(PROBES):
    s = probe()
    if s is None:
        detail.append(f"probe {i + 1}: timeout/no line")
        streak = 0
        continue
    detail.append(f"probe {i + 1}: prefill {s:.1f} s")
    if s < 150.0:
        fast += 1
        streak += 1
    else:
        streak = 0

verbose = "-v" in sys.argv[1:]
if verbose:
    print(f"fast probes {fast} of {PROBES}; longest streak {streak}",
          file=sys.stderr)
    for d in detail:
        print(f"    {d}", file=sys.stderr)
if fast == 0 and all("timeout" in d for d in detail):
    print("v41-mem: both probes timed out; the phase is not measured", file=sys.stderr)
    sys.exit(2)
print(streak)
PY
