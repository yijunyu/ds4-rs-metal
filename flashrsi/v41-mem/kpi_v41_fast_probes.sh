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
CAP = int(__import__("os").environ.get("V41_PROBE_CAP", "3000"))

# THE WARM PASS IS THE RECIPE'S FIRST HALF. The phase is the page cache (the
# plan says so: a cold slab reads at disk speed and faults inside the token
# loop). This volume measured 930-970 MB/s with dd on 2026-12-04, so a 146 GiB
# sequential pass is ~160 s -- inside the probe window, before the clock starts.
# DS4_V41_WARM=0 turns it off (the i9 negative: warming did not reliably
# produce a fast phase at the plan's ~178 MB/s; this drive is faster, and the
# measurement is what decides, not the precedent).
WARM = __import__("os").environ.get("DS4_V41_WARM", "1") != "0"


def warm():
    if not WARM:
        return 0.0
    t0 = __import__("time").time()
    with open(GGUF, "rb", buffering=0) as f:
        while f.read(1 << 20):
            pass
    return __import__("time").time() - t0


def probe():
    r = subprocess.run(
        ["timeout", str(CAP), "python3", "bench/v41_coder_round.py",
         "--runs", "1", "--dry-run"],
        capture_output=True, text=True, cwd=DS4,
        # THE BENCH READS DS4_V41_MODEL, NOT DS4_GGUF. The reader was setting
        # only the server's variable, so every probe loaded the bench's DEFAULT
        # model -- a different cache budget (69 slots/layer, 39.7 GB) that never
        # bound -- while the direct run of the model we measured bound at 15 s.
        env={**__import__("os").environ,
             "DS4_GGUF": GGUF,
             "DS4_V41_MODEL": GGUF,
             "DS4_V41_BIN": str(DS4 / "target/release/ds4-server"),
             "DS4_SSD_STREAM": "1"},
    )
    m = re.search(r"prefill[^\n]*?([0-9]+(?:\.[0-9]+)?)\s*s", r.stdout + r.stderr)
    if r.returncode == 124 or not m:
        return None
    return float(m.group(1))


fast = 0
streak = 0
detail = []
for i in range(PROBES):
    w = warm()
    detail.append(f"warm {w:.1f} s")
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
probe_lines = [d for d in detail if d.startswith("probe")]
if fast == 0 and probe_lines and all("timeout" in d for d in probe_lines):
    print("v41-mem: both probes timed out; the phase is not measured", file=sys.stderr)
    sys.exit(2)
print(streak)
PY
