#!/bin/sh
# The KPI reader for the v41-cache contract: the coder round's PREFILL SECONDS
# at the campaign's own prompt (1019 tokens), the one number the cache budget
# moves.
#
# WHY THIS EXISTS. With the load gate fixed (lazy expert warm under
# DS4_SSD_STREAM, the missing f16 KV store shim compiled in), the coder round
# measured warm-up 528.26 s and run 1 667.5 s with prefill=566997.9 ms -- 567 s
# against the protocol's 150 s gate. The expert cache is 69 slots/layer x 43
# layers (39.7 GB), streamed from a 146 GiB export on an external volume; the
# prefill fills it with the prompt's working set, cold, at disk speed.
#
# HOW THE COUNT IS READ. It runs the coder round once (one warm-up discarded,
# one measured run, DS4_V41_WARM off -- the engine's lazy load is the warm now)
# and takes the `prefill=` field of the last `ds4-profile:` line, in seconds. A
# run whose profile prints no prefill raises rather than reading 0: zero
# findings is not a pass.
#
# OPENED is the denominator: 1019-token prefill under 150 s. The cache budget
# (DS4_SSD_CACHE_GB) is the campaign's lever; the reader reports the seconds it
# produces, and the round records the budget it ran under.

exec python3 - "$@" <<'PY'
import os, re, subprocess, sys, pathlib

DS4 = pathlib.Path("/Users/yijun/ds4-rs-metal")
GGUF = "/Volumes/T7 Shield/LLMs/DeepSeek-V4-Flash-MXFP4.gguf"
CAP = int(os.environ.get("V41_ROUND_CAP", "3000"))

env = {
    **os.environ,
    "DS4_GGUF": GGUF,
    "DS4_V41_MODEL": GGUF,
    "DS4_V41_BIN": str(DS4 / "target/release/ds4-server"),
    "DS4_SSD_STREAM": "1",
}
r = subprocess.run(
    ["timeout", str(CAP), "python3", "bench/v41_coder_round.py", "--runs", "1", "--dry-run"],
    capture_output=True, text=True, cwd=DS4, env=env,
)
out = r.stdout + r.stderr
if r.returncode == 124:
    print(f"v41-cache: the round timed out at {CAP} s; no prefill measured",
          file=sys.stderr)
    sys.exit(2)
ms = re.findall(r"prefill=([0-9.]+)ms", out)
if not ms:
    print("v41-cache: no ds4-profile prefill line in the round's output; "
          "the harness and the reader disagree", file=sys.stderr)
    sys.exit(2)
prefill_s = float(ms[-1]) / 1000.0
verbose = "-v" in sys.argv[1:]
if verbose:
    budget = env.get("DS4_SSD_CACHE_GB", "(default)")
    print(f"prefill {prefill_s:.1f} s at 1019 tokens; cache budget {budget} GB",
          file=sys.stderr)
# POLARITY. A shorter prefill is better and crsi's KPIs are maximised, so the
# reading is SECONDS SAVED off the 567 s baseline the load campaign measured at
# the default 39.7 GB budget. Target 417 = the 150 s gate.
BASELINE = 567.0
print(f"{BASELINE - prefill_s:.1f}")
PY
