#!/bin/sh
# The KPI reader for v41-prefill: the coder round's PREFILL COST PER TOKEN, in
# milliseconds, at the campaign's own 1019-token prompt.
#
# WHY THIS EXISTS. The cache budget campaign measured its lever to a band --
# 4-12 GB saves 184-224 s off a 567 s prefill -- and stopped there: no budget
# reaches the 150 s gate, because the prefill's cost is (566997.9 ms / 1019) =
# 556 ms per token, the prompt's own arithmetic. This campaign moves that number.
#
# HOW THE COUNT IS READ. One coder round (one warm-up discarded, one measured
# run), the last `ds4-profile:` line's `prefill=NNNNms`, divided by the 1019
# tokens the round posts. A run with no profile line raises rather than reading
# 0: zero findings is not a pass. Polarity: crsi maximises, so the reading is
# MILLISECONDS SAVED per token off the 556 ms baseline (target: 556 - 150000/1019
# = 409 saved, i.e. the 150 s gate).
#
# DS4_KERNEL_PROFILE=1 (the campaign's diagnosis) makes the round print its
# per-stage table; the reader does not depend on it.

exec python3 - "$@" <<'PY'
import os, re, subprocess, sys, pathlib

DS4 = pathlib.Path("/Users/yijun/ds4-rs-metal")
GGUF = "/Volumes/T7 Shield/LLMs/DeepSeek-V4-Flash-MXFP4.gguf"
CAP = int(os.environ.get("V41_ROUND_CAP", "3000"))
TOKENS = 1019
BASE_MS = 556.0
env = {
    **os.environ,
    "DS4_GGUF": GGUF,
    "DS4_V41_MODEL": GGUF,
    "DS4_V41_BIN": str(DS4 / "target/release/ds4-server"),
    "DS4_SSD_STREAM": "1",
    # THE CODER ROUND READS THE SLOT COUNT, NOT A GIGABYTE BUDGET: it pins
    # DS4_V41_EXPERT_CACHE itself (default 96) and ignores DS4_SSD_CACHE_GB,
    # which is why every 'GB' point in the budget campaign measured the same 96
    # slots. The reader passes the slot count it is asked for, and says which.
    "DS4_V41_EXPERT_CACHE": os.environ.get("V41_EXPERT_CACHE", "96"),
}
r = subprocess.run(
    ["timeout", str(CAP), "python3", "bench/v41_coder_round.py", "--runs", "1", "--dry-run"],
    capture_output=True, text=True, cwd=DS4, env=env,
)
out = r.stdout + r.stderr
if r.returncode == 124:
    print(f"v41-prefill: the round timed out at {CAP} s; no prefill measured",
          file=sys.stderr)
    sys.exit(2)
ms = re.findall(r"prefill=([0-9.]+)ms", out)
if not ms:
    print("v41-prefill: no ds4-profile prefill line; the harness and the reader "
          "disagree", file=sys.stderr)
    sys.exit(2)
per_tok = float(ms[-1]) / TOKENS
verbose = "-v" in sys.argv[1:]
if verbose:
    print(f"prefill {per_tok:.1f} ms/token ({env['DS4_V41_EXPERT_CACHE']} slots/layer)",
          file=sys.stderr)
print(f"{BASE_MS - per_tok:.1f}")
PY
