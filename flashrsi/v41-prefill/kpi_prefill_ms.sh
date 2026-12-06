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
# MEASURED 2026-12-06: the flag-off (per-token) arm needs bind 360 s + expert
# seeding ~100 s + warm-up prefill 1556 s + measured prefill ~1560 s + 128 decode
# tokens at ~3.4 s = about 4010 s, so the old 3000 s cap could not fit that arm by
# construction. A longer cap can only let a reading EXIST; it cannot lower a
# prefill, so it cannot flatter a number.
CAP = int(os.environ.get("V41_ROUND_CAP", "4200"))
TOKENS = 1019
BASE_MS = 556.0
env = {
    **os.environ,
    "DS4_GGUF": GGUF,
    "DS4_V41_MODEL": GGUF,
    "DS4_V41_BIN": str(DS4 / "target/release/ds4-server"),
    "DS4_SSD_STREAM": "1",
    # TWO DIFFERENT EXPERT CACHES, and this reader forces the second one.
    # CORRECTED 2026-12-06: the header this replaced said the coder round "reads
    # the slot count, not a gigabyte budget ... and ignores DS4_SSD_CACHE_GB".
    # That is BACKWARDS for the path measured here, and the engine's log has been
    # contradicting it on every run.
    #   DS4_V41_EXPERT_CACHE (slots) -> v41_bridge.rs, the V4.1 RESIDENT expert
    #     pool, on the NON-streaming path. Passed below, and IGNORED here.
    #   DS4_SSD_CACHE_GB (GB, default 40.0) -> macos.rs, the SSD-STREAM expert
    #     cache, which is the one in play because DS4_SSD_STREAM=1 above.
    #     per_layer = (budget / per_expert) / n_moe_layers, clamped [8, 384].
    # At the 40 GB default this model gets 69 slots/layer of its 256 experts
    # (13.48 MB an expert x 69 x 43 layers = the 39.7 GB the engine prints),
    # while this reader used to annotate its own output "96 slots/layer".
    "DS4_V41_EXPERT_CACHE": os.environ.get("V41_EXPERT_CACHE", "96"),
    "DS4_SSD_CACHE_GB": os.environ.get("V41_SSD_CACHE_GB", "40"),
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
    # Annotate with the budget the MEASURED path reads, and with the slot count
    # the engine itself reported, scraped rather than assumed -- the previous
    # annotation named a knob this path ignores.
    # MEASURED 2026-12-06: scraping `out` found nothing, because the engine's
    # own lines go to the server log the driver points at (DS4_V41_LOG), not to
    # the driver's stdout/stderr. Round 20 therefore printed "no slots/layer
    # line" for a run whose log said 156. Read the log as well.
    srv = ""
    try:
        srv = pathlib.Path(
            os.environ.get("DS4_V41_LOG", "/tmp/ds4-coder-round.log")
        ).read_text(errors="replace")
    except OSError:
        pass
    slots = re.findall(r"SSD-stream expert cache (\d+) slots/layer", out + srv)
    seen = f"{slots[-1]} slots/layer reported by the engine" if slots else \
           "no slots/layer line in the engine log"
    print(f"prefill {per_tok:.1f} ms/token "
          f"(DS4_SSD_CACHE_GB={env['DS4_SSD_CACHE_GB']}, {seen})",
          file=sys.stderr)
print(f"{BASE_MS - per_tok:.1f}")
PY
