#!/usr/bin/env python3
"""The Coder like-for-like round: 1019-token prompt, 128 generated, x3.

Starts the server through `v41_served_bench.py`, one warm-up discarded, then
three measured 128-token runs, and stores the median `step(engine)` in
`benchmarks/v41/state.json` under `coder_kpi`. The prompt is the checked-in
prose fixture doubled to the largest length that still fits the engine's
1024-token prefill block (1019 tokens in practice).

Usage:
  python3 bench/v41_coder_round.py --dry-run
  python3 bench/v41_coder_round.py
  python3 bench/v41_coder_round.py --runs 1 --dry-run   # smoke the harness
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/ds4_metal/tests/v41_ref/real_prose_400.txt"
STATE = ROOT / "benchmarks/v41/state.json"
LOG = Path("/tmp/ds4-coder-round.log")
MODEL = Path(os.environ.get("DS4_V41_MODEL", "/Volumes/Data/coder/IQ2_XXS"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--accept", action="store_true",
                    help="write a slower measurement after a protocol change")
    args = ap.parse_args()
    text = FIXTURE.read_text()
    prompt = text + text[:2000]  # 1019 tokens, just under the 1024 prefill block
    env = dict(os.environ)
    env.update(
        {
            "DS4_V41_MODEL": str(MODEL),
            "DS4_V41_PROMPT": prompt,
            "DS4_V41_MAX_TOKENS": "128",
            "DS4_V41_WARMUP_TOKENS": "1",
            "DS4_V41_WARMUP_PASSES": "1",
            "DS4_V41_RUNS": str(args.runs),
            "DS4_V41_SLAB_PREAD": "0",
            # Protocol amendment 2026-11-12 (owner-approved): 96 slots, measured
            # 151.70 ms against 163.78 for 72 in a same-session A/B. Override
            # with DS4_V41_EXPERT_CACHE if the machine is memory-tight.
            "DS4_V41_EXPERT_CACHE": os.environ.get("DS4_V41_EXPERT_CACHE", "96"),
            "DS4_V41_CTX": "262144",
            "DS4_V41_LOG": str(LOG),
        }
    )
    subprocess.run(
        [sys.executable, str(ROOT / "bench/v41_served_bench.py")],
        cwd=ROOT,
        env=env,
        check=True,
    )
    log = LOG.read_text(errors="replace")
    steps = [float(x) for x in re.findall(r"step\(engine\)=([0-9.]+)ms", log)]
    if len(steps) < args.runs:
        print(f"expected {args.runs} profiles, found {len(steps)}", file=sys.stderr)
        return 1
    steps = steps[-args.runs :]
    median = statistics.median(steps)
    tok = 1000.0 / median
    prompts = [int(x) for x in re.findall(r"prompt=(\d+)tok", log)]
    # The ledger's prefill figure must follow the same protocol as the step: the
    # last `runs` prefill times, not whatever an older harness left behind.
    prefills = [float(x) for x in re.findall(r"prefill=([0-9.]+)ms", log)][-args.runs :]
    prompt_tokens = prompts[-1] if prompts else 0
    print(
        f"coder round: {len(steps)} x 128 tokens, prompt {prompt_tokens}, "
        f"steps {[round(s, 2) for s in steps]}, median {median:.2f} ms = {tok:.3f} tok/s"
    )
    if not args.dry_run:
        state = json.loads(STATE.read_text())
        # The campaign README promises this and the reader did not enforce it:
        # a slower round must not overwrite the best stored measurement. The
        # comparison is on the stored median, with a 2% band so ordinary noise
        # is not a regression.
        stored = float(state.get("coder_kpi", {}).get("step_ms_median") or 0.0)
        if stored > 0 and median > stored * 1.02 and not args.accept:
            print(
                f"REJECT: {median:.2f} ms is slower than the stored {stored:.2f} ms; "
                "ledger not overwritten (pass --accept after a protocol change)",
                file=sys.stderr,
            )
            return 1
        state["coder_kpi"].update(
            {
                "current": round(tok, 3),
                "step_ms_median": round(median, 2),
                "step_ms": [round(s, 2) for s in steps],
                "prompt_tokens": prompt_tokens,
                "generated": 128,
                "runs": len(steps),
                "prefill_ms_median": round(statistics.median(prefills), 1) if prefills else None,
                "note": "Committed v41_coder_round.py: one warm-up, 128-token runs, warm memcpy slab.",
            }
        )
        STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"wrote {STATE.relative_to(ROOT)} coder_kpi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
