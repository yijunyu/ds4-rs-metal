#!/usr/bin/env python3
"""One FlashRSI round for the V4.1 served-decode KPI.

Runs the committed served harness, reads the engine's own `step(engine)=Nms`
from the `ds4-profile:` lines, and reports the median decode rate. It refuses
to call a regression progress and writes the measurement back to
`benchmarks/v41/state.json` so the next round compares against a stored
measurement, not a remembered one.

  python3 bench/v41_round.py                 # measure, compare, store
  python3 bench/v41_round.py --dry-run       # measure, do not write state
  V41_NEXT="expert cache" python3 bench/v41_round.py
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
STATE = ROOT / "benchmarks/v41/state.json"
BENCH = ROOT / "bench/v41_served_bench.py"
BIN = ROOT / "target/release/ds4-server"
MODEL = Path(
    os.environ.get(
        "DS4_V41_MODEL",
        "/Volumes/Data/models-archive/DeepSeek-V4.1-Flash-1017-UD-IQ1_S",
    )
)
GOAL = (
    "Raise the served warm decode rate of DeepSeek-V4.1-Flash on UD-IQ1_S "
    "from the measured baseline to the campaign target, with the same 5-token "
    "prompt, 16 generated tokens and greedy output."
)


def read_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, json.JSONDecodeError):
        return {
            "schema": 1,
            "kpi": {"name": "v4.1-served-decode", "baseline": 0.0, "target": 6.0, "unit": "tok/s"},
            "rows": [],
        }


def measure() -> tuple[float, list[float], str]:
    env = dict(
        os.environ,
        DS4_V41_BIN=str(BIN),
        DS4_V41_PORT=os.environ.get("DS4_V41_PORT", "8805"),
        DS4_V41_MAX_TOKENS="16",
        DS4_V41_WARMUP_TOKENS="16",
        DS4_V41_RUNS=os.environ.get("DS4_V41_RUNS", "8"),
        DS4_V41_WARMUP_PASSES=os.environ.get("DS4_V41_WARMUP_PASSES", "3"),
        DS4_V41_LOG=os.environ.get("DS4_V41_LOG", "/tmp/ds4-v41-round.log"),
    )
    proc = subprocess.run(
        [sys.executable, str(BENCH)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    out = proc.stdout + proc.stderr
    print(out, end="" if out.endswith("\n") else "\n")
    if proc.returncode != 0:
        raise SystemExit(f"benchmark failed (exit {proc.returncode})")
    steps = [float(x) for x in re.findall(r"step\(engine\)=([0-9.]+)ms", out)]
    if not steps:
        raise SystemExit("no ds4-profile step(engine) line in the benchmark output")
    median_ms = statistics.median(steps)
    return median_ms, steps, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set-baseline", action="store_true",
                    help="store the measured value as the baseline (first round)")
    ap.add_argument("--accept", action="store_true",
                    help="write a measurement below previous after a protocol change")
    args = ap.parse_args()
    if not BIN.exists():
        raise SystemExit(f"missing release binary: {BIN} (cargo build --release -p ds4_server --features metal)")
    if not MODEL.exists():
        print(f"SKIP: model not present at {MODEL}")
        return 0

    state = read_state()
    baseline = float(state.get("kpi", {}).get("baseline") or 0.0)
    previous = float(state.get("kpi", {}).get("current") or baseline or 0.0)
    target = float(state.get("kpi", {}).get("target") or 5.5)
    median_ms, steps, _ = measure()
    current = 1000.0 / median_ms
    first_round = args.set_baseline or not state.get("rows")
    if first_round:
        baseline = current
        previous = current
    delta = current - baseline if baseline else 0.0
    progress = current / target if target else 0.0
    # A lever that is slower than the best stored measurement is rejected and
    # must not overwrite it: the baseline is the campaign start, but `current`
    # is the best measured configuration so far.
    regressed = (not first_round) and (not args.accept) and previous > 0 and current < previous - 0.02

    print()
    print(f"goal      {GOAL}")
    print(f"KPI       v4.1-served-decode  {current:.3f}/{target:.3f} tok/s")
    print(f"progress  {progress:.3f}  [{'%+.3f' % delta} vs baseline {baseline:.3f}]")
    print(f"open      1 mechanism, next: {os.environ.get('V41_NEXT', 'expert cache')}")
    print(f"runs      steps_ms={['%.1f' % s for s in steps]} median={median_ms:.1f}ms")

    if not args.dry_run and not regressed:
        rev = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip()
        state = {
            "schema": 1,
            "campaign": "v41-served-decode",
            "kpi": {
                "name": "v4.1-served-decode",
                "baseline": round(baseline, 3),
                "current": round(current, 3),
                "target": target,
                "unit": "tok/s",
            },
            "revision": rev,
            "rows": [
                {"key": "warm-16-after-16", "step_ms": round(s, 2), "tok_s": round(1000.0 / s, 3)}
                for s in steps
            ],
            "note": (
                "Warm served decode on UD-IQ1_S: 16 generated tokens after three 16-token "
                "warm-ups, 5-token prompt, greedy."
            ),
        }
        STATE.write_text(json.dumps(state, indent=2) + "\n")

    if regressed:
        print("REJECT: decode regressed below the stored baseline", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
