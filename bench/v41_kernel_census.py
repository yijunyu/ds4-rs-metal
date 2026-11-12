#!/usr/bin/env python3
"""Kernel-granular structural gate for the V4.1 step.

The site census says WHERE time goes; this one says which KERNELS the token is
made of, and it is the check a fusion must move. It runs the decode-step harness
with DS4_V41_CB_CENSUS=1 and compares the per-kernel dispatch counts against a
committed baseline, so a fused pass has to record its delta instead of quietly
changing the population.

  python3 bench/v41_kernel_census.py
  python3 bench/v41_kernel_census.py --update
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "benchmarks/v41/kernel_baseline.json"
MODEL = os.environ.get("DS4_V41_IQ1S_DIR", "/Volumes/Data/coder/IQ2_XXS")


def measure() -> dict:
    env = dict(os.environ, DS4_V41_CB_CENSUS="1", DS4_V41_IQ1S_DIR=MODEL)
    p = subprocess.run(
        ["cargo", "test", "-p", "ds4_metal", "--release", "--test",
         "v41_decode_step_runs", "the_chained_stage_boundaries_do_not_change_the_logits",
         "--", "--nocapture"],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    # That test's parity assertion FAILS on this export (feedback F4), but the
    # census is printed before it; the exit status is not the gate here.
    text = p.stdout + p.stderr
    lines = text.splitlines()
    anchor = max((i for i, l in enumerate(lines) if "DISPATCHES " in l and " attributed" in l), default=None)
    if anchor is None:
        raise SystemExit("no census DISPATCHES line; did the harness run?")
    kernels = {}
    for l in lines[anchor + 1:]:
        if "KERNELS " in l:
            break
        m = re.search(r"(\S+)\s+(\d+) disp \(\s*[\d.]+%\)", l)
        if m:
            kernels[m.group(1)] = int(m.group(2))
    total = None
    m = re.search(r"DISPATCHES (\d+) of", lines[anchor])
    if m:
        total = int(m.group(1))
    if not kernels or total is None:
        raise SystemExit("parsed no kernels from the census block")
    return {"dispatches": total, "kernels": kernels}


def main() -> int:
    now = measure()
    if "--update" in sys.argv:
        BASELINE.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
        print(f"wrote {BASELINE.relative_to(ROOT)} ({len(now['kernels'])} kernels, {now['dispatches']} dispatches)")
        return 0
    base = json.loads(BASELINE.read_text())
    bad = []
    if now["dispatches"] != base["dispatches"]:
        bad.append(f"dispatches: {base['dispatches']} -> {now['dispatches']}")
    for name in sorted(set(base["kernels"]) | set(now["kernels"])):
        a, b = base["kernels"].get(name, 0), now["kernels"].get(name, 0)
        if a != b:
            bad.append(f"{name}: {a} -> {b}")
    if bad:
        print("KERNEL POPULATION CHANGED without a recorded update:", file=sys.stderr)
        for b in bad:
            print(f"  {b}", file=sys.stderr)
        print("  if intended, re-run with --update and say why in the commit", file=sys.stderr)
        return 1
    print(f"kernel census matches: {now['dispatches']} dispatches over {len(now['kernels'])} kernels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
