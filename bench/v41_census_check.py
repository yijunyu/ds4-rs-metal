#!/usr/bin/env python3
"""Fail if the served step's STRUCTURE moved without a recorded change.

The census has driven every ranking decision in this campaign, so it needs a
regression gate of its own. Structural invariants only -- command buffers,
dispatch count, the top three sites by GPU -- because the times themselves swing
10-20% with the machine and are not a gate.

  python3 bench/v41_census_check.py            # compare against the stored baseline
  python3 bench/v41_census_check.py --update   # re-record after an intended change
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "benchmarks/v41/census_baseline.json"
LOG = Path("/tmp/ds4-census-check.log")


def measure() -> dict:
    env = dict(
        os.environ,
        DS4_V41_CB_CENSUS="1",
        DS4_V41_MODEL=os.environ.get("DS4_V41_MODEL", "/Volumes/Data/coder/IQ2_XXS"),
        DS4_V41_MAX_TOKENS="16",
        DS4_V41_WARMUP_TOKENS="1",
        DS4_V41_RUNS="1",
        DS4_V41_CTX="262144",
        DS4_V41_EXPERT_CACHE=os.environ.get("DS4_V41_EXPERT_CACHE", "96"),
        DS4_V41_LOG=str(LOG),
    )
    p = subprocess.run(
        [sys.executable, str(ROOT / "bench/v41_served_bench.py")],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise SystemExit(f"served bench failed: {p.stderr[-400:]}")
    text = LOG.read_text(errors="replace")
    all_lines = text.splitlines()
    idx = max((i for i, l in enumerate(all_lines) if l.startswith("ds4-census ")), default=None)
    if idx is None:
        raise SystemExit("no ds4-census line; is DS4_V41_CB_CENSUS plumbed?")
    # The last token is the steady state; the first is cold. Its site rows are
    # the lines that follow it, not lines that carry the census prefix.
    head = all_lines[idx]
    m = re.search(r"(\d+) cbs \+ (\d+) host charges, (\d+) dispatches", head)
    if not m:
        raise SystemExit(f"unparsed census line: {head!r}")
    sites = []
    for l in all_lines[idx + 1 : idx + 8]:
        s = re.match(r"\s+(\w+)\s+([\d.]+) ms GPU\s+([\d.]+) ms wall\s+(\d+) disp", l)
        if s:
            sites.append({"name": s.group(1), "gpu_ms": float(s.group(2)),
                          "wall_ms": float(s.group(3)), "dispatches": int(s.group(4))})
    return {
        "command_buffers": int(m.group(1)),
        "host_charges": int(m.group(2)),
        "dispatches": int(m.group(3)),
        "top_sites": [s["name"] for s in sites[:3]],
        "sites": sites,
        "line": head,
    }


def main() -> int:
    now = measure()
    if "--update" in sys.argv:
        BASELINE.write_text(json.dumps(now, indent=2) + "\n")
        print(f"wrote {BASELINE.relative_to(ROOT)}")
        return 0
    base = json.loads(BASELINE.read_text())
    bad = []
    for key in ("command_buffers", "host_charges", "dispatches"):
        if now[key] != base[key]:
            bad.append(f"{key}: {base[key]} -> {now[key]}")
    if set(now["top_sites"]) != set(base["top_sites"]):
        bad.append(f"top sites: {base['top_sites']} -> {now['top_sites']}")
    print(now["line"])
    if bad:
        print("CENSUS CHANGED without a recorded update:", file=sys.stderr)
        for b in bad:
            print(f"  {b}", file=sys.stderr)
        print("  if intended, re-run with --update and say why in the commit", file=sys.stderr)
        return 1
    print(f"census matches baseline: {base['command_buffers']} cbs, {base['dispatches']} dispatches, "
          f"top {base['top_sites']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
