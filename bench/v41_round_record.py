#!/usr/bin/env python3
"""Append one round to flashrsi/history.jsonl, computing `progress` from the ledger.

WHY THIS SCRIPT EXISTS
----------------------
`flashrsi spec` requires that progress be INSTRUMENTED, not narrated.  This
campaign's history.jsonl was hand-written: 115 entries, and from round 63.6
onward the `progress` field holds prose titles instead of a number.  The
consequence was concrete and cost a reader real time -- bench/v41_block.py
could not compute a delta, so it kept printing "[+0.010 vs previous iteration]"
from the 63.4 -> 63.5 pair, fourteen rounds stale, with nothing on the line
saying where the number came from.

`progress` is therefore DERIVED here, never passed in: it is the ledger's
covered/achievable ratio, the same quantity `tilecov round` prints.  A round
cannot claim progress the ledger does not show.

Two block-tolerated properties are preserved deliberately:
  * `progress` may be prose in OLD entries -- the block skips non-numeric values
    and flags staleness, so this writer is free to be the only numeric producer
    from here on;
  * `title` is a full sentence, because the block prints it.

Usage:
    python3 bench/v41_round_record.py \
        --title "..." --finding "..." --finding "..." \
        --next "..."
    python3 bench/v41_round_record.py --show      # print the last entry
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "flashrsi/history.jsonl"
LEDGER = ROOT / "benchmarks/v41/ledger.json"


def ledger_progress() -> float:
    """The ratio, from the ledger -- not from the caller, not from memory."""
    if not LEDGER.exists():
        sys.exit(f"no ledger at {LEDGER}; run bench/v41_spec_ledger.py first")
    led = json.loads(LEDGER.read_text())
    kpi = led.get("kpi") or {}
    cov, ach = kpi.get("covered"), kpi.get("achievable")
    if not isinstance(cov, int) or not isinstance(ach, int) or ach <= 0:
        sys.exit(f"ledger kpi is not usable: covered={cov!r} achievable={ach!r}")
    return cov / ach


def last_iteration() -> float | None:
    if not HISTORY.exists():
        return None
    last = None
    for line in HISTORY.read_text().splitlines():
        if not line.strip():
            continue
        try:
            it = json.loads(line).get("iteration")
        except json.JSONDecodeError:
            continue
        if isinstance(it, (int, float)):
            last = float(it)
        elif isinstance(it, str):
            try:
                last = float(it)
            except ValueError:
                pass
    return last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=False)
    ap.add_argument("--finding", action="append", default=[])
    ap.add_argument("--next", dest="next_action", default="")
    ap.add_argument("--type", default="measurement")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if args.show:
        if not HISTORY.exists():
            sys.exit("no history yet")
        print(json.dumps(json.loads(HISTORY.read_text().splitlines()[-1]), indent=2))
        return 0

    if not args.title:
        sys.exit("--title is required (it is what the block prints)")

    prev = last_iteration()
    if prev is None:
        sys.exit("history has no numeric iteration to continue from")
    # Rounds advance by tenths within a minor number: 66.3 -> 66.4.
    nxt = round(prev + 0.1, 1)

    prog = ledger_progress()
    # The baseline this round was measured against.  The ratio is only comparable
    # to another round on the SAME baseline: round 66.1 rebaselined the campaign
    # (7.331 tok/s withdrawn as not reproducible, 5.228 in its place), which
    # moved the ratio 0.34 -> 0.2108 with no progress lost.  Without this field a
    # reader sees a 38% regression that never happened.
    led = json.loads(LEDGER.read_text())
    kpi_block = led.get("kpi") or {}
    # A STABLE KEY, not a description.  An earlier version wrote prose here
    # ("24.8 tok/s @ current 5.228-tok/s baseline") and it changed wording between
    # rounds while naming the same baseline, so the comparison in the block saw
    # two different strings and withheld a delta that was perfectly valid.  The
    # key is the denominator plus the revision the measurement tree was at.
    entry = {
        "iteration": f"{nxt:.1f}",
        "baseline": f"{kpi_block.get('achievable')}@{led.get('revision')}",
        "ts": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "type": args.type,
        "title": args.title,
        "progress": prog,          # derived, never narrated
        "findings": args.finding,
        "next_action": args.next_action,
        "kpi": {"C": f"{prog:.4f} covered/achievable ratio (ledger)"},
    }

    with HISTORY.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")

    print(f"appended round {entry['iteration']} at {entry['ts']}")
    print(f"progress {prog:.4f}  (from {LEDGER.relative_to(ROOT)})")
    if args.next_action:
        print(f"next     {args.next_action[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
