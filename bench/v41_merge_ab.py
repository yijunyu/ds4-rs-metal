#!/usr/bin/env python3
"""Order-balanced A/B for DS4_V41_MERGE.

Round 41 rejected the command-buffer merge at 182.16 (on) vs 138.45 (off) --
but `--ab` runs BASE FIRST, so the merge-on arm is always the earlier arm. The
machine's phase swings 10-25% on the minute scale (and the round-40 log shows a
single round swinging 213/207/134), so an arm that is systematically earlier is
confounded with the wall clock.

This driver runs the arms INTERLEAVED (on, off, off, on) with one run each, so a
monotonic drift cancels in the two pairings rather than loading onto one arm:

    pair A = on[0] vs off[0]     (drift opposes the merge)
    pair B = off[1] vs on[1]     (drift favours the merge)

Report both pairs. A merge effect must show the SAME SIGN in both; if the pairs
disagree, the phase moved more than the effect and nothing is concluded.

  python3 bench/v41_merge_ab.py [--runs 1]
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v41_coder_round as R  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--order", default="on,off,off,on",
                    help="comma-separated arm order; default cancels monotonic drift")
    args = ap.parse_args()

    ns = argparse.Namespace(runs=args.runs, dry_run=True, accept=False)
    got: dict[str, list[float]] = {"on": [], "off": []}
    for arm in args.order.split(","):
        arm = arm.strip()
        extra = {"DS4_V41_MERGE": "1" if arm == "on" else "0"}
        median, steps, _tok, _pre = R.measure(ns, extra)
        got[arm].append(median)
        print(f"  -> {arm:3s}: {median:.2f} ms  {[round(s, 2) for s in steps]}", flush=True)

    on, off = got["on"], got["off"]
    if len(on) == 2 and len(off) == 2:
        pa = on[0] - off[0]
        pb = off[1] - on[1]
        print()
        print(f"pair A (on[0]-off[0]): {on[0]:.2f} - {off[0]:.2f} = {pa:+.2f} ms")
        print(f"pair B (off[1]-on[1]): {off[1]:.2f} - {on[1]:.2f} = {pb:+.2f} ms")
        same = (pa > 0) == (pb > 0)
        print(f"agreement: {'YES -- same sign in both pairs' if same else 'NO -- the phase moved more than the effect'}")
    mon = statistics.median(on)
    moff = statistics.median(off)
    print(f"median on {mon:.2f} ms ({1000/mon:.3f} tok/s) | off {moff:.2f} ms ({1000/moff:.3f} tok/s) "
          f"| delta {mon - moff:+.2f} ms ({(mon/moff - 1) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
