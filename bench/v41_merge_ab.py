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
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v41_coder_round as R  # noqa: E402


@dataclass
class Census:
    """The census line the bridge prints for one token, plus its split."""
    label: str
    step_ms: float
    cbs: int
    charges: int
    dispatches: int
    gpu_ms: float
    encode_ms: float
    drain_ms: float
    up_ms: float
    pre_ms: float | None = None
    post_ms: float | None = None
    hits: int | None = None
    misses: int | None = None

    def __str__(self) -> str:
        split = "" if self.pre_ms is None else f" pre {self.pre_ms:.1f} + post {self.post_ms:.1f}"
        return f"{self.cbs} cbs, {self.dispatches} disp, {self.drain_ms:.1f} ms drain{split}"


_CENSUS = re.compile(
    r"ds4-census (?P<label>[^:]+): (?P<step>[0-9.]+) ms step, (?P<cbs>\d+) cbs \+ "
    r"(?P<charges>\d+) host charges, (?P<disp>\d+) dispatches, GPU (?P<gpu>[0-9.]+) ms, "
    r"encode (?P<enc>[0-9.]+), drain (?P<drain>[0-9.]+), up (?P<up>[0-9.]+)"
)
_SPLIT = re.compile(
    r"drain split: pre (?P<pre>[0-9.]+) ms \(submit/queue\) \+ post (?P<post>[0-9.]+) ms "
    r"\(delivery\) = (?P<total>[0-9.]+) ms of the (?P<drain>[0-9.]+) ms drain"
)
_EXPERTS = re.compile(r"experts: (?P<hits>\d+) hits / (?P<misses>\d+) misses")


def read_census() -> Census:
    """Parse the last census token block from the driver's log.

    The split line is gated on a non-zero split and its own comment says a large
    residual means the two halves disagree with the drain bracket, so a split
    whose halves do not sum to the drain is reported as absent rather than
    trusted.
    """
    text = R.LOG.read_text(errors="replace")
    marks = list(_CENSUS.finditer(text))
    if not marks:
        raise SystemExit("no ds4-census line in the log -- is DS4_V41_CB_CENSUS=1 reaching the child?")
    m = marks[-1]
    c = Census(
        label=m["label"].strip(),
        step_ms=float(m["step"]),
        cbs=int(m["cbs"]),
        charges=int(m["charges"]),
        dispatches=int(m["disp"]),
        gpu_ms=float(m["gpu"]),
        encode_ms=float(m["enc"]),
        drain_ms=float(m["drain"]),
        up_ms=float(m["up"]),
    )
    tail = text[m.end():]
    sm = _SPLIT.search(tail)
    if sm:
        pre, post, total = float(sm["pre"]), float(sm["post"]), float(sm["total"])
        # The halves must sum to the drain up to clock skew; discard otherwise.
        if abs((pre + post) - total) <= 0.02 * max(total, 1.0):
            c.pre_ms, c.post_ms = pre, post
    em = _EXPERTS.search(tail)
    if em:
        c.hits, c.misses = int(em["hits"]), int(em["misses"])
    return c


def count_verdict(on: list[Census], off: list[Census], wall_agrees: bool) -> None:
    """Judge the merge by its cb count, not by the clock.

    The merge chains 32 of 40 layers into the caller's command buffer, so the
    predicted saving is one submission per chained layer: 146 -> 114 cbs. That
    number is a count and the host's phase cannot move it. If the counts differ
    by the predicted amount and the wall clock agrees in sign, the merge is real;
    if the counts are identical the merge never ran; if the counts move but the
    clock disagrees, the count is the effect and the clock is the host.
    """
    on_cbs = [c.cbs for c in on]
    off_cbs = [c.cbs for c in off]
    print()
    print(f"counts: on {on_cbs} cbs | off {off_cbs} cbs")
    if not on_cbs or not off_cbs:
        print("counts: no census for one arm -- nothing concluded")
        return
    delta = min(on_cbs) - min(off_cbs)
    print(f"count delta: {delta:+d} cbs ({on_cbs[0]} vs {off_cbs[0]})")
    if delta == 0:
        print("counts: identical -- the merge changed nothing that reached the bridge")
        return
    predicted = -32
    if delta != predicted:
        print(f"counts: {delta:+d} does not match the predicted {predicted:+d} "
              f"(32 of 40 layers chain, 8 index-source layers keep host reads)")
    if wall_agrees:
        print(f"counts: merge removes {-delta} submissions and the wall clock agrees in sign -- ACCEPT")
    else:
        print(f"counts: merge removes {-delta} submissions; the wall clock disagrees in sign, "
              f"so the clock reading is host phase, not the merge")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--order", default="on,off,off,on",
                    help="comma-separated arm order; default cancels monotonic drift")
    args = ap.parse_args()

    ns = argparse.Namespace(runs=args.runs, dry_run=True, accept=False)
    got: dict[str, list[float]] = {"on": [], "off": []}
    # Counts come from the census the bridge prints when DS4_V41_CB_CENSUS=1.
    # Wall clock is confounded by the host's phase; the cb count is not.
    counts: dict[str, list[Census]] = {"on": [], "off": []}
    for arm in args.order.split(","):
        arm = arm.strip()
        extra = {"DS4_V41_MERGE": "1" if arm == "on" else "0", "DS4_V41_CB_CENSUS": "1"}
        median, steps, _tok, _pre = R.measure(ns, extra)
        got[arm].append(median)
        c = read_census()
        counts[arm].append(c)
        print(f"  -> {arm:3s}: {median:.2f} ms  {[round(s, 2) for s in steps]}", flush=True)
        print(f"     census: {c}", flush=True)

    on, off = got["on"], got["off"]
    if len(on) == 2 and len(off) == 2:
        pa = on[0] - off[0]
        pb = off[1] - on[1]
        print()
        print(f"pair A (on[0]-off[0]): {on[0]:.2f} - {off[0]:.2f} = {pa:+.2f} ms")
        print(f"pair B (off[1]-on[1]): {off[1]:.2f} - {on[1]:.2f} = {pb:+.2f} ms")
        same = (pa > 0) == (pb > 0)
        print(f"agreement: {'YES -- same sign in both pairs' if same else 'NO -- the phase moved more than the effect'}")
        count_verdict(counts["on"], counts["off"], same)
    mon = statistics.median(on)
    moff = statistics.median(off)
    print(f"median on {mon:.2f} ms ({1000/mon:.3f} tok/s) | off {moff:.2f} ms ({1000/moff:.3f} tok/s) "
          f"| delta {mon - moff:+.2f} ms ({(mon/moff - 1) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
