#!/usr/bin/env python3
"""Expert-cache hit rate from an inkling2 expert trace.

The trace is produced by `inkling2_probe --session --expert-trace PATH`: one
line per layer per token, `pos layer id0 ... id7`. For each per-layer slot
budget this simulates an LRU over the selection stream and prints the aggregate
hit rate, the per-layer spread, and (with --expert-bytes) the implied expert
read per token.

Usage:
  python3 flashrsi/inkling2-stream/expert_cache_sim.py TRACE \
      --slots 8,16,32,64,96,128 --expert-bytes 3280000000
"""
import argparse
from collections import OrderedDict, defaultdict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--slots", default="8,16,32,64,96,128")
    ap.add_argument(
        "--expert-bytes",
        type=int,
        default=0,
        help="expert bytes per token at zero hits (the probe's `expertread` line)",
    )
    args = ap.parse_args()

    budgets = [int(x) for x in args.slots.split(",") if x.strip()]
    seq = defaultdict(list)  # layer -> list of selected-id lists, in position order
    positions = set()
    rows = 0
    bad_rows = 0
    max_id = -1
    with open(args.trace) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            pos, layer = int(parts[0]), int(parts[1])
            ids = [int(x) for x in parts[2:]]
            positions.add(pos)
            rows += 1
            if len(ids) != 8:
                bad_rows += 1
            max_id = max(max_id, max(ids, default=-1))
            seq[layer].append(ids)

    print(
        f"trace {rows} rows, {len(positions)} positions, {len(seq)} layers, "
        f"{bad_rows} rows with != 8 ids, max id {max_id}"
    )
    distinct = sorted(len({e for ids in s for e in ids}) for s in seq.values())
    n = len(distinct)
    print(
        f"distinct experts per layer: min {distinct[0]} median {distinct[n // 2]} "
        f"max {distinct[-1]} of 384"
    )

    for budget in budgets:
        agg_hits = agg_total = 0
        per_layer = []
        for layer in sorted(seq):
            cache = OrderedDict()
            hits = misses = 0
            for ids in seq[layer]:
                for e in ids:
                    if e in cache:
                        hits += 1
                    else:
                        misses += 1
                for e in ids:
                    cache[e] = None
                    cache.move_to_end(e)
                while len(cache) > budget:
                    cache.popitem(last=False)
            per_layer.append(hits / (hits + misses) if hits + misses else 0.0)
            agg_hits += hits
            agg_total += hits + misses
        agg = agg_hits / agg_total if agg_total else 0.0
        per_layer.sort()
        print(
            f"slots {budget:4d}: aggregate {100 * agg:5.1f}%  "
            f"per-layer min {100 * per_layer[0]:5.1f}% "
            f"median {100 * per_layer[n // 2]:5.1f}% "
            f"max {100 * per_layer[-1]:5.1f}%"
        )
        if args.expert_bytes:
            print(
                f"            implied expert bytes/token "
                f"{args.expert_bytes * (1 - agg) / 1e9:.2f} GB "
                f"(zero-hit {args.expert_bytes / 1e9:.2f} GB)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
