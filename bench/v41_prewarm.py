#!/usr/bin/env python3
"""Pre-warm the export's page cache before a measurement.

The phase on this machine is page-cache residency (flashrsi history iter 54):
only ~41% of the 182.7 GB export is resident, the pinned protocol uses the
memcpy slab path (DS4_V41_SLAB_PREAD=0), and an uncached read runs 178 MB/s
against 19.6 GB/s cached -- a ~100x term that dwarfs every 5-25% kernel lever.

A single sequential pass warms a region durably, so this reads the shards and
reports the observed throughput. Run it before an A/B session and the arm order
stops being confounded with cache luck.

  python3 bench/v41_prewarm.py            # all shards, MB/s per shard
  python3 bench/v41_prewarm.py --check    # report without reading (residency probe)

Note: warming 182.7 GB of a 137 GB machine is not fully possible -- the page
cache is smaller than the working set, so a full pass evicts its own start. The
figures below are therefore per-shard and printed as measured; treat a shard
that reads at >1 GB/s as warm and a shard near 178 MB/s as cold.
"""
import argparse
import os
import time
from pathlib import Path

MODEL = Path(os.environ.get("DS4_V41_MODEL", "/Volumes/Data/coder/IQ2_XXS"))
CHUNK = 1 << 20


def shards() -> list[Path]:
    return sorted(MODEL.glob("*.gguf"))


def read_shard(path: Path, check: bool) -> tuple[float, float]:
    """Read (or sample) one shard; return (bytes, MB/s)."""
    size = path.stat().st_size
    if check:
        # Sample the head, middle and tail: one page each is enough to tell a
        # fully-cold shard (it will block) from a warm one.
        total, t0 = 0, time.time()
        with path.open("rb") as f:
            for off in (0, size // 2, max(0, size - CHUNK)):
                f.seek(off)
                total += len(f.read(CHUNK))
        dt = max(time.time() - t0, 1e-6)
        # Report the sampled bytes, not the shard size: the caller prints GiB and
        # a 3 MiB sample against a 110 GiB shard would read as "0.00 GiB".
        return total, total / dt / 1e6

    total, t0 = 0, time.time()
    with path.open("rb") as f:
        while True:
            b = f.read(CHUNK * 8)
            if not b:
                break
            total += len(b)
    dt = max(time.time() - t0, 1e-6)
    return total, total / dt / 1e6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="residency probe, do not warm")
    args = ap.parse_args()

    ss = shards()
    if not ss:
        raise SystemExit(f"no .gguf shards under {MODEL} (set DS4_V41_MODEL)")
    grand = sum(s.stat().st_size for s in ss)
    print(f"prewarm: {len(ss)} shards, {grand / 2**30:.1f} GiB at {MODEL}")
    print(f"prewarm: total RAM is smaller than the working set; report is per-shard\n")

    cold, partial = [], []
    for s in ss:
        n, mbs = read_shard(s, args.check)
        # Measured regimes on this machine (history iter 54): a fully-cold region
        # reads ~178 MB/s, a partially-cached one ~5 GB/s, a hot one ~19 GB/s.
        # "warm" only above 12 GB/s; 1-12 GB/s is partial and is where the phase
        # lives, so it must not be reported as warm.
        if mbs > 12000:
            ver = "warm"
        elif mbs > 1000:
            ver = "PARTIAL"
        else:
            ver = "COLD"
        print(f"  {s.name[-24:]}: {n / 2**20:6.1f} MiB  {mbs:8.1f} MB/s  {ver}", flush=True)
        if mbs <= 1000:
            cold.append(s.name)
        elif mbs <= 12000:
            partial.append(s.name)

    print()
    what = "check" if args.check else "prewarm"
    print(f"{what}: {len(ss) - len(cold) - len(partial)} warm, "
          f"{len(partial)} partial, {len(cold)} cold")
    if cold:
        print(f"{what}: COLD shards: {cold}")
    if partial:
        # Partial is the dangerous case: it reads fast enough to look fine yet
        # still faults a real fraction of its pages, which is the phase.
        print(f"{what}: partial shards still faulting pages: {partial}")
    if not cold and not partial:
        print(f"{what}: all shards read fully warm; safe to compare arms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
