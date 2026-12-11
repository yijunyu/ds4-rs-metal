#!/usr/bin/env python3
"""KPI reader: single-stream served decode tok/s, Inkling-2-Small on the ds4 engine.

The benchmark is the v41 Coder single-slot protocol, unchanged: the checked-in
1019-token prose fixture, 128 greedy tokens, one warm-up discarded, three
measured runs, and the median `step(engine)` the SERVER itself prints under
DS4_SERVER_PROFILE=1. That is the instrument that measured 6.492 tok/s for
DeepSeek-V4.1-Flash on this host, so the target and the reading are like for
like: same fixture, same sampling, same machine, same clock.

The number is the LAST line. Three outcomes are distinguished, because the
campaign's own rule is that a missing model is never a number:

  * model absent, shard set incomplete, or binary absent  -> MISSING, exit 2
  * the engine tried the model and produced no token      -> "0.000", exit 0
  * any other failure (bind, transport, server crash)     -> exit 3

A load refusal is a real rate: the served engine produced zero tokens for this
model. The refusal text goes to stderr and the campaign records it in the
attempt; it is not silently folded into the number.

Usage:
  python3 flashrsi/inkling2-stream/kpi_decode_tps.py            # 3 runs, the KPI
  python3 flashrsi/inkling2-stream/kpi_decode_tps.py --runs 1   # smoke
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "/Volumes/Data/models/inkling-2/Inkling-2-Small-UD-IQ2_XXS"
EXPECTED_BYTES = 190_584_243_104
FIXTURE = ROOT / "crates/ds4_metal/tests/v41_ref/real_prose_400.txt"
BENCH = ROOT / "bench/v41_served_bench.py"


def shard_bytes(model: Path) -> int:
    return sum(p.stat().st_size for p in sorted(model.glob("*.gguf")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--model", default=os.environ.get("DS4_INKLING2_MODEL", DEFAULT_MODEL))
    ap.add_argument("--bin", default=os.environ.get("DS4_V41_BIN", str(ROOT / "target/release/ds4-server")))
    ap.add_argument("--port", default=os.environ.get("DS4_INKLING2_PORT", "8811"))
    ap.add_argument("--log", default=os.environ.get("DS4_INKLING2_LOG", "/tmp/ds4-inkling2-stream.log"))
    args = ap.parse_args()

    model, binary = Path(args.model), Path(args.bin)
    if not model.is_dir():
        print(f"MISSING: model directory absent: {model}", file=sys.stderr)
        return 2
    if not binary.is_file():
        print(f"MISSING: engine binary absent: {binary}", file=sys.stderr)
        return 2
    nbytes = shard_bytes(model)
    if nbytes != EXPECTED_BYTES:
        print(
            f"MISSING: shard set is {nbytes:,} B, expected {EXPECTED_BYTES:,} B "
            f"({len(list(model.glob('*.gguf')))} of 5 shards); a partial download must not produce a number",
            file=sys.stderr,
        )
        return 2
    if not FIXTURE.is_file():
        print(f"MISSING: fixture absent: {FIXTURE}", file=sys.stderr)
        return 2

    text = FIXTURE.read_text()
    log = Path(args.log)
    env = dict(os.environ)
    env.update(
        {
            "DS4_V41_BIN": str(binary),
            "DS4_V41_MODEL": str(model),
            "DS4_V41_PROMPT": text + text[:2000],  # 1019 tokens, under the 1024 block
            "DS4_V41_MAX_TOKENS": "128",
            "DS4_V41_WARMUP_TOKENS": "1",
            "DS4_V41_WARMUP_PASSES": "1",
            "DS4_V41_RUNS": str(args.runs),
            "DS4_V41_CTX": "262144",
            "DS4_V41_PORT": str(args.port),
            "DS4_V41_LOG": str(log),
        }
    )
    proc = subprocess.run([sys.executable, str(BENCH)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        tail = ""
        if log.is_file():
            lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
            tail = "\n".join(lines[-4:])
        refused = "model load failed" in tail
        print(proc.stderr.strip()[-2000:], file=sys.stderr)
        if tail:
            print(f"--- server log tail ---\n{tail}", file=sys.stderr)
        if refused:
            print("0.000")
            return 0
        print(f"FAIL: instrument failed (rc={proc.returncode}), not a load refusal", file=sys.stderr)
        return 3

    steps = [float(x) for x in re.findall(r"step\(engine\)=([0-9.]+)ms", log.read_text(errors="replace"))]
    if len(steps) < args.runs:
        print(f"FAIL: expected {args.runs} profiles, found {len(steps)}", file=sys.stderr)
        return 3
    steps = steps[-args.runs:]
    median = statistics.median(steps)
    tok_s = 1000.0 / median
    print(f"inkling2-stream: {len(steps)} x 128 tokens, steps {[round(s, 2) for s in steps]}, "
          f"median {median:.2f} ms = {tok_s:.3f} tok/s", file=sys.stderr)
    print(f"{tok_s:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
