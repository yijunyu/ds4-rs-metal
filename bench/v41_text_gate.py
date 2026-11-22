#!/usr/bin/env python3
"""Served TEXT gate for the V4.1 Coder: does an env override change the output?

The owner relaxed the campaign gate on 2026-11-22 from "every kernel bit matches
upstream" to "the served output text is byte-identical". This is that gate's
instrument. It runs bench/v41_served_bench.py twice -- base, then base plus the
override -- greedy, and compares the generated text byte for byte.

  python3 bench/v41_text_gate.py KEY=VALUE [KEY=VALUE ...]          # short screen
  python3 bench/v41_text_gate.py --full KEY=VALUE [KEY=VALUE ...]   # the pinned protocol

The short screen uses the first --chars characters of the round fixture and
--tokens generated tokens (default 600 chars, 64 tokens), so a prefill on a slow
box costs a minute rather than twenty. It is a SCREEN: a candidate that passes it
must still pass --full (the 1019-token, 128-token protocol of v41_coder_round.py)
before it may serve or bank a KPI. Exit 0 = identical, 1 = differs, 2 = error.
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import v41_coder_round as rnd  # noqa: E402  (FIXTURE, MODEL, LOG)


def one(prompt: str, tokens: int, extra: dict[str, str]) -> str:
    env = dict(os.environ)
    env.update(
        {
            "DS4_V41_MODEL": str(rnd.MODEL),
            "DS4_V41_PROMPT": prompt,
            "DS4_V41_MAX_TOKENS": str(tokens),
            "DS4_V41_WARMUP_TOKENS": "1",
            "DS4_V41_WARMUP_PASSES": "1",
            "DS4_V41_RUNS": "1",
            "DS4_V41_SLAB_PREAD": "0",
            "DS4_V41_EXPERT_CACHE": os.environ.get("DS4_V41_EXPERT_CACHE", "96"),
            "DS4_V41_CTX": "262144",
            "DS4_V41_LOG": str(rnd.LOG),
        }
    )
    env.update(extra)
    out = subprocess.run(
        [sys.executable, str(ROOT / "bench/v41_served_bench.py")],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True,
    ).stdout
    m = re.search(r"^run 1: .*? text=(.*)$", out, re.M)
    if not m:
        raise RuntimeError(f"no run line in:\n{out[-2000:]}")
    # The bench prints repr(text); evaluate it back to the exact string.
    import ast
    return ast.literal_eval(m.group(1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("overrides", nargs="+", metavar="KEY=VALUE")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--chars", type=int, default=600)
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    extra = {}
    for kv in a.overrides:
        k, _, v = kv.partition("=")
        if not k or not _:
            print(f"bad override {kv!r}", file=sys.stderr)
            return 2
        extra[k] = v
    text = rnd.FIXTURE.read_text()
    if a.full:
        prompt, tokens = text + text[:2000], 128
    else:
        prompt, tokens = text[: a.chars], a.tokens
    try:
        base = one(prompt, tokens, {})
        cand = one(prompt, tokens, extra)
    except Exception as e:  # noqa: BLE001
        print(f"text gate: ERROR {e}", file=sys.stderr)
        return 2
    hb = hashlib.sha256(base.encode()).hexdigest()[:16]
    hc = hashlib.sha256(cand.encode()).hexdigest()[:16]
    mode = "full" if a.full else f"screen {a.chars} chars / {tokens} tokens"
    if base == cand:
        print(f"text gate ({mode}) {' '.join(a.overrides)}: IDENTICAL sha {hb}")
        return 0
    i = next((k for k, (x, y) in enumerate(zip(base, cand)) if x != y), min(len(base), len(cand)))
    print(f"text gate ({mode}) {' '.join(a.overrides)}: DIFFERS base {hb} cand {hc}, first at char {i}")
    print(f"  base: {base[max(0, i - 40): i + 40]!r}")
    print(f"  cand: {cand[max(0, i - 40): i + 40]!r}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
