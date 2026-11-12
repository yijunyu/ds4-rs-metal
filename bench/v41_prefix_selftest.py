#!/usr/bin/env python3
"""Byte-identity checks for the V4.1 prefix cache, with and without reuse.

The cache is a serving shortcut: it may only change WHEN work happens, never
WHAT is generated. Three cases, each run twice (cache off, cache on) and
compared byte for byte:

  repeat     A then A            the exact-repeat path
  extend     A then A + tail     the content/suffix split
  different  A then C            C shares no content prefix and must NOT reuse

Run it with the model free; it starts and stops its own server.

  python3 bench/v41_prefix_selftest.py
  python3 bench/v41_prefix_selftest.py --slots   # the four-slot >=2 repeats rule
"""
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("DS4_V41_BIN", ROOT / "target/release/ds4-server"))
MODEL = Path(os.environ.get("DS4_V41_MODEL", "/Volumes/Data/coder/IQ2_XXS"))
PORT = int(os.environ.get("DS4_V41_PORT", "8815"))
LOG = Path("/tmp/ds4-prefix-selftest.log")

TEXT = (ROOT / "crates/ds4_metal/tests/v41_ref/real_prose_400.txt").read_text()
A = TEXT[:1200]
TAIL = (" The harbour master logs each arrival in a ledger that never leaves "
        "the desk, and the tide table is corrected by hand.")
C = ("A different page entirely: the market opens before the light, and the "
     "fishmongers argue over ice while the buses idle.") + TEXT[1200:2400]


def post(prompt, n):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
    body = json.dumps({"model": "iq2_xxs", "prompt": prompt,
                       "max_tokens": n, "temperature": 0})
    c.request("POST", "/v1/completions", body, {"content-type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(raw[:400])
    return json.loads(raw)["choices"][0]["text"]


def run(mode):
    log = LOG.open("w")
    env = dict(os.environ, DS4_SERVER_PROFILE="1", DS4_V41_SLAB_PREAD="0",
               DS4_V41_PREFIX_CACHE=mode, DS4_V41_EXPERT_CACHE="96")
    p = subprocess.Popen([str(BIN), "--model", str(MODEL), "--port", str(PORT), "--ctx", "262144"],
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    try:
        t = time.time()
        while time.time() - t < 600:
            if LOG.exists() and "listening on" in LOG.read_text(errors="replace"):
                break
            if p.poll() is not None:
                raise RuntimeError("server exited")
            time.sleep(1)
        out = {}
        post(A, 1)                       # prefill A and (with the cache on) store it
        out["repeat"] = post(A, 8)
        post(A, 1)                       # make A the cached entry again
        out["extend"] = post(A + TAIL, 8)
        out["different"] = post(C, 8)
        return out
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        p.wait(timeout=20)
        log.close()


PINNED_SHA = "b3d28506bea89b19"


def slots_batch() -> dict:
    """One four-slot batch with the cache on, parsed from the reader's JSON."""
    env = dict(os.environ, DS4_V41_PREFIX_CACHE="1", DS4_V41_EXPERT_CACHE="96")
    p = subprocess.run(
        [sys.executable, str(ROOT / "bench/v41_slots.py"), "--dry-run", "--json"],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise SystemExit(f"v41_slots failed: {p.stderr[-400:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def check_slots() -> int:
    """The campaign requires >=2 identical repeats: two batches must agree."""
    batches = [slots_batch(), slots_batch()]
    bad = 0
    for i, b in enumerate(batches, 1):
        same = b.get("byte_identical_across_slots") and b.get("generated_text_sha256") == PINNED_SHA
        print(
            f"batch {i}: {b.get('serving_tok_s_incl_prefill')} tok/s, "
            f"identical across slots {b.get('byte_identical_across_slots')}, "
            f"sha {b.get('generated_text_sha256')} -> {'ok' if same else 'MISMATCH'}"
        )
        bad += 0 if same else 1
    if len(batches) == 2 and batches[0].get("generated_text_sha256") != batches[1].get("generated_text_sha256"):
        print("FAIL: the two batches disagree with each other", file=sys.stderr)
        bad += 1
    if bad:
        print(f"FAIL: {bad} four-slot check(s)", file=sys.stderr)
    return 1 if bad else 0


def main():
    if "--slots" in sys.argv:
        return check_slots()
    off = run("0")
    on = run("1")
    bad = 0
    for case in ("repeat", "extend", "different"):
        same = off[case] == on[case]
        print(f"{case:<10} identical: {same}   {off[case][:48]!r}")
        bad += 0 if same else 1
    if bad:
        print(f"FAIL: {bad} case(s) differ with the prefix cache on", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
