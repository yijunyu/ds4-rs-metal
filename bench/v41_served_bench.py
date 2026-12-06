#!/usr/bin/env python3
"""Served DeepSeek-V4.1-Flash measurement on a real shard set.

Starts ds4-server, waits for it to bind, runs one warm-up token, then two
short greedy completions and prints the server's own `ds4-profile:` line for
each. Every number is from the HTTP response or the engine's profile line; no
estimate is printed.

Usage:
  python3 bench/v41_served_bench.py
  DS4_V41_MODEL=/path/to/shards DS4_V41_BIN=target/release/ds4-server \
    DS4_V41_PORT=8800 python3 bench/v41_served_bench.py

The model stays in the page cache across the runs; the first run after a cold
load is not a warm-cache figure. Compare like with like before quoting one.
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
MODEL = Path(
    os.environ.get(
        "DS4_V41_MODEL",
        "/Volumes/Data/models-archive/DeepSeek-V4.1-Flash-1017-UD-IQ1_S",
    )
)
PORT = int(os.environ.get("DS4_V41_PORT", "8800"))
PROMPT = os.environ.get("DS4_V41_PROMPT", "The")
MAX_TOKENS = int(os.environ.get("DS4_V41_MAX_TOKENS", "4"))
WARMUP_TOKENS = int(os.environ.get("DS4_V41_WARMUP_TOKENS", "1"))
WARMUP_PASSES = int(os.environ.get("DS4_V41_WARMUP_PASSES", "1"))
RUNS = int(os.environ.get("DS4_V41_RUNS", "2"))
CTX = int(os.environ.get("DS4_V41_CTX", "0"))
LOG = Path(os.environ.get("DS4_V41_LOG", "/tmp/ds4-v41-bench.log"))
# Per-request HTTP timeout. A 1019-token prefill took 1188.7 s on m1u with
# :8017 resident (row 195), against the old fixed 1200 s, so the --full text
# gate could not finish. The default is now an hour.
HTTP_TIMEOUT = float(os.environ.get("DS4_V41_HTTP_TIMEOUT", "3600"))


# How long to wait for the bind line. MEASURED 2026-12-06 on m1u: this
# model binds at 360 s warm (156 GB of tensor data, 78 s of it expert
# seeding), so the old hardcoded 300 s raised "server did not bind" on a
# healthy server and the KPI reader could not read anything. 900 s is the
# value the end-to-end driver already used successfully, and it carries
# margin over a cold read.
BIND_TIMEOUT = float(os.environ.get("DS4_V41_BIND_TIMEOUT", "900"))


def wait_ready(proc: subprocess.Popen, timeout: float = BIND_TIMEOUT) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = LOG.read_text(errors="replace")[-4000:] if LOG.exists() else ""
            raise RuntimeError(f"server exited {proc.returncode}\n{tail}")
        if LOG.exists() and "listening on" in LOG.read_text(errors="replace"):
            return
        time.sleep(1.0)
    raise RuntimeError(f"server did not bind in {timeout}s")


def post(max_tokens: int) -> tuple[dict, float]:
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=HTTP_TIMEOUT)
    body = json.dumps(
        {
            "model": "deepseek-v4",
            "prompt": PROMPT,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
    )
    t0 = time.perf_counter()
    conn.request("POST", "/v1/completions", body, {"content-type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    elapsed = time.perf_counter() - t0
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:2000]!r}")
    return json.loads(raw), elapsed


def newest_profile() -> str:
    if not LOG.exists():
        return "(no log)"
    lines = [
        line
        for line in LOG.read_text(errors="replace").splitlines()
        if line.startswith("ds4-profile:")
    ]
    return lines[-1] if lines else "(no ds4-profile line)"


def main() -> int:
    for path, what in ((BIN, "binary"), (MODEL, "model")):
        if not path.exists():
            print(f"missing {what}: {path}", file=sys.stderr)
            return 2
    if LOG.exists():
        LOG.unlink()
    log = LOG.open("w")
    env = dict(os.environ, DS4_SERVER_PROFILE="1")
    argv = [str(BIN), "--model", str(MODEL), "--port", str(PORT)]
    if CTX:
        argv += ["--ctx", str(CTX)]
    proc = subprocess.Popen(
        argv,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    try:
        wait_ready(proc)
        for i in range(1, WARMUP_PASSES + 1):
            warm, warm_s = post(WARMUP_TOKENS)
            print(
                f"warm-up {i}/{WARMUP_PASSES} ({WARMUP_TOKENS} token(s)): "
                f"{warm_s:.2f}s usage={warm.get('usage')} "
                f"text={warm['choices'][0].get('text')!r}"
            )
        for run in range(1, RUNS + 1):
            result, elapsed = post(MAX_TOKENS)
            print(
                f"run {run}: {elapsed:.3f}s usage={result.get('usage')} "
                f"text={result['choices'][0].get('text')!r}"
            )
            print(f"  {newest_profile()}")
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
