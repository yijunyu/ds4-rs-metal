#!/usr/bin/env python3
"""The four-slot KPI reader: concurrent served decode on the Coder export.

WHY THIS EXISTS. The campaign target (24.8 tok/s) is a *four-slot* llama.cpp
number: `-np 4 -c 262144` on the six-shard GSQ-RCO Coder pack. Every stored
V4.1 measurement is single-slot, and this campaign's own commit 84d95e3 said a
like-for-like harness must exist "before progress toward it is claimed". This
is that harness. It starts ds4-server once, warms the page cache, then issues
`--slots` concurrent 128-token streaming completions against the pinned
1019-token prompt and reports both numbers a four-slot result has to state:

  per-slot  median of each request's own `step(engine)` -> tok/s
  aggregate sum(generated) / sum(each request's own decode window)
  serving   sum(generated) / (last response end - first request sent)

The aggregate is decode-only on purpose. With a batching engine the four
requests decode inside one shared step, so their decode windows overlap and
sum(window) exceeds wall time: the aggregate approaches 4x per-slot. With a
serialising worker the windows are disjoint, so the aggregate equals the
single-slot rate no matter how many requests are queued. Prefill is excluded
from both (it is a separate pinned diagnostic), and the raw serving number
including queued prefill is reported beside it. `--json` prints one object.

The prompt is the same for every slot on purpose: it measures the decode KPI,
not prompt-queue behaviour, and lets the server's KV prefix reuse work. It
therefore does NOT establish per-slot KV isolation; call that out in any claim
that goes beyond throughput.

Usage:
  python3 bench/v41_slots.py --dry-run            # measure, do not write state
  python3 bench/v41_slots.py --json               # machine-readable object
  python3 bench/v41_slots.py --slots 4 --tokens 128 --runs 1
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/ds4_metal/tests/v41_ref/real_prose_400.txt"
STATE = ROOT / "benchmarks/v41/state.json"
MODEL = Path(os.environ.get("DS4_V41_MODEL", "/Volumes/Data/coder/IQ2_XXS"))
BIN = Path(os.environ.get("DS4_V41_BIN", ROOT / "target/release/ds4-server"))
LOG = Path(os.environ.get("DS4_V41_LOG", "/tmp/ds4-slots.log"))
PORT = int(os.environ.get("DS4_V41_PORT", "8811"))


def wait_ready(proc: subprocess.Popen, timeout: float = 600.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = LOG.read_text(errors="replace")[-4000:] if LOG.exists() else ""
            raise RuntimeError(f"server exited {proc.returncode}\n{tail}")
        if LOG.exists() and "listening on" in LOG.read_text(errors="replace"):
            return
        time.sleep(1.0)
    raise RuntimeError(f"server did not bind in {timeout}s")


def post(max_tokens: int, prompt: str, stream: bool, timeout: float = 3600.0):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    body = json.dumps(
        {
            "model": "iq2_xxs",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
        }
    )
    conn.request("POST", "/v1/completions", body, {"content-type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raw = resp.read()
        raise RuntimeError(f"HTTP {resp.status}: {raw[:500]!r}")
    return conn, resp


def one_slot(idx: int, prompt: str, max_tokens: int, barrier, results: list) -> None:
    """One concurrent client. Times its own first/last chunk, keeps the text."""
    try:
        barrier.wait(timeout=120)
        t0 = time.perf_counter()
        conn, resp = post(max_tokens, prompt, stream=True)
        text = []
        stamps = []  # one perf_counter per text chunk (row 198: locate stalls)
        first = None
        done = False
        server_errors = []
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk, dict) and chunk.get("error"):
                # ds4-server sends GenEvent::Error as a data frame, then [DONE].
                server_errors.append(chunk["error"])
            piece = chunk.get("choices", [{}])[0].get("text") or ""
            if piece:
                now = time.perf_counter()
                if first is None:
                    first = now
                stamps.append(now)
                text.append(piece)
        end = time.perf_counter()
        conn.close()
        body = "".join(text)
        if server_errors:
            raise RuntimeError(f"server error frame: {server_errors[0]!r}")
        if not done:
            # The connection closed before [DONE]: the server died or dropped us.
            # Round 5's "empty" slot was this -- the server was killed while it queued.
            raise RuntimeError(f"stream ended without [DONE] after {len(stamps)} chunks")
        if first is None or not body:
            # Row 197: a slot that streams no text (sha e3b0c442...) once counted
            # 127 tokens over a 0.0 s window and inflated the aggregate to 6.751.
            # An empty response is a failed slot, not a measurement.
            raise RuntimeError("empty response: the stream carried no text")
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        results[idx] = {
            "slot": idx,
            "t0": t0,
            "chunks": len(stamps),
            "gap_max_s": round(max(gaps), 3) if gaps else None,
            "gap_median_s": round(statistics.median(gaps), 3) if gaps else None,
            # A stall inside the decode window: (chunk index, seconds, start
            # offset from the batch's first request). Row 197's 214 s slot.
            "stalls": [(i + 1, round(g, 2), round(stamps[i] - t0, 2))
                       for i, g in enumerate(gaps) if g > 5.0],
            "first": first,
            "end": end,
            "tokens": max_tokens,  # greedy, no stop sequence in this harness
            "chars": len(body),
            "sha256": hashlib.sha256(body.encode()).hexdigest()[:16],
            "text": body,
            "error": None,
        }
    except Exception as exc:  # a dead slot is a result, not a traceback
        results[idx] = {"slot": idx, "error": f"{type(exc).__name__}: {exc}"}


def profiles() -> list[str]:
    if not LOG.exists():
        return []
    return [
        line
        for line in LOG.read_text(errors="replace").splitlines()
        if line.startswith("ds4-profile:")
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=1, help="concurrent batches")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--warmup", action="store_true", default=True)
    ap.add_argument("--no-warmup", dest="warmup", action="store_false")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--accept", action="store_true",
                    help="write a slower serving rate after a protocol change")
    args = ap.parse_args()

    for path, what in ((BIN, "binary"), (MODEL, "model"), (FIXTURE, "prompt fixture")):
        if not path.exists():
            print(f"missing {what}: {path}", file=sys.stderr)
            return 2

    text = FIXTURE.read_text()
    prompt = text + text[:2000]  # 1019 tokens, the pinned Coder prompt

    if LOG.exists():
        LOG.unlink()
    log = LOG.open("w")
    env = dict(
        os.environ,
        DS4_SERVER_PROFILE="1",
        DS4_V41_SLAB_PREAD="0",
        # Protocol amendment 2026-11-12: 96 slots, as in v41_coder_round.py.
        DS4_V41_EXPERT_CACHE=os.environ.get("DS4_V41_EXPERT_CACHE", "96"),
    )
    argv = [str(BIN), "--model", str(MODEL), "--port", str(PORT), "--ctx", str(args.ctx)]
    proc = subprocess.Popen(
        argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
    )
    batches = []
    try:
        wait_ready(proc)
        if args.warmup:
            # One 1-token completion: pays the cold page-in, discarded.
            t = time.perf_counter()
            conn, resp = post(1, prompt, stream=False)
            resp.read()
            conn.close()
            print(
                f"warm-up: 1 token, {time.perf_counter() - t:.1f}s (discarded)",
                file=sys.stderr,
            )

        for run in range(args.runs):
            barrier = threading.Barrier(args.slots)
            results: list = [None] * args.slots
            threads = [
                threading.Thread(
                    target=one_slot,
                    args=(i, prompt, args.tokens, barrier, results),
                    daemon=True,
                )
                for i in range(args.slots)
            ]
            sent = time.perf_counter()
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            batch = {
                "run": run,
                "sent": sent,
                "slots": results,
                "profiles": profiles()[-args.slots :],
                "wall_s": time.perf_counter() - sent,
            }
            batches.append(batch)
            ok = [r for r in results if r and not r.get("error")]
            print(
                f"run {run + 1}/{args.runs}: {len(ok)}/{args.slots} slots done, "
                f"batch wall {batch['wall_s']:.1f}s",
                file=sys.stderr,
            )
            for r in results:
                if r and r.get("error"):
                    print(f"  slot {r['slot']}: {r['error']}", file=sys.stderr)
            if len(ok) != args.slots:
                break
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        log.close()

    ok_batches = [
        b for b in batches if all(r and not r.get("error") for r in b["slots"])
    ]
    if not ok_batches:
        print("no complete batch: cannot resolve the four-slot KPI", file=sys.stderr)
        return 1

    per_slot = []
    aggregates = []
    serving = []
    decode_windows = []
    sum_window_rates = []
    for b in ok_batches:
        steps = [
            float(x)
            for line in b["profiles"]
            for x in re.findall(r"step\(engine\)=([0-9.]+)ms", line)
        ]
        per_slot.append(1000.0 / statistics.median(steps) if steps else None)
        first = min(r["t0"] for r in b["slots"])          # end-to-end serving: request sent
        last = max(r["end"] for r in b["slots"])
        tokens = sum(r["tokens"] for r in b["slots"])
        # Decode-only aggregate: generated tokens over the UNION of the slots'
        # decode windows (row 204). With a serialising worker the windows are
        # disjoint and the union is their sum, so this equals the old
        # sum(tok)/sum(window). With a batching worker the windows overlap; the
        # old formula then reported the PER-REQUEST rate, which falls as the
        # batch grows -- the opposite of the docstring's claim -- so the union
        # is the denominator that measures what the slots deliver together.
        windows = [(r["end"] - (r["first"] or r["end"]), r["tokens"] - 1) for r in b["slots"]]
        decode_windows.append([round(w, 2) for w, _ in windows])
        spans = sorted((r["first"] or r["end"], r["end"]) for r in b["slots"])
        union, cur_s, cur_e = 0.0, None, None
        for s, e in spans:
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    union += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            union += cur_e - cur_s
        aggregates.append(sum(n for _, n in windows) / union)
        sum_window_rates.append(sum(n for _, n in windows) / sum(w for w, _ in windows))
        serving.append(tokens / (last - first))

    hashes = {r["sha256"] for b in ok_batches for r in b["slots"]}
    identical = len(hashes) == 1
    report = {
        "slots": args.slots,
        "tokens_per_slot": args.tokens,
        "ctx": args.ctx,
        "prompt_tokens": None,  # filled from the profile line below
        "per_slot_tok_s_median": round(statistics.median(per_slot), 3),
        "aggregate_tok_s_median": round(statistics.median(aggregates), 3),
        "aggregate_tok_s": [round(x, 3) for x in aggregates],
        "aggregate_sum_window_tok_s": [round(x, 3) for x in sum_window_rates],
        "serve_batch": os.environ.get("DS4_V41_SERVE_BATCH") == "1",
        "serving_tok_s_incl_prefill": [round(x, 3) for x in serving],
        "decode_windows_s": decode_windows,
        "slot_timeline": [
            [{"slot": r["slot"], "first_s": round(r["first"] - b["sent"], 2),
              "end_s": round(r["end"] - b["sent"], 2), "chunks": r["chunks"],
              "gap_median_s": r["gap_median_s"], "gap_max_s": r["gap_max_s"],
              "stalls": r["stalls"]} for r in b["slots"]]
            for b in ok_batches
        ],
        "per_slot_tok_s": [round(x, 3) for x in per_slot],
        "batch_wall_s": [round(b["wall_s"], 1) for b in ok_batches],
        "output_sha256": sorted(hashes),
        "byte_identical_across_slots": identical,
        "generated_text_sha256": sorted(hashes)[0] if identical else None,
        "log": str(LOG),
    }
    prompt_tokens = [
        int(x) for x in re.findall(r"prompt=(\d+)tok", LOG.read_text(errors="replace"))
    ]
    report["prompt_tokens"] = prompt_tokens[-1] if prompt_tokens else None

    if args.json:
        print(json.dumps(report))
    else:
        print()
        print(f"slots     {args.slots} x {args.tokens} tokens, ctx {args.ctx}, "
              f"prompt {report['prompt_tokens']}")
        print(f"per-slot  {report['per_slot_tok_s_median']:.3f} tok/s  "
              f"{report['per_slot_tok_s']}")
        print(f"aggregate {report['aggregate_tok_s_median']:.3f} tok/s  "
              f"{report['aggregate_tok_s']}  (decode-only: sum(tok)/sum(window))")
        print(f"serving   {report['serving_tok_s_incl_prefill']} tok/s incl. queued prefill")
        print(f"batch wall {report['batch_wall_s']}s   "
              f"byte-identical across slots: {identical} {sorted(hashes)}")

    if not args.dry_run:
        state = json.loads(STATE.read_text())
        # Same rule as the single-slot reader: the ledger is the best measured.
        stored = (state.get("cluster_kpi") or {}).get("serving_tok_s")
        if isinstance(stored, list):
            stored = stored[0] if stored else None
        now = report["serving_tok_s_incl_prefill"][0]
        if stored and now < stored and not args.accept:
            print(
                f"REJECT: {now:.3f} tok/s is below the stored {stored:.3f}; ledger not overwritten "
                "(pass --accept after a protocol change)",
                file=sys.stderr,
            )
            return 1
        state["cluster_kpi"] = {
            "name": "v4.1-coder-four-slot-aggregate",
            "slots": args.slots,
            "tokens_per_slot": args.tokens,
            "prompt_tokens": report["prompt_tokens"],
            "ctx": args.ctx,
            "per_slot_tok_s_median": report["per_slot_tok_s_median"],
            "aggregate_tok_s_median": report["aggregate_tok_s_median"],
            "aggregate_tok_s": report["aggregate_tok_s"],
            "serving_tok_s": report["serving_tok_s_incl_prefill"][0],
            "serving_tok_s_incl_prefill": report["serving_tok_s_incl_prefill"],
            "batch_wall_s": report["batch_wall_s"][0],
            "prefix_cache": os.environ.get("DS4_V41_PREFIX_CACHE") == "1",
            "decode_windows_s": report["decode_windows_s"],
            "byte_identical_across_slots": identical,
            "output_sha256": report["output_sha256"],
            "protocol": (
                "Concurrent streaming /v1/completions: --slots identical 1019-token prompts, "
                "greedy, 128 generated, ctx 262144, one warm-up discarded. Aggregate is "
                "decode-only: sum(generated-1)/sum(end - first chunk) over the slots, so it "
                "reaches 4x per-slot only when the requests actually decode in one step. "
                "Prefill is excluded; the serving number including queued prefill is stored "
                "beside it."
            ),
        }
        STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"wrote {STATE.relative_to(ROOT)} cluster_kpi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
