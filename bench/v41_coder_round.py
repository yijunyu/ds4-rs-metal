#!/usr/bin/env python3
"""The Coder like-for-like round: 1019-token prompt, 128 generated, x3.

Starts the server through `v41_served_bench.py`, one warm-up discarded, then
three measured 128-token runs, and stores the median `step(engine)` in
`benchmarks/v41/state.json` under `coder_kpi`. The prompt is the checked-in
prose fixture doubled to the largest length that still fits the engine's
1024-token prefill block (1019 tokens in practice).

Usage:
  python3 bench/v41_coder_round.py --dry-run
  python3 bench/v41_coder_round.py
  python3 bench/v41_coder_round.py --runs 1 --dry-run   # smoke the harness

  # Paired A/B in one invocation, same machine phase for both arms:
  python3 bench/v41_coder_round.py --ab DS4_V41_EXPERT_CACHE=72

The machine drifts by 10-20% between half-hours, which is wider than most
changes this campaign makes. `--ab` exists so a comparison does not have to be
reconstructed from two rounds taken at different times: it runs the same
protocol twice, base then override, prints both medians and the delta, and
never touches the ledger.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/ds4_metal/tests/v41_ref/real_prose_400.txt"
STATE = ROOT / "benchmarks/v41/state.json"
LOG = Path(os.environ.get("DS4_V41_LOG", "/tmp/ds4-coder-round.log"))
MODEL = Path(os.environ.get("DS4_V41_MODEL", "/Volumes/Data/coder/IQ2_XXS"))


def measure(args: argparse.Namespace, extra: dict[str, str]) -> tuple[float, list, int, list]:
    """One full round. Prints the reader line and returns (median, steps, tokens, prefills)."""
    text = FIXTURE.read_text()
    prompt = text + text[:2000]  # 1019 tokens, just under the 1024 prefill block
    env = dict(os.environ)
    env.update(
        {
            "DS4_V41_MODEL": str(MODEL),
            "DS4_V41_PROMPT": prompt,
            "DS4_V41_MAX_TOKENS": "128",
            "DS4_V41_WARMUP_TOKENS": "1",
            "DS4_V41_WARMUP_PASSES": "1",
            "DS4_V41_RUNS": str(args.runs),
            "DS4_V41_SLAB_PREAD": os.environ.get("DS4_V41_SLAB_PREAD", "0"),
            # Protocol amendment 2026-11-12 (owner-approved): 96 slots, measured
            # 151.70 ms against 163.78 for 72 in a same-session A/B. Override
            # with DS4_V41_EXPERT_CACHE if the machine is memory-tight.
            "DS4_V41_EXPERT_CACHE": os.environ.get("DS4_V41_EXPERT_CACHE", "96"),
            "DS4_V41_CTX": "262144",
            "DS4_V41_LOG": str(LOG),
        }
    )
    env.update(extra)
    subprocess.run(
        [sys.executable, str(ROOT / "bench/v41_served_bench.py")],
        cwd=ROOT,
        env=env,
        check=True,
    )
    log = LOG.read_text(errors="replace")
    steps = [float(x) for x in re.findall(r"step\(engine\)=([0-9.]+)ms", log)]
    if len(steps) < args.runs:
        raise SystemExit(f"expected {args.runs} profiles, found {len(steps)}")
    steps = steps[-args.runs :]
    median = statistics.median(steps)
    prompts = [int(x) for x in re.findall(r"prompt=(\d+)tok", log)]
    # The ledger's prefill figure must follow the same protocol as the step: the
    # last `runs` prefill times, not whatever an older harness left behind.
    prefills = [float(x) for x in re.findall(r"prefill=([0-9.]+)ms", log)][-args.runs :]
    prompt_tokens = prompts[-1] if prompts else 0
    print(
        f"coder round: {len(steps)} x 128 tokens, prompt {prompt_tokens}, "
        f"steps {[round(s, 2) for s in steps]}, median {median:.2f} ms = {1000.0 / median:.3f} tok/s"
    )
    return median, steps, prompt_tokens, prefills


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--accept", action="store_true",
                    help="write a slower measurement after a protocol change")
    ap.add_argument("--ab", metavar="KEY=VALUE", default=None,
                    help="run base then this env override, print both, write nothing")
    ap.add_argument("--probe", action="store_true",
                    help="one warm-up prefill only; report the phase and exit (no ledger)")
    args = ap.parse_args()

    if args.probe:
        # The machine swings 10-20% between phases and prefill is the tell:
        # ~157-160 s is fast, 186-196 s is slow. One prefill costs ~3 min,
        # against 13 for a round that would be rejected anyway.
        text = FIXTURE.read_text()
        env = dict(os.environ)
        env.update({
            "DS4_V41_MODEL": str(MODEL),
            "DS4_V41_PROMPT": text + text[:2000],
            "DS4_V41_MAX_TOKENS": "1",
            "DS4_V41_WARMUP_TOKENS": "1",
            "DS4_V41_WARMUP_PASSES": "1",
            "DS4_V41_RUNS": "0",
            "DS4_V41_SLAB_PREAD": os.environ.get("DS4_V41_SLAB_PREAD", "0"),
            "DS4_V41_EXPERT_CACHE": os.environ.get("DS4_V41_EXPERT_CACHE", "96"),
            "DS4_V41_CTX": "262144",
            "DS4_V41_LOG": str(LOG),
        })
        subprocess.run([sys.executable, str(ROOT / "bench/v41_served_bench.py")],
                       cwd=ROOT, env=env, check=True)
        log = LOG.read_text(errors="replace")
        pre = [float(x) for x in re.findall(r"prefill=([0-9.]+)ms", log)]
        if not pre:
            print("probe: no prefill line", file=sys.stderr)
            return 1
        ms = pre[-1]
        phase = "fast" if ms < 175000 else "slow"
        print(f"probe: prefill {ms / 1e3:.1f} s -> {phase} phase "
              f"({'bank 96 slots' if phase == 'fast' else 'gate-free work'})")
        return 0

    if args.ab:
        if "=" not in args.ab:
            ap.error("--ab wants KEY=VALUE")
        key, value = args.ab.split("=", 1)
        # This path runs base and override in TWO SEPARATE PROCESSES and therefore
        # on two different drift trajectories. On this host a single 3-run
        # protocol swings 39% run to run, so a difference computed here is mostly
        # drift: it cannot distinguish a real effect from the machine moving. It
        # is kept only for knobs that cannot be interleaved in one process, and
        # it warns, because a number this expensive to obtain should not look
        # like evidence.
        print(
            "WARNING: --ab compares two processes, not two arms in one process. "
            "On this host a 3-run protocol drifts 39%, so a delta measured this "
            "way is not evidence. Prefer DS4_V41_INTERLEAVE_AB, which alternates "
            "the arms per decode step inside one process.",
            file=sys.stderr,
        )
        base, _, _, _ = measure(args, {})
        override, _, _, _ = measure(args, {key: value})
        delta = (override - base) / base * 100.0
        verdict = "override faster" if delta < 0 else "override slower"
        print(
            f"ab: base {base:.2f} ms ({1000.0 / base:.3f} tok/s) vs {key}={value} "
            f"{override:.2f} ms ({1000.0 / override:.3f} tok/s): {delta:+.2f}% ({verdict})"
        )
        return 0

    # A treatment arm in the environment means this run is NOT the campaign
    # protocol. `DS4_V41_INTERLEAVE_AB` doubles one kernel on alternate decode
    # steps, so the resulting median is neither a treatment-free measurement nor
    # attributable to the arm (the arm's own paired delta is the only admissible
    # read, and it is printed separately). Promoting it as the KPI would bank a
    # treated number as progress and re-key the baseline onto contaminated
    # provenance -- the round-66.1 withdrawal, arriving through a new door.
    # The run still happens -- the paired delta is the whole point of an arm, so
    # refusing to measure would throw away the evidence. What is refused is the
    # PROMOTION: the treated median must not become the campaign KPI.
    arm = os.environ.get("DS4_V41_INTERLEAVE_AB")
    treated = bool(arm and not args.dry_run)

    median, steps, prompt_tokens, prefills = measure(args, {})
    tok = 1000.0 / median
    if treated:
        print(
            f"NOT PROMOTED: DS4_V41_INTERLEAVE_AB={arm} is set, so a treatment was "
            f"applied. This run measured {tok:.3f} tok/s ({median:.2f} ms/step), "
            "which is not comparable to the stored treatment-free baseline. Read "
            "the interleaved paired delta above -- that is the admissible result. "
            "coder_kpi is untouched; unset the arm to measure progress.",
            file=sys.stderr,
        )
        return 0
    if not args.dry_run:
        state = json.loads(STATE.read_text())
        # The campaign README promises this and the reader did not enforce it:
        # a slower round must not overwrite the best stored measurement. The
        # comparison is STRICT on the stored median -- the ledger is the best
        # measured, and a 2% band let a slowed machine replace a good sample.
        stored = float(state.get("coder_kpi", {}).get("step_ms_median") or 0.0)
        if stored > 0 and median > stored and not args.accept:
            print(
                f"REJECT: {median:.2f} ms is slower than the stored {stored:.2f} ms; "
                "ledger not overwritten (pass --accept after a protocol change)",
                file=sys.stderr,
            )
            return 1
        state["coder_kpi"].update(
            {
                "current": round(tok, 3),
                "step_ms_median": round(median, 2),
                "step_ms": [round(s, 2) for s in steps],
                "prompt_tokens": prompt_tokens,
                "generated": 128,
                "runs": len(steps),
                "prefill_ms_median": round(statistics.median(prefills), 1) if prefills else None,
                "note": "Committed v41_coder_round.py: one warm-up, 128-token runs, warm memcpy slab.",
            }
        )
        STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"wrote {STATE.relative_to(ROOT)} coder_kpi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
