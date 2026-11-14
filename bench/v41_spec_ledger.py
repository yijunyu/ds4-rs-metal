#!/usr/bin/env python3
"""Emit the v41-flash-decode goal as a canonical tilecov ledger.

WHY THIS SCRIPT EXISTS
----------------------
The campaign's KPI was prose for most of its life, and prose is not a
denominator: it cannot be resolved, it cannot refuse a regression, and it cannot
say which of two coexisting numbers is the real one.  This checkout carried
exactly that defect -- `benchmarks/v41/state.json` holds TWO KPI blocks measured
on DIFFERENT protocols:

  * `kpi`          -- bench/v41_round.py, a 5-token prompt and 16 generated
                      tokens on port 8805.  It is not the campaign protocol.
  * `coder_kpi`    -- bench/v41_coder_round.py, the FROZEN protocol: a pinned
                      1019-token prompt, 128 generated, ctx 262144, three runs,
                      median.  THIS is the campaign KPI (C).

Quoting `kpi` as though it were the target is what made a superseded 7.331
tok/s look live for a day.  So this file reads `coder_kpi` and nothing else, and
it refuses (exit 2) rather than printing a ledger built from the wrong block.

WHAT IS *NOT* A ROW
-------------------
Only two things move C: a kernel getting faster, and the host plumbing between
kernels getting cheaper.  Everything else the campaign has already paid for is
recorded as an exclusion WITH its counterpart, because the skill's rule is that
an exclusion without a counterpart is how a denominator goes soft.

A row is `reachable: false` when no amount of work can move it on this host.
Those land in `open.hardware`, never `open.reachable`, so the block cannot
promise them.  The 24.8 target itself is NOT a row -- it is the reference's
number, and the gap to it is the campaign.

Usage:
    python3 bench/v41_spec_ledger.py                # write + print the ledger
    python3 bench/v41_spec_ledger.py --stdout       # print only, write nothing
    python3 bench/v41_spec_ledger.py --check        # validate, no write
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "benchmarks/v41/state.json"
LEDGER = ROOT / "benchmarks/v41/ledger.json"

# The campaign's frozen protocol, restated here because a ledger that does not
# name its own measurement conditions is the defect this file was written to fix.
# `tilecov round` reads covered/achievable as INTEGERS and truncates floats to 0
# without complaining (exit 0, KPI prints "0/0 NaN") -- feedback F12.  Every
# quantity this campaign measures (tok/s, ms/step) is fractional, so the ledger
# is denominated in millitokens/s.  Scaling rather than rounding is what keeps
# the printed ratio exact: 5228/24800 is 21.08%, identical to 5.228/24.8,
# whereas rounding to 5/25 would silently become 20%.
SCALE = 1000

PROTOCOL = (
    "bench/v41_coder_round.py: prompt 1019 tok, generate 128, ctx 262144, "
    "slots 4, 3 runs, median of step(engine); warm memcpy slab, expert cache 72"
)


def head() -> str:
    """The revision this LEDGER was generated at -- not the tree the numbers
    were measured on.

    These are easy to confuse and the difference matters for provenance: the
    stored KPI was measured on some earlier tree, and every commit between that
    measurement and this generation moves HEAD without touching the number.
    Stamping `revision` with the generation-time HEAD therefore claims the
    numbers were measured on a tree they may never have run on, and
    v41_round_record.py folds this field into the baseline key
    `achievable@revision`, so a wrong revision silently re-keys the baseline and
    withholds deltas that are perfectly valid.

    The revision the NUMBERS were measured at belongs in
    benchmarks/v41/state.json -> coder_kpi.measured_at_revision. This function
    reports only where the file was written.
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def measured_revision() -> str | None:
    """The tree the stored coder_kpi numbers were measured on, or None.

    Read from state.json rather than from git, because git can only say where
    HEAD is now. Returns None when the measurement predates the field, so the
    caller can fall back explicitly instead of inventing provenance.
    """
    if not STATE.exists():
        return None
    try:
        ck = json.loads(STATE.read_text()).get("coder_kpi") or {}
    except (ValueError, OSError):
        return None
    rev = ck.get("measured_at_revision")
    return rev if isinstance(rev, str) and rev else None


def load_coder_kpi() -> dict:
    if not STATE.exists():
        sys.exit(f"no state file: {STATE}")
    state = json.loads(STATE.read_text())
    ck = state.get("coder_kpi")
    if not isinstance(ck, dict):
        sys.exit(
            "state.json has no `coder_kpi` block.  That block, written by "
            "bench/v41_coder_round.py, is the campaign KPI (C); the sibling "
            "`kpi` block is a 16-token diagnostic on a different protocol and "
            "must never be used as the goal's denominator."
        )
    if "current" not in ck or "target" not in ck:
        sys.exit(f"coder_kpi is missing current/target: {sorted(ck)}")
    return ck


def build() -> dict:
    ck = load_coder_kpi()
    covered = float(ck["current"])
    achievable = float(ck["target"])

    covered_i = int(round(covered * SCALE))
    achievable_i = int(round(achievable * SCALE))

    # Superseded baselines are the campaign's own record that a number was
    # withdrawn.  They are exclusions from *history*, each with the counterpart
    # that replaced it -- never silently dropped, or the ledger would show a
    # denominator that improved by forgetting.
    superseded = ck.get("superseded_baselines") or []
    rows: list[dict] = []

    rows.append({
        "key": "C: single-slot warm decode (frozen protocol)",
        "covered": covered_i,
        "achievable": achievable_i,
        "excluded": 0,
        "open": max(0, achievable_i - covered_i),
        "controls": 0,
        "reachable": True,
    })

    # Four-slot concurrency is a separate measured quantity, carried alongside C
    # rather than folded into it: a change can move one and not the other.
    state = json.loads(STATE.read_text())
    cluster = state.get("cluster_kpi") or {}
    c4_tokens = [t for t in (cluster.get("serving_tok_s_incl_prefill") or []) if isinstance(t, (int, float))]
    if not c4_tokens and isinstance(cluster.get("serving_tok_s"), (int, float)):
        c4_tokens = [cluster["serving_tok_s"]]
    if c4_tokens:
        c4 = float(c4_tokens[-1])
        # NOT a second counted row.  `tilecov round` derives the KPI by summing
        # every row's covered/achievable and refuses (exit 2) a ledger whose
        # `kpi` block disagrees with that sum.  C4 is tok/s of a DIFFERENT
        # quantity (four slots, prefill included), so adding it would silently
        # corrupt both the sum and the tool's self-check -- exactly the "two
        # denominators" defect this file exists to kill.  It is carried as a
        # control, reported but never counted.
        rows.append({
            "key": f"C4 (control, not counted): four-slot aggregate incl. prefill = {c4} tok/s",
            "covered": 0,
            "achievable": 0,
            "excluded": 0,
            "open": 0,
            "controls": 1,
            "reachable": False,
            "note": (
                f"Cluster KPI, measured alongside C under the same protocol: "
                f"per-slot median {cluster.get('per_slot_tok_s_median')} tok/s, "
                f"aggregate {cluster.get('aggregate_tok_s_median')} tok/s, "
                f"prefill included {c4} tok/s. Companion measurement, never summed."
            ),
        })

    # Withdrawn baselines: excluded from the denominator WITH their counterpart.
    for i, s in enumerate(superseded):
        prev = s.get("current")
        if not isinstance(prev, (int, float)):
            continue
        rows.append({
            "key": f"superseded baseline {i}: {prev} tok/s ({s.get('superseded_on', '?')})",
            "covered": 0,
            "achievable": 0,
            "excluded": int(round(float(prev) * SCALE)),
            "open": 0,
            "controls": 1,
            "reachable": False,
        })

    # Closed mechanism classes: each is a lever this campaign PULLED and found
    # empty.  They are excluded WITH the evidence that closed them, so nobody
    # re-pulls them and the exclusion is auditable.
    closed = [
        ("dispatch-count reduction", "ef1da57: -242 dispatches, GPU unchanged at 77.6 ms"),
        ("occupancy / threadgroup geometry axis", "round 66.2: 38 families reconciled exactly, no unranked headroom"),
        ("wait-free blending and items", "rejected in rounds 60-63"),
        ("expert cache policy (LFU / ClassLRU)", "round 66.x: no wall gain over the 72-slot baseline"),
        ("fused Q5_K/Q6_K matvec", "grouped_q5_q6: fewer dispatches, no wall gain, reverted"),
        ("expert prefetch", "240.03 ms/step in one run, reverted"),
        ("96-slot expert cache", "cache thrash: a 128-token run did not finish in 10 min"),
        ("merged submit buffers (naive)", "200 ms regression, reverted"),
    ]
    for key, why in closed:
        rows.append({
            "key": f"closed mechanism: {key}",
            "covered": 0,
            "achievable": 0,
            "excluded": 1,
            "open": 0,
            "controls": 1,
            "reachable": False,
            "note": why,
        })

    # Hardware-bound: real, immovable by any edit to this tree.  `reachable:
    # false` is what keeps them out of `open.reachable`.
    rows.append({
        "key": "hardware: host drift 39% within one protocol run",
        "covered": 0,
        "achievable": 0,
        "excluded": 1,
        "open": 0,
        "controls": 1,
        "reachable": False,
        "note": (
            "Absolute wall-clock A/B is not admissible on this host. Counting-based "
            "evidence, and wall-clock only via an interleaved arm inside ONE process "
            "lifetime, are the admissible forms. The interleaved rig is committed at "
            "51fff42 (DS4_V41_INTERLEAVE_AB)."
        ),
    })
    rows.append({
        "key": "hardware: resident llama-server on :8017 (78.2 GiB wired)",
        "covered": 0,
        "achievable": 0,
        "excluded": 1,
        "open": 0,
        "controls": 1,
        "reachable": False,
        "note": "keeps absolute rounds pinned in the 150-177 ms band; only >5% moves are verifiable while it runs",
    })

    return {
        "schema": 1,
        # The revision the NUMBERS were measured on, not the one this file was
        # generated at. The producer must not stamp its own HEAD here: the round
        # writer folds this field into the baseline key `achievable@revision`, so
        # a generation-time HEAD re-keys the baseline on every commit and
        # withholds valid deltas. Fall back to HEAD only when the measurement
        # revision was never recorded.
        "revision": measured_revision() or head(),
        "goal": (
            "Raise served warm decode of DeepSeek-V4.1-Flash on the six-shard "
            "GSQ-RCO Coder IQ2_XXS export to the recorded llama.cpp 24.8 tok/s, "
            "byte-identical, 256K context, four-slot concurrency measured alongside."
        ),
        "protocol": PROTOCOL,
        "kpi": {
            "name": "v4.1-coder-served-decode",
            "covered": covered_i,
            "achievable": achievable_i,
            "unit": "millitokens/s",
        },
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", action="store_true", help="print only, write nothing")
    ap.add_argument("--check", action="store_true", help="validate without writing")
    args = ap.parse_args()

    ledger = build()

    # Self-check the two invariants the tool enforces (exit 2), so a failure here
    # names the cause instead of surfacing as an opaque rejection.
    if ledger["schema"] != 1:
        sys.exit("schema must be 1")
    if not ledger["rows"]:
        sys.exit("a goal with no measurable rows is not a goal")
    reachable_open = sum(r["open"] for r in ledger["rows"] if r.get("reachable"))
    hardware_open = sum(r["open"] for r in ledger["rows"] if not r.get("reachable"))
    assert all(isinstance(r[f], int) for r in ledger["rows"]
               for f in ("covered", "achievable", "excluded", "open")), \
        "tilecov round truncates non-integer row values to 0 (feedback F12)"

    if not args.check and not args.stdout:
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n")

    k = ledger["kpi"]
    print(f"goal       {ledger['goal'][:96]}")
    print(f"protocol   {ledger['protocol']}")
    print(f"KPI        {k['name']}  {k['covered'] / SCALE:g}/{k['achievable'] / SCALE:g} tok/s"
          f"  ({100.0 * k['covered'] / k['achievable']:.1f}%)"
          f"   [ledger units: {k['unit']}]")
    print(f"rows       {len(ledger['rows'])}  "
          f"(open.reachable {reachable_open:.3f}, open.hardware {hardware_open:.1f})")
    print(f"revision   {ledger['revision']}")
    print(f"next       name a treatment arm from the round-66.4 kernel map, "
          f"confirm it bound, then read its interleaved paired delta")
    if not args.check and not args.stdout:
        print(f"wrote      {LEDGER.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
