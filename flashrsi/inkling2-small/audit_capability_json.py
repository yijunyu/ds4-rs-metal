#!/usr/bin/env python3
"""Audit a capability result file for rows that are NOT capability evidence.

usage: audit_capability_json.py <result.json> [...]

Why this exists (2026-12-07, round 6): capability_run.py used to score a generation
that never happened as `fail`. The UD-IQ2_XXS arm returned "Error: Compute error." for
all twenty tasks and the summary read `passed=0/20 errors=0`, which a reader would take
as total incapacity. The runner is fixed, but result files written by the old code -- and
by any process that loaded it before the fix, INCLUDING a run still in flight -- carry
the old mis-scoring. This reads a file and says which rows cannot be counted either way.

It never rewrites the file: a result is evidence, and an audit that edits its subject
leaves nothing to re-check.
"""
import json, sys, re

SIGS = ("error: compute error", "compute error", "kiogpucommandbuffererror",
        "kiogpucommandbuffercallbackerror", "ggml_metal", "failed to allocate",
        "unable to load model", "error while handling", "llama_decode")

def audit(path):
    d = json.load(open(path))
    rows = d.get("rows", [])
    bad, zero_tps = [], []
    for r in rows:
        text = (r.get("reply") or "") + " " + (r.get("stderr_tail") or "")
        low = text.lower()
        hit = next((s for s in SIGS if s in low), None)
        if hit and r.get("result") in ("pass", "fail"):
            bad.append((r["id"], r["result"], hit))
        if r.get("result") == "fail" and r.get("tps") == 0.0:
            zero_tps.append(r["id"])
    print(f"{path}")
    print(f"  model   {d.get('model','?').split('/')[-1]}")
    print(f"  summary passed={d.get('passed')} failed={d.get('failed')} "
          f"errors={d.get('errors')} scored={d.get('scored', len(rows))}/{d.get('n_tasks')}")
    if bad:
        print(f"  NOT CAPABILITY EVIDENCE: {len(bad)} row(s) carry an engine-failure "
              f"signature yet are scored pass/fail:")
        for i, res, hit in bad:
            print(f"    {i}: scored {res}, signature {hit!r}")
    if zero_tps:
        print(f"  SUSPECT: {len(zero_tps)} row(s) scored fail at 0.0 tok/s "
              f"(a generation at zero rate did not generate): {', '.join(zero_tps)}")
    if not bad and not zero_tps:
        print("  clean: every row is scored as what it is")
    return 1 if (bad or zero_tps) else 0

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(64)
    rc = 0
    for p in sys.argv[1:]:
        rc |= audit(p)
    sys.exit(rc)
