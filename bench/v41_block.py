#!/usr/bin/env python3
"""Print the campaign block from the ledger and the campaign config.

Every number here is READ, never remembered: `current` and `step_ms` come from
`benchmarks/v41/state.json`, targets and the next mechanism from
`flashrsi/campaign.json`, and the open-instrument count from the feedback
queue. The loop prints this before and after each iteration; an unchanged
ratio is still a result.

  python3 bench/v41_block.py
  python3 bench/v41_block.py --json
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "benchmarks/v41/state.json"
CAMPAIGN = ROOT / "flashrsi" / "campaign.json"


def feedback_open() -> int | None:
    try:
        out = subprocess.run(
            ["tilecov", "feedback", "--list"], cwd=ROOT, capture_output=True, text=True
        )
    except FileNotFoundError:
        return None
    if out.returncode != 0:
        return None
    return sum(1 for line in out.stdout.splitlines() if line.startswith("open "))


def four_slot_line(c4: dict) -> str:
    if not c4:
        return "UNMEASURED (bench/v41_slots.py)"
    v = c4.get("serving_tok_s", c4.get("serving_tok_s_incl_prefill"))
    if isinstance(v, list):
        v = v[0] if v else None
    tag = " (prefix reuse on)" if c4.get("prefix_cache") else ""
    return f"{v}/17.5 tok/s end-to-end{tag}"


def main() -> int:
    campaign = json.loads(CAMPAIGN.read_text())
    state = json.loads(STATE.read_text())
    kpis = campaign["kpis"]

    current = state.get("coder_kpi", {}).get("current")
    declared = state.get("coder_kpi", {}).get("target")
    if current is None or declared is None:
        print("UNRESOLVED: benchmarks/v41/state.json has no coder_kpi current/target")
        return 2
    target = kpis["C"]["target"]
    if abs(target - declared) > 1e-9:
        print(
            f"REFUSED: campaign target {target} != ledger target {declared}; "
            "the ledger and the contract disagree"
        )
        return 2
    progress = current / target if target else 0.0

    c4 = state.get("cluster_kpi") or {}
    g = kpis["G"]
    gate = f"byte-identical {g['current']}/{g['target']}"
    open_fb = feedback_open()
    mechanisms = campaign.get("open_mechanisms") or []
    loop = {}
    try:
        loop = json.loads((ROOT / "flashrsi/STATE.json").read_text()).get("loop") or {}
    except (OSError, json.JSONDecodeError):
        pass
    next_action = loop.get("next_action") or (mechanisms[0] if mechanisms else "none")

    history = []
    try:
        history = [
            json.loads(line)
            for line in (ROOT / "flashrsi/history.jsonl").read_text().splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        pass
    deltas = [h.get("progress") for h in history if isinstance(h.get("progress"), (int, float))]
    delta = (deltas[-1] - deltas[-2]) if len(deltas) >= 2 else None

    block = {
        "goal": campaign["declared_goal"],
        "kpi": f"single-slot warm decode  {current:.3f}/{target:.3f} tok/s",
        "progress": round(progress, 4),
        "delta": None if delta is None else round(delta, 4),
        "step_ms": state.get("coder_kpi", {}).get("step_ms_median"),
        "gate": gate,
        "four_slot": four_slot_line(c4),
        "open": len(mechanisms),
        "next": next_action,
        "feedback_open": open_fb,
    }
    if "--json" in sys.argv:
        print(json.dumps(block))
        return 0
    print(f"goal      {block['goal']}")
    print(f"KPI       {block['kpi']}  ({block['step_ms']} ms/step)")
    d = "" if block["delta"] is None else f"  [{block['delta']:+.3f} vs previous iteration]"
    print(f"progress  {block['progress']:.3f}{d}")
    print(f"gate      {block['gate']}")
    print(f"four-slot {block['four_slot']}")
    print(f"open      {block['open']} mechanisms, next: {block['next']}")
    if open_fb is not None:
        print(f"feedback  {open_fb} open instrument report(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
