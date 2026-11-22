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
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "benchmarks/v41/state.json"
CAMPAIGN = ROOT / "flashrsi" / "campaign.json"


def live_state_path() -> Path:
    """Where this campaign's LIVE state lives on THIS host.

    `next_action`, `interrupt` and `pause_*` describe the machine the round ran
    on -- a process holding 70.6 GB, a window that was slow at 17:41. Committed,
    they are one host's fact read as another's. The path comes from the charter
    (`flashrsi/loops.json`, field `state`) so a host can point it anywhere; the
    default is under `$HOME/.local/state`.
    """
    import os

    try:
        loops = json.loads((ROOT / "flashrsi" / "loops.json").read_text())["loops"]
    except (OSError, KeyError, json.JSONDecodeError):
        loops = []
    for c in loops:
        if c.get("campaign") == "v41-flash-decode" and c.get("state"):
            return Path(os.path.expanduser(c["state"]))
    return Path(os.path.expanduser("~/.local/state/flashrsi/v41-flash-decode.json"))


def feedback_open() -> tuple[int, int] | None:
    """(open, filed) from the feedback ledger, or None when it cannot be read.

    The count is parsed from the tool's own trailer -- `N open of M filed` --
    rather than by counting `open ` prefixes. The prefix count is right only
    while the list is unfiltered; it silently becomes the number of SHOWN open
    rows if the tool ever gains a filter, and it cannot report `filed`, which is
    the denominator that says whether the queue is shrinking because reports are
    being resolved or because nobody is filing. The trailer is the tool's
    published contract, so it is what this reads.
    """
    try:
        out = subprocess.run(
            ["tilecov", "feedback", "--list"], cwd=ROOT, capture_output=True, text=True
        )
    except FileNotFoundError:
        return None
    if out.returncode != 0:
        return None
    m = re.search(r"(\d+) open of (\d+) filed", out.stdout)
    if m:
        return int(m.group(1)), int(m.group(2))
    return sum(1 for line in out.stdout.splitlines() if line.startswith("open ")), 0


def proto_line(state: dict) -> str:
    """Name the SECOND, differently-measured KPI block in the same ledger.

    `benchmarks/v41/state.json` carries two KPI blocks that are easy to
    conflate and are NOT interchangeable: `kpi` is written by
    `bench/v41_round.py` (5-token prompt, 16 generated, probe port 8805) and
    `coder_kpi` by `bench/v41_coder_round.py` (the campaign's pinned 1019+128 at
    256K). Only `coder_kpi` carries an `--accept` flag, so a reader who does not
    know which block a decision belongs to cannot tell a protocol break from a
    regression. Print both, labelled.
    """
    k = state.get("kpi") or {}
    if not k:
        return "UNMEASURED (bench/v41_round.py)"
    cur, base = k.get("current"), k.get("baseline")
    return (
        f"{k.get('name')} {cur}/{k.get('target')} {k.get('unit')} "
        f"(5-token prompt / 16 generated, probe 8805; baseline {base})"
    )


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
        loop = json.loads(live_state_path().read_text()).get("loop") or {}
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
    # `progress` in a history row is PROSE in most rounds -- only 63.0-63.5 carry
    # a number -- so filtering for numerics walks backwards and reports the delta
    # from a round fourteen iterations old as though it were the last one. Name
    # the round the delta came from, and when the last round has no numeric
    # progress say so instead of printing an ancient number as if it were fresh.
    # A numeric delta is only meaningful between two rounds measured on the SAME
    # baseline.  Round 66.1 rebaselined the campaign (the stored 7.331 tok/s was
    # withdrawn as not reproducible; 5.228 replaced it), which moved the ratio
    # from 0.34 to 0.2108 without a single token of progress being lost.  Naively
    # differencing the last two numerics would report that as -0.129 -- a 38%
    # "regression" that never happened.  So a round may declare the baseline it
    # was measured on, and a delta is only computed within one baseline.
    numbered = [
        (h.get("iteration"), h["progress"], h.get("baseline"))
        for h in history
        if isinstance(h.get("progress"), (int, float))
    ]
    delta = delta_from = None
    delta_withheld = None
    if len(numbered) >= 2:
        cur, prev = numbered[-1], numbered[-2]
        # Legacy entries predate the `baseline` field entirely.  Treat an
        # undeclared baseline as its own distinct baseline rather than as
        # "compatible", so a numeric round on the CURRENT baseline is never
        # differenced against the withdrawn 7.331 series -- which is exactly the
        # -0.129 phantom regression this guard exists to suppress.
        if cur[2] != prev[2]:
            delta_withheld = (prev[2] or "undeclared baseline", cur[2] or "undeclared baseline")
        else:
            delta = cur[1] - prev[1]
            delta_from = cur[0]
    last_iter = history[-1].get("iteration") if history else None
    delta_stale = delta is not None and last_iter is not None and delta_from != last_iter

    block = {
        "goal": campaign["declared_goal"],
        "kpi": f"single-slot warm decode  {current:.3f}/{target:.3f} tok/s",
        "progress": round(progress, 4),
        "delta": None if delta is None else round(delta, 4),
        "delta_from_iteration": delta_from,
        "delta_is_stale": delta_stale,
        "delta_withheld_baselines": delta_withheld,
        "protocol_kpi": proto_line(state),
        "step_ms": state.get("coder_kpi", {}).get("step_ms_median"),
        "gate": gate,
        "four_slot": four_slot_line(c4),
        "open": len(mechanisms),
        "next": next_action,
        "feedback_open": open_fb[0] if open_fb else None,
        "feedback_filed": open_fb[1] if open_fb else None,
    }
    if "--json" in sys.argv:
        print(json.dumps(block))
        return 0
    print(f"goal      {block['goal']}")
    print(f"KPI       {block['kpi']}  ({block['step_ms']} ms/step)")
    if block.get("delta_withheld_baselines"):
        a, b = block["delta_withheld_baselines"]
        d = (f"  [no delta: rebaselined {a} -> {b}; "
             f"the ratio moved without progress changing]")
    elif block["delta_is_stale"]:
        d = f"  [last numeric delta is from round {block['delta_from_iteration']}; later rounds recorded progress as prose]"
    elif block["delta"] is None:
        d = ""
    else:
        d = f"  [{block['delta']:+.3f} vs round {block['delta_from_iteration']}]"
    print(f"progress  {block['progress']:.3f}{d}")
    print(f"protocol  {block['protocol_kpi']}")
    print(f"gate      {block['gate']}")
    print(f"four-slot {block['four_slot']}")
    print(f"open      {block['open']} mechanisms, next: {block['next']}")
    if open_fb is not None:
        print(f"feedback  {open_fb[0]} open of {open_fb[1]} filed instrument report(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
