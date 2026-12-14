# Round 44 - give the decode its own per-kernel table

Written 2026-12-14, before the code change and before the reader.

Three rounds of kernel work have left the served step in a **1.90-2.04 s band**:
round 40 1,902.02 ms, round 41 1,976.94, round 43 1,911.26 and 2,035.76. Two of
those rounds changed the expert path (round 42's eight-way row split, round 43's
no-copy prefill) and neither moved the warm number, and the reason is on record:
the only per-kernel table this campaign ever took (round 41) is
**process-cumulative**, so each row mixes ~887 s of prefill with ~220 s of
decode. The table answered "which dispatches exist", not "which dispatches the
warm step sits in".

Round 43's decode lines locate the step to the GPU and nowhere finer: 212.2 and
229.5 s of command-buffer wait over 128 tokens (1.66-1.79 s/token) at 100%
expert-cache hits, with 0.25 s of host work per token and 2,340 kernels behind
1,236 command buffers. One of those rows is the 2 s.

## The change

- `INKLING_SITE_STATS=decode` is a new mode: the table is cleared **after
  prefill** (`reset_sites()` on the runner, `reset_runner_sites()` on the
  session), so the table printed at the end of a request covers that request's
  128-token decode only.
- Each row also prints its **per-token** share (buffers/token, s/token) beside
  the per-command-buffer cost, so a row can be read against a 1.9 s token
  without mental division.
- The mode is opt-in and changes no arithmetic; `=1` keeps the cumulative table.

## Predictions, with the witness that decides each

P1. **The decode table totals 1.5-2.2 s/token** (192-282 s for a request) and at
     most three rows carry >=60% of it.

P2. **The heaviest row is a dense matvec** - `q6_matvec`, `q8_matvec` or
     `router_matvec_f32` - at >=0.4 s/token, and `expert_encoder` (the
     per-token-layer expert dispatch) is 0.25-0.45 s/token, which is round 41's
     149.4 s per run divided by 128.

P3. **The reset takes**: the expert encoder row shows 6,144 buffers (48/token x
     128) rather than 6,192, and no row reports a prefill-sized per-buffer cost
     (none above 50 ms per command buffer).

P4. **The instrument does not perturb the KPI**: the three steps stay in
     1.80-2.15 s, so the table is rankable against round 43's 1,911-2,036 ms.

## Falsifiers

- F1: the table totals more than 600 s for a 128-token request - the reset did
  not take and the table still contains the prefill.
- F2: no row reaches 25% - the 2 s is spread over eight or more similar rows,
  and the lever is the 1,236 command buffers rather than any kernel.
- F3: the expert encoder still shows 6,192 buffers - the reset failed silently.
- F4: a step outside 1.80-2.15 s - the site map perturbs the path and its
  ranking cannot be used for the next round's choice.

## What this round does not claim

Not a KPI movement. It is the attribution the last two kernel rounds lacked,
and the round that follows it spends its edit on exactly one row of this table.
