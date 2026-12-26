# Neutrino-2 on m1u — measured 2026-12-26

FermionResearch/Neutrino-2, a 4.84 GB compression of Inkling-2-Mini, measured on
m1u (M1 Ultra, 128 GB, macOS 26.6.2) at the operator's instruction, in an
isolated venv that was deleted afterwards. Host load 3.20 before, 4.66 after;
largest other tenant 1.0 GB.

## The comparison this farm already owned

Its parent **Inkling-2-Mini scored 19/20 on `capability_set_v1.json` at a decode
median of 24.4 tok/s** (n=20, range 20.4-24.9) on this host on 2026-12-08.
Neutrino-2 was scored on the **same 20 tasks with the same checkers**:
`run_capability_fermion.py` imports `capability_run.py`'s extractor,
engine-failure screen and regex checkers unchanged and only replaces the
transport. Decode settings match: temperature 0, seed 1.

| | Inkling-2-Mini | Neutrino-2 |
|---|---|---|
| capability set | **19 / 20** | **20 / 20**, twice |
| nondeterministic tasks | — | **0** |
| weights | 19.53 GB (official release, per the card) | **4.84 GB** |
| decode, 2.3k ctx, decode-only | — | **32.3, 32.4, 32.4 tok/s** |
| decode median, short prompts | **24.4 tok/s** (decode-only) | 44.56 tok/s (n/wall, see caveat) |

**Neutrino-2 scores one task better than the model it compresses, at about a
quarter of the size, and is faster on this host.**

## What was measured

- `fermion bench neutrino-2`, three runs: prefill 2,287 tokens at 439-477 tok/s;
  **decode 32.3 / 32.4 / 32.4 tok/s**, spread 0.1 over three runs.
- Speculative head on against off, one pair: **29.6 against 27.9 tok/s, +6%**.
- Capability set twice through `fermion serve` on port 8137: **20/20 and 20/20**,
  0 errors, every `finish_reason` "stop", 2,905 completion tokens in run 1.
  Per-task n/wall median 44.56, mean 43.52, range 31.84-56.60.

## Caveats, each of which weakens a number above

1. **The capability-run tok/s is not comparable to Mini's 24.4.** Mine is
   `completion_tokens / wall`, which includes prefill; Mini's came from
   llama-server's `predicted_per_second`, which excludes it. Mine is therefore
   an UNDERSTATEMENT. The comparable figure is the bench's **32.4 at a 2,287-token
   context**, against Mini's 24.4 at the capability set's short prompts — and
   decode slows as context grows, so **+33% is a floor, not the effect**.
2. **The transport is not identical.** `fermion serve` caches a 1,220-token
   "Agent prefix" (107.5 MB) that the llama-server path Mini was scored on did
   not send. Neutrino-2 answered with a system prefix; Mini answered without one.
3. **`fermion bench --prompt` is ignored** — the prompt is fixed at 2,287 tokens
   whatever is passed. The three identical prefill counts above are that, not
   stability of a prompt I chose.
4. One pair only for the speculative-head arms. Not a measured effect, an
   observation.

## Against the card's own claims

| card | here |
|---|---|
| 102.1 tok/s, fanless 16 GB M5 MacBook Air, spec head | **32.4 tok/s** on M1 Ultra — **3.2x lower** |
| spec head 102.1 against 44.4 without, i.e. +130% | **+6%** (29.6 against 27.9) |
| "Apple silicon on macOS 26 or later" | `fermion doctor` says "needs 15 or later" — the card is stricter than the runtime |

The M5 figures are current-generation silicon and were never claimed for M1, so
the 3.2x is not a contradiction. **The speculative head's +6% against a claimed
+130% is the gap worth noting**, and it is one pair, so it is an observation.

`fermion doctor` passed every check on this machine, including
`libfermion_n2.dylib` and `fermion_n2.metallib` (Metal 4) with sha256 verified.
The runtime installs torch 2.16 and transformers 5.27 but inference runs through
the Metal library.

## Cleanup

The venv, the 4.84 GB weights, the 131 MB draft head and the prefix-cache
snapshots were all under the scratchpad and were deleted after the run. Nothing
was installed into the user's environment and nothing was left listening.
