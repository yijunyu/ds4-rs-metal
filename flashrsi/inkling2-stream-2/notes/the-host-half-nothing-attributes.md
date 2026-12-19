# Half of a token is host work, and the decode line could not say so

2026-12-19, written from round 67's own log while the device window is
refused. No new measurement: this is arithmetic on
`/tmp/ds4-inkling2-stream.log` and on `crates/ds4_server/src/gen.rs`.

## The defect in the instrument, found by using it

The decode stat line mixes two scopes without saying which is which:

* **per request** - `cmds - dc0`, `kernels - dk0`, `secs - ds0`, and the
  `t_step` total;
* **lifetime** - `host weight uploads`, `activations`, `readback`, and (as
  round 68 first wrote them) the status-read and fault counts.

Reading a token's budget off one line therefore over-accounts, and did: the
activation seconds printed after a decode carry the **prefill's** 1,580,242
calls, and a first pass at round 64's fast run summed 129.1 s of
command-buffer wait and 80.3 s of activations into a 158.2 s decode - 209 s
inside 158 s. The error was the instrument's scope, not the engine's.

Fixed: the decode line now offsets the host counters and the round-68
instrument counters at request start, like the dispatch counters, and the
wall figure is labelled `s decode wall, this request` rather than the
`s/token` it never was.

## What round 67's run 1 says once the scopes are separated

Per-request figures only, 128 tokens, run 1 of round 67 (cold, p50 4,992 ms):

| | per token | share |
|---|---|---|
| decode wall (`t_step`/128) | 4.993 s | 100% |
| command-buffer wait | 2.349 s | 47.0% |
| everything else, host side | 2.644 s | 53.0% |

877 command buffers a token carry the 47%. The other 53% is host: activation
uploads, readbacks, and the Rust float work between dispatches - and of that,
the only parts any counter names are activations and readback.

## What that does to the lever rounds 62-68 are pulling

The command-buffer lever is 96 of 877 buffers = **10.9% of the GPU-wait half
= 5.1% of a token**, if the saved buffers were free, which they are not.

Against the resolution floor this campaign just wrote down
(`verdicts-need-se-t-n-or-they-are-inconclusive.md`: 16.6% at 1 sigma on a
round-to-round difference, 32.5% at 95%), **5.1% is unmeasurable on this
instrument.** Not small - invisible. Round 67's P4 said this for one round;
the budget above says it for the whole lever class.

## The caveat that keeps this from being a conclusion

These shares are read at the **cold** setting, 4.993 s a token. Round 65's
fast state is 1.136 s a token - 4.4x faster - and a share measured at one
load does not carry to another: a ratio cancels constant factors, not
load-dependent ones. The page-cache-bound part of the host half will shrink
at the fast setting; the Rust float work will not. **The split must be
re-read at the fast setting before any lever is chosen on it**, and the
corrected stat line is what makes that a one-line read instead of an
arithmetic exercise.

## Round 69, if round 68's window opens and the fault is named

Attribute the host half. 53% of a token has two named counters covering
roughly a fifth of it; nothing names the rest. A per-phase host timer, the
same shape as `site_stats` for GPU waits, is the only way to find a lever
above 16.6% - and the only lever class large enough to matter is the one
nothing currently measures.
