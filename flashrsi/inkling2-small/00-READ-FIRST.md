# READ FIRST -- this campaign is STOPPED. `crsi go` will still say READY.

**Do not take another round toward this KPI before reading
[CLOSING-ANSWER.md](CLOSING-ANSWER.md).**

## Why this file exists

`crsi go` prints `READY -- take a round` for this campaign and will keep doing so. The
stop is recorded in `spec.json` under `stop_condition_met`, and the tool does not read it.
That is the same defect already recorded in `flashrsi/meta.jsonl` as `claim_tally_inert`:
**the mechanism that decides what to try next cannot see what this campaign established.**
Without this file the next session follows `READY` and spends a day re-deriving a closed
result.

## The stop, in one paragraph

The registered stop rule has three clauses and the third is met: *"the model proves
unloadable on this host for a reason not fixable here"*. Inkling-2-Small UD-IQ2_XXS is
190.6 GB of weights on a 128 GB unified-memory host. Full GPU fails at the **first**
Metal command buffer; full CPU **allocates** rather than streams and climbed to 79.4 GB on
the way to 151 GB; every `--n-cpu-moe` split still sums to 190.6 GB on one shared memory;
and UD-IQ1_S at 171.7 GB is closed by the same arithmetic. DeepSeek-V4.1-Flash, the other
side of the comparison, is **233.0 GB or 365.7 GB** on this machine, so it does not run
here either.

## What is still open, and what is NOT a next round

- **`active: true` in `flashrsi/loops.json` was deliberately left alone.** Another session
  was working this campaign at the time (it recorded rounds and ran four arms), and
  flipping a shared registry field under it is not this session's call. Flipping it
  belongs to the operator or to whoever is last out.
- The **DeepSeek-V4.1-Flash capability arm never ran**, so no "as capable as" statement
  exists in either direction. It cannot be run here: see above.
- The two ways to make the original judgement checkable are **priced** in
  CLOSING-ANSWER.md, and **round 10 re-priced one of them by an order of magnitude**: the
  2 TB host (910c) does have internet egress -- the earlier "no egress" came from a single
  blocked endpoint -- and pulls from ModelScope at a measured **4.93 MB/s on 8 streams**,
  so the transfer is about **one day** for both models and **11.9 hours** for
  Inkling-2-Small alone, not 9.9 days. Path (1), `inkling2` in the streaming engine, is
  still a ~5,000-6,000 line model path by the GLM-5 precedent. **So the recommendation
  inverts: path (2) is now the cheaper one** -- marginally against its own declared
  threshold, and with DeepSeek-V4.1-Flash's presence on a domestic mirror still
  UNCONFIRMED. **Choosing between them is the operator's decision, not a round**, and it
  spends someone else's shared box.

## The charter gate this repository mandates was absent, and it fails

`CLAUDE.md` requires `scripts/check_loop_surfaces.py` before every loop iteration and
landing. **That script does not exist in this repository.** It lives in `convergence-wt`
and in several `crsi-*` worktrees, while the charter it governs -- `flashrsi/loops.json`
-- is here. So the gate was unavailable for every landing this campaign made today.

It accepts `--registry` and `--repo`, so it was always runnable from elsewhere and simply
never run. Run that way it **fails, rc=1**:

```
WORKTREE  /Users/yijun/ds4-rs-metal
          v41-cache <-> inkling2-small (no lease declared)
```

Its own rule is one loop per worktree, because two loops in one tree "conflict by stepping
on each other's uncommitted changes" rather than in git. **That failure class materialised
today**: two sessions wrote `runs/mini_cap_r6.json`, and one arm's twenty-row artifact was
overwritten by the other's two-row snapshot, leaving that arm's numbers with no surviving
evidence. The gate would have predicted it.

**Not fixed here.** The registry is shared and editing another lane's charter is not one
session's call. The fix is to declare a lease on the shared worktree, or to give one of
the two loops a worktree of its own.

### The fix has a working precedent in the same codebase

`convergence-wt`'s own registry has the SAME shape of overlap -- three lanes naming one
worktree -- and the gate passes there, **rc=0**, because each overlap is marked `LEASED`
with text saying who holds it and what they touch: *"only one runs a loop at a time ...
commits by explicit path, and leaves benchmarks/tilecov/feedback.db alone because it is
the tilecov loop's."* So the mechanism works and is used correctly elsewhere; this
registry is simply missing the declaration.

That lease text also records a prior instance of this exact failure: *"the check had been
silent about tilers because the charter pointed at ~/ascend-rs-priv, not because there was
no overlap."* **The gate has been silent for the wrong reason before.** Here it was silent
because the script is not in the repository at all.

## Where these records live -- do not push this repository

This working copy's `origin` is **`https://github.com/yijunyu/ds4-rs-metal.git`, the
public repo.** The campaign's commits are on branch **`v41-flash`**, which has no remote
counterpart; `git branch -r --contains HEAD` returns nothing, and `origin/main` carries
435 files and **zero** under `flashrsi/`. **Nothing has leaked.**

But these records carry host names, author-absolute paths and process vocabulary, so one
`git push` -- `--all`, or this branch by name -- would publish them. CLAUDE.md's hygiene
rule is scoped to `crates/ds4_engine|ds4_metal|ds4_server`, which are copied verbatim into
this same public repo; **`flashrsi/` is not covered by it, so nothing here would warn
you.** Commit freely; push nothing without the owner saying so.
