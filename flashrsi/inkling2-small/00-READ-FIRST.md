# READ FIRST -- this campaign is STOPPED. `crsi go` will still say READY.

**CLOSED 2026-12-09, by operator decision — `flashrsi/loops.json` now records the corrected
reason. No new round was recorded. See the closing note at the end of this file.**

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

### CORRECTION, 2026-12-08: the clause this stop cites is REFUTED -- the model loads AND generates here

**Inkling-2-Small UD-IQ2_XXS runs on this machine.** Measured with the reference loader, no
offloaded layers, the file mapped and no option that allocates the experts: **exit code 0**,
the prompt completed, and the loader's own report of **0.1 tok/s prompt, 0.2 tok/s
generation**. Memory stayed healthy for the whole sixteen-minute load and 91.6 GB of resident
size: **wired flat at 2.3 GB, swap growth zero, reclaimable headroom never below 51 GB.**

All three measurements behind the paragraph above **put the weights in memory**. The
configuration that does not -- mapped pages, which are file-backed and **evictable** -- was
never tried. That is how a model larger than memory runs slowly rather than not at all.

**So the stop still stands, but NOT on the clause it cites.** The speed arithmetic holds and is
now measured by the declared instrument rather than a proxy: **0.2 tok/s against a 6.49
target is 32x short**, and the campaign's corrected complete-engine ceiling of 0.15-0.17 is
independently confirmed by this different engine with a different cache mechanism. What is
**no longer true** is "unloadable on this host".

**What that opens:** the capability question is answerable HERE, with no transfer and no
finished engine -- a 200-token answer takes ~17 min and a 20-task set ~5.6 h, one overnight
run. Read Addendum 8 of CLOSING-ANSWER.md before deciding.

Caveats on the record: 0.2 is a best case over a dozen tokens on the warmest cache, the
loader rounds to one decimal, and a trivial prompt says nothing yet about answering well.
Round 4's "14 MB of pages free" may be the same misread this correction rests on -- macOS's
free-page count does not measure pressure; `inactive` plus `purgeable`, with wired and swap
growth, does -- though round 4's configuration genuinely allocated.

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

---

# CORRECTION, 2026-12-07 22:20Z -- three numbers used all day were wrong

Measured from the **tensor table** of all five shards (1,092 tensors, headers only), by
`flashrsi/inkling2-stream/gguf_inventory.py` in the private tree. The accounting is
self-checking: the per-dtype byte sum is **190.6 GB, equal to the byte-verified file
total**, so nothing is unaccounted for.

| used all day | MEASURED | source of the error |
|---|---|---|
| experts **151 GB** | **184.7 GB** | derived from an assumed 8.2 MB per expert |
| non-expert **39.6 GB** | **5.8 GB** | the residue of that wrong expert figure |
| active per token **3.15 GB** | **≈3.66 GB** | same assumption, propagated |
| per expert **8.2 MB** | **9.54 MB** (blk.0; varies by layer, four dtypes) | never measured until now |

The expert tensors are `ffn_down_exps` (IQ3_XXS at blk.0) and **`ffn_gate_up_exps`**, which
is **fused** -- gate and up in one tensor, `ne = [4608, 4608, 384]` -- so there are 2
expert tensors per block and 96 in all, not 3 and 144. Expert dtypes across the model:
**IQ2_S, IQ2_XXS, IQ3_XXS, IQ4_XS**, a mixed UD quant.

**What this does NOT change.** The model is 190,584,243,104 bytes, byte-verified, against
128 GB; that figure was always measured and is untouched. Every conclusion that rests on
it stands: the first-command-buffer out-of-memory, the host allocation on the CPU path, the
sum over every `--n-cpu-moe` split, and the stop condition.

**Where it makes the case sharper.** Round 5's derivation wrote the split as
`N x 3.15 + (48-N) x 3.15 + 39.6`. The sum was right by construction but the parts were
wrong, and the corrected parts are more decisive, not less: **the experts ALONE are
184.7 GB**, so no placement of them fits a 128 GB machine, and the GPU-side remainder is
5.8 GB rather than 39.6 GB -- which means the failure was never about the non-expert
weights crowding the device.

**Historical files are deliberately NOT rewritten.** `predictions/round*.md` and the
`sim.json` entries record what was predicted and believed when each round ran; correcting
them in place would misrepresent the record. This correction is appended where it is read
forward from.

## Reconciliation, 2026-12-07 22:15Z -- two sessions measured this independently and agree except on one figure

Round 12's session parsed the same tensor table separately (see `predictions/round11.md`)
and **confirms** the correction above on the two numbers that matter most: experts
**184,732,876,800 B = 184.73 GB**, non-expert **5,839,318,272 B = 5.84 GB**. Two
independent parsers, same answer.

**The per-token figure differs: 3.66 GB above, 3.849 GB measured per block.** The cause is
visible once the blocks are grouped by their dtype pair, and it is the familiar one -- one
sample standing for the class:

| blocks | gate_up | down | per expert | top-8 per block |
|---|---|---|---|---|
| **0-39** (40 blocks) | IQ2_XXS | IQ3_XXS | 9,538,560 B (9.54 MB) | 76,308,480 B |
| **40-47** (8 blocks) | IQ2_S | IQ4_XS | 12,441,600 B (12.44 MB) | 99,532,800 B |

`48 x 8 x 9,538,560` = 3.6628 GB, which is block 0's expert size applied to all 48 blocks.
Summing each block with **its own** dtype gives `40 x 76,308,480 + 8 x 99,532,800` =
**3,848,601,600 B = 3.8486 GB**, 5.07% higher. The last 8 blocks carry the heavier quant,
which is exactly the layer variation the correction above noted but did not then carry into
the per-token sum.

**Use 3.849 GB** for anything that multiplies by the token rate. It is what round 12's
bandwidth arithmetic uses, and at 0.2223 GB/s off this drive the difference is 5% on a
42x shortfall -- so it changes no conclusion, only the figure.

Both parsers reconcile to each shard's data section exactly: 190,572,195,072 B of tensor
bytes against 190,572,219,648 B of data sections, the 24,576 B difference being 32-byte
alignment over 1,092 tensors.

---

# CLOSED 2026-12-09 -- the registry now records why

Operator decision, 2026-12-09: close the campaign on the corrected record rather than on the stop
flag. `flashrsi/loops.json` now says `active: false`, `closed: "2026-12-09"`, with the reason in
`closed_reason`, and `spec.json`'s `stop_condition_met` carries a `closed_2026_12_09` block. The
opening line above ("`active: true` ... deliberately left alone") and the paragraph justifying the
stop are left verbatim, because this record appends and does not rewrite.

**What the close rests on.** The stop the tool reported rests on a typo -- round 9013 sits at stored
position 47 of 89, between rounds 46 and 47, so the numeric sort makes a mid-campaign round the
comparison partner for round 87; on the stored sequence the last two rounds do not meet the second
clause (round 86: 4 realised, 0 unrealised; round 87: 3 and 1). The clause the stop was declared on
was refuted on 2026-12-08: the model loads and generates here under mapped pages. See
[STOP-RESTS-ON-A-TYPO.md](STOP-RESTS-ON-A-TYPO.md).

**The KPI is answered, not met.** Single-stream decode against 6.49: **7.93** tok/s at depth 0 on
llama-bench, **6.51** a tie at 1024, **5.98** at 4096, **5.42** at 8192. On the matched instrument
(`llama-cli`, sampling plus detokenisation) **7.07 +/- 0.49** on a nearly empty context and
**4.18 +/- 0.69** on a realistic prompt, whose ceiling of 4.9 is **24.5% below target**. The host
axis cannot be closed: 6.49 was measured on m1u, and the model does not fit there. The capability
axis was closed by operator decision on 2026-12-08 (Inkling-2-Mini, 19/20 at 24.4 tok/s). See
[CLOSING-ANSWER.md](CLOSING-ANSWER.md).

**No new round was recorded.** A further round would have needed a question this build can measure,
and the exact matched crossover is excluded by the instrument: no tokenizer, no server, and
`llama-cli` can neither set nor report a token depth.
