# Round 10 -- prediction, written before any measurement

**This round does NOT target the registered KPI.** The campaign is stopped (see
`00-READ-FIRST.md`); the KPI is unmeasurable on this host and is kept as registered. What
is open is the operator's choice between the two paths priced in `CLOSING-ANSWER.md`, and
that document names its own reopening condition:

> "Unless the link is far better than its measured bound, or someone moves the drives
> physically, implementing `inkling2` in the streaming `ds4_metal` engine is the only
> practical path."

So the metric this round moves is `path2_cost_days`: the measured cost of making the
judgement checkable on 910c (aarch64, 320 cores, **2010 GB RAM**, 732 GB free on /data),
which is the only reachable host with enough memory for either model.

**Recorded value: 9.9 days.** 423.6 GB (Small 190.6 + DS4 233.0) pushed from here at a
measured 0.50 MB/s.

## Why that number is suspect, and it is my own reasoning that is suspect

The 9.9 days assumes the weights must be **pushed from this machine**. That assumption
rests on one line of evidence: `urlopen("https://huggingface.co")` on 910c returned
`[Errno 101] Network is unreachable`, recorded as "910c has **no internet egress**".

**One endpoint was tested and the conclusion was universal.** 101.245.68.6 is a Chinese
public address, and huggingface.co is specifically unreachable from most of that network
while domestic mirrors are not. This is the same error this campaign has already caught
twice -- a `find` that missed a directory and then asserted "the only Mini GGUF on the
host"; a directory NAME read as its contents. A negative from one probe is not a property
of the host.

## Arm A -- does 910c have egress to a mirror? (the arm that can flip the recommendation)

**Claim: at least one domestic endpoint answers from 910c.** Specifically one of
`modelscope.cn`, `hf-mirror.com`, `pypi.tuna.tsinghua.edu.cn` returns an HTTP status.

- **Basis.** A 320-core CANN box is provisioned to be maintained: `pip`, `yum`/`apt` and
  CANN packages come from somewhere. A box with literally zero egress cannot be kept
  current, and the standard arrangement on that network is a domestic mirror plus a block
  (or just no route) to huggingface.co.
- **Falsifier, registered now.** If DNS resolves nothing and every TCP connect fails on
  all three endpoints, then "no egress" generalises, is confirmed rather than assumed, and
  the 9.9 days stands as the price of path (2).
- **What realisation changes.** Both models exist as GGUF on ModelScope. If 910c can fetch
  them, the 423.6 GB never crosses this machine's uplink, and `path2_cost_days` is set by
  910c's OWN download rate, not by 0.50 MB/s. At a datacentre-ordinary 50 MB/s that is
  **2.4 hours**, and path (2) -- today recommended against as a 9.9-day transfer -- becomes
  cheaper than path (1)'s 5,000-6,000 line engine path by three orders of magnitude.
  **That would invert the recommendation this campaign is about to hand the operator**,
  which is why it is worth a round even though the campaign is stopped.

**Predicted:** `path2_cost_days` **down** from 9.9. Band **[0.05, 2.0]** days if Arm A
realises (0.05 d = 1.2 h at 100 MB/s; 2.0 d = 2.5 MB/s, a throttled mirror).

## Arm B -- only if Arm A fails: is 0.50 MB/s the uplink, or one stream?

**Claim: 8 parallel streams give between 1.0x and 5.0x aggregate, NOT the 10x path (2)
would need.**

- **Basis.** 0.50 MB/s = 4.0 Mbit/s. That is either an asymmetric uplink cap (in which
  case parallelism gives ~1x) or a single-stream ceiling from RTT and loss on a
  trans-border path (in which case parallelism gives several x, because the loss is what
  closes the window, and N windows recover N times). Both mechanisms are live, so the band
  is wide on purpose rather than a point forecast.
- **Decision threshold, declared before measuring:** path (2) needs ~**10x** (9.9 days ->
  under a day) before a transfer competes with an engine path already holding the weights.
  2x-5x leaves 2-5 days and changes nothing.
- **Falsifier:** >= 10x aggregate would reopen path (2) on the link alone, with no mirror.

## What this round cannot do

It cannot measure capability on 910c, and it is not a claim that the comparison HAS been
run. It prices a path. The 20-task capability set is host-independent, so if a path opens,
the comparison becomes runnable -- but running it is a later round, and only with the
operator's go-ahead, since it spends someone else's shared box.

## Procedure, fixed before measuring

1. Liveness: `ssh 910c true`. If unreachable, the round records UNMEASURED, not a negative.
2. Arm A: on 910c, DNS + TCP + HTTP status for the three endpoints. Transfer nothing.
3. If Arm A realises: measure 910c's actual rate on a bounded fetch (<= 500 MB) of a real
   GGUF shard, and verify by byte count, not by the tool's own summary.
4. If Arm A fails: Arm B, 8 parallel streams of random bytes (never user data) to
   /data, total <= 256 MB, timed by wall clock on completion of the slowest stream.

---

# Arm A measured, and the prediction it refutes -- then Arm B, re-aimed, predicted before measuring

**Arm A's egress claim REALISED, its cost claim REFUTED.**

910c has direct egress, no proxy: `hf-mirror.com` 200, `modelscope.cn` 302,
`pypi.tuna.tsinghua.edu.cn` 302, and only `huggingface.co` 000 -- the single endpoint the
round-9 addendum tested and generalised. Both mirrors serve the exact repo: the shard-1
`content-length` is **11,953,184**, equal to the local file's byte count, and the flat
path 404s, so the layout was verified rather than guessed.

But the rate, measured rather than assumed:

| route | measured | 423.6 GB costs |
|---|---|---|
| 910c pulls from hf-mirror.com | **0.10 MB/s** (31,426,546 B on disk in 300.3 s) | **46.8 days** |
| 910c pulls from modelscope.cn | **1.05 MB/s** (62,946,034 B on disk in 60.0 s) | **4.67 days** |
| this host pushes to 910c (round 9) | 0.50 MB/s | 9.9 days |

So the predicted band **[0.05, 2.0] days is UNREALISED**: the best measured route is
4.67 days. The reasoning that produced the band -- "a datacentre-ordinary 50 MB/s" -- was
an assumption about a class of machine, which is the same shape of error as the one this
round set out to correct. hf-mirror being 5x **worse** than pushing from here was not
predicted at all.

`path2_cost_days`: **9.9 -> 4.67**, a 2.1x improvement that does **not** reach the 10x
threshold declared above. On the evidence so far the recommendation does not invert.

## Arm B, re-aimed at the route that is now best

The original Arm B asked whether 0.50 MB/s was this host's uplink or one stream. That
route is no longer the best one, so the same mechanism question is put to the one that is.

**Claim: 8 parallel ranged connections to modelscope.cn aggregate between 3 and 12 MB/s.**

- **Basis.** 1.05 MB/s from a 320-core box on a datacentre link is not a plausible path
  limit; ~1 MB/s is the signature of a **per-connection** CDN cap. If that is the
  mechanism, N connections give roughly N times. If instead the box's egress is shaped at
  1 MB/s, parallelism gives ~1x and the streams merely divide it.
- **Decision threshold, unchanged and declared before this measurement:** 423.6 GB in
  under a day needs **4.91 MB/s**. At or above that, path (2) stops being priced out and
  the recommendation handed to the operator **inverts** -- a day of downloading on a box
  that already has 2010 GB of RAM, against a 5,000-6,000 line engine path.
- **Falsifier:** aggregate <= 1.5 MB/s means 1.05 is the path, not the connection, and
  path (2) stays priced out at 4.67 days.
- **Method.** 8 distinct byte ranges of the same shard, 60 s cap, bytes summed from
  `stat` on the 8 files -- not from curl's own summary. Total fetched stays under ~100 MB,
  on someone else's shared box and a public mirror.

---

# Arm B realised -- and it landed ON the threshold, which is not an answer

8 parallel ranged connections to modelscope.cn: **4.93 MB/s aggregate** (296,867,161 B
summed from `stat` over 8 files, 60.3 s), a **4.69x** speedup over the single stream.
Inside the predicted band [3, 12] MB/s. The mechanism is settled: **1.05 MB/s is a
per-connection cap, not 910c's path.**

But 4.93 against a threshold of 4.91 is a margin of **0.4%**, which is noise, not a
verdict. Reporting "path (2) takes one day, so the recommendation inverts" off a 0.4%
margin would be exactly the kind of claim this campaign exists to refuse. Two of the eight
streams were visibly throttled (6.4 MB and 10.5 MB against a 40-57 MB cohort), so the
aggregate is not yet the path's limit either.

## Arm C -- does it keep scaling? (predicted before measuring)

**Claim: 16 connections aggregate 7-12 MB/s** -- sub-linear, because two of eight were
already being shaped, so the 16-stream total should land above 8-stream but well below 2x.

- **Decision rule, declared now:** >= 9.8 MB/s puts 423.6 GB under **12 hours** and makes
  the inversion decisive rather than marginal. 5.5-9.8 MB/s leaves it "about half a day",
  still a clear inversion. <= 5.5 MB/s means 8 streams already saturated the path and the
  honest answer to the operator is "about one day, measured at the margin".
- **Falsifier:** an aggregate at or below the 8-stream 4.93 MB/s refutes "per-connection
  cap" as the whole story and says a shared limit is now binding.

## Also checked, because half a comparison is not one

The comparison needs **both** models on 910c. `path2_cost_days` has been priced on
423.6 GB throughout, so whether DeepSeek-V4.1-Flash is on the same mirror decides whether
that figure describes a real plan or only the Inkling half of it.
