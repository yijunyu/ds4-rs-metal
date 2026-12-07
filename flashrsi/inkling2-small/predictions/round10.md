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
