# The question this campaign was given, and the answer the measurements support

**The question.** DeepSeek-V4.1-Flash was retired on the judgement that Inkling-2-Small
would be "as capable". The campaign's job was to turn that judgement into a measurement.

**The answer: the judgement cannot be checked on this machine, and the reason is not that
the work is unfinished.**

## Three measured facts, each verified by byte count rather than by reputation

| model | size on this machine | fits 128 GB? |
|---|---|---|
| Inkling-2-Small UD-IQ2_XXS | 190,584,243,104 B = **190.6 GB** (5 shards, verified) | no |
| DeepSeek-V4.1-Flash UD-IQ1_S | 232,979,608,475 B = **233.0 GB** (5 shards, shard 1 is a 5.8 MB header) | no |
| DeepSeek-V4.1-Flash IQ2_XXS-Q2_K-imatrix | 365,713,686,528 B = **365.7 GB** (single file) | no |

The host is a 128 GB Apple Silicon machine whose Metal backend reports a
`recommendedMaxWorkingSetSize` of 115,448.73 MB, and whose CPU and GPU draw on the **same**
physical memory -- measured in round 4, not assumed.

## So, under llama.cpp, neither side of the comparison runs here

For Inkling-2-Small this was measured three ways and then derived:

- full GPU: the **first** Metal command buffer fails with
  `kIOGPUCommandBufferCallbackErrorOutOfMemory` (round 2);
- full CPU (`--cpu-moe`): llama.cpp **allocates** the experts rather than streaming them;
  RSS climbed to 79.4 GB on the way to 151 GB with 14 MB of pages free (round 4);
- every `--n-cpu-moe N` split: CPU holds N x 3.15 GB and GPU holds (48-N) x 3.15 + 39.6 GB,
  which sums to 190.6 GB for **every** N, on one shared memory (round 5);
- the smallest quantisation, UD-IQ1_S at 171.7 GB, is closed by the same arithmetic.

DeepSeek-V4.1-Flash is larger still, at 233.0 GB or 365.7 GB, so the same wall applies to
it a fortiori.

## The finding

The only engine that ever ran DeepSeek-V4.1-Flash on this machine is the **streaming
`ds4_metal` path**, which never makes the weights resident. It was retired together with
the model, and it does not implement `inkling2`.

**So the retirement removed the only instrument that could have checked the belief that
justified it.** That is not a gap in this campaign's effort; it is a property of the
decision. Any verification needs one of: `inkling2` support in the streaming engine, or a
host with more memory than this one.

## What IS measured, and what it does not say

The Inkling-2 that **does** run here is **Mini**, 8.1 GB:

- **19 of 20** on a capability set fixed in advance, **zero wrong answers**, decode median
  **24.4 tok/s** (n=20, range 20.4-24.9);
- its one non-pass, `fp1`, is a **termination failure, not ignorance**: a sibling quant
  answers it in one sentence while this variant exhausts 320, 1536, 4096 and 8192 tokens;
- and the two Mini arms both score 19/20 **on different tasks**, so a pass count cannot
  tell them apart.

**This does not answer the original question.** Mini is not Small, and the
DeepSeek-V4.1-Flash arm **never ran** -- so no "as capable as" statement exists, in either
direction. Anyone quoting one is quoting a judgement, not a measurement.

---

# Addendum, 20:40Z -- which of the two remaining paths actually exists

The answer above left two ways to make the judgement checkable: implement `inkling2` in
the streaming engine, or measure on a host with more memory. The second was worth pricing
before anyone chose, so the fleet's memory was measured rather than assumed.

| host | RAM | enough for 190.6 GB (Small) / 233.0 GB (DS4)? |
|---|---|---|
| m1u (this box) | **128 GB** | no / no |
| adablue | **62 GB** | no / no |
| mini | **16 GB** | no / no |
| ops | **not probed** -- `ssh` returned "Connection closed by UNKNOWN port 65535" | unknown |

So **no reachable host qualifies**, and the largest memory in the fleet is the 128 GB this
campaign already proved insufficient. That does not make the second path impossible: `ops`
is an Ascend box and that class of machine often carries several hundred GB of host RAM,
but it could not be reached from here, so its memory is **unknown, not small** -- a probe
through whatever route it does answer on would settle it.

**What this changes for the decision.** Unless `ops` or some host outside
`~/coord/agents.json` turns out to have the memory and a route, implementing `inkling2` in
the streaming engine is not one option among two -- it is the only path that exists on
this fleet. Note what that engine already demonstrated: it held a 145 GiB model on this
same 128 GB machine by never making the weights resident, which is the exact capability
both of these models need.

---

# Addendum 2, 20:50Z -- path (2) exists on 910c and is priced out by its link

`ops` is still unreachable: its `ProxyJump laptop` fails at `localhost:2422`, connection
refused, so the tunnel it needs is not up. But probing further found a host that does
answer and **does** have the memory.

**910c: aarch64, 320 cores, 2010 GB RAM, `/data` with 732 GB free of 16 TB.** Two
thousand gigabytes holds Inkling-2-Small's 190.6 GB and DeepSeek-V4.1-Flash's 233.0 GB at
once, with room to spare. And capability does not depend on the host, so the capability
comparison the original question actually asks for **could** be run there even though the
decode-rate KPI is defined on m1u.

## A correction, made immediately

A first look reported `/data/czq/DeepSeek-V4.1-Flash` as the weights already being
present. **That was wrong.** The directory is **17 MB**: a `config.json`, a tech-report
PDF and an `encoding/` folder. It is metadata, not a model, and it belongs to another
user. A `find /data -maxdepth 3 -name '*.gguf'` returns **nothing**. Neither model is on
910c in runnable form. The error was reading a directory NAME as its contents, which is
the same mistake as trusting a commit id for content presence.

## What that leaves, measured

- 910c has **no internet egress**: `urlopen("https://huggingface.co")` fails with
  `[Errno 101] Network is unreachable`. So it cannot fetch the weights itself.
- Therefore both models must be pushed from here: 190.6 + 233.0 = **423.6 GB**.
- The link was measured rather than guessed: **64 MB in 129 s = 0.50 MB/s**. That is now a
  point value, not the bound first recorded here; the bound said "below 0.53 MB/s and over
  nine days" and the measurement landed just inside it. At 0.50 MB/s, 423.6 GB takes
  **237.2 hours = 9.9 days**.

## The decision this leaves

Path (2) is not impossible, it is **priced out**: a nine-day-plus transfer to a shared
320-core box, under its rule that work goes through `task-submit`, to answer a question
that path (1) answers on hardware already holding the weights. Unless the link is far
better than its measured bound, or someone moves the drives physically,

**implementing `inkling2` in the streaming `ds4_metal` engine is the only practical path**
-- and that engine already did the hard part once, holding a 145 GiB model on this 128 GB
machine by never making the weights resident.

---

# Addendum 3, 21:00Z -- what path (1) actually costs, by precedent rather than by assertion

The answer above asserted that the streaming engine "already did the hard part once". That
deserved evidence, so the engine's shape was read rather than described.

**It has no architecture dispatch table.** Every `general.architecture` site in
`ds4_engine` is a `write_str` building a GGUF header for a fixture, not a read that routes
a model. Support is **one source path per model family**, so adding `inkling2` is not
registering an entry; it is writing a path.

What a path has cost, measured in lines:

| precedent | lines | why it is or is not the right analogue |
|---|---|---|
| `glm5_stream_metal.rs` + `glm5_ref.rs` | **4,889 + 1,192** | **the right analogue**: a large MoE that does NOT fit in 128 GB and must stream its experts |
| `qwen_session.rs` | 2,410 | a poor analogue: Q4_K, fits in memory, single command buffer |

So path (1) is roughly a **5,000-6,000 line** model path by its closest precedent, not a
small change. The assertion that the hard part is done is still right, but it should be
stated precisely: what exists is the **streaming MoE machinery** -- per-expert small
no-copy slices into a q8/IQ4 weight file, the residency discipline, and the measured
knowledge that indexing into one big resident buffer thrashes 11-38x for a non-fitting
model. Inkling-2-Small's geometry is structurally the same problem GLM-5.2 posed: 48
blocks, 384 experts with top-8 routing, 3.15 GB of experts touched per token.

**The honest form of the recommendation**, then: path (1) is the only path that exists on
this fleet, and it is a multi-day engine job whose risky part is already solved and
measured, not a configuration change. The operator should choose it knowing that, not
knowing my earlier phrasing.
