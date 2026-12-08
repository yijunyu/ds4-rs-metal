# Round 70 — THE resident measurement: protocol and prediction, fixed BEFORE the weights land

This is the measurement the whole campaign exists for: the first placement where
`single-stream decode tok/s, Inkling-2-Small` against target **6.49** is answerable at all.
Everything here is written while shard 4 is still downloading, so no choice below can be fitted
to a number already seen.

## Preconditions, each to be checked and not assumed

1. **All five shards present and VERIFIED** against their published sha256 by `fetch.sh`'s own
   log: five `VERIFIED` lines then `DONE`. Three are verified as of writing.
2. **The loader understands the split** — already demonstrated: it walked the tensor index across
   shards and stopped at the first tensor extending past the partial shard.
3. **Capacity**: 190.6 GB must sit in page cache or the measurement is disk-bound. The host has
   2010 GB with ~947 GB available. Check `free -g` immediately before.
4. **Pre-warm explicitly and time it.** The first token would otherwise pull 190.6 GB from
   `/dev/sdb1` and be a disk measurement wearing a decode's clothes. Read the shards to
   `/dev/null` first, and **record the read rate**, because it is also the number that says
   whether a cold run is feasible at all.
5. **The MoE touches all of it over time**: 8 of 384 experts per token, but a different 8 each
   token, so the whole 190.6 GB is live. Partial residency would show up as rate decay across
   repetitions — so **report per-repetition rates, not only the mean**.

## The command, and why each flag is there

```
numactl <BINDING> llama-bench -m <shard1> -p 0 -n 128 -t 8,16,24,32 -r 5 -c 4096
```

- `-p 0 -n 128` — decode only. The KPI is decode, not prefill.
- `-t 8,16,24,32` — both controls peaked at 16-24 and **decreased monotonically** past it, so
  320 cores are not given to a decode. 8 is included as the low anchor.
- `-r 5` — three repetitions left spreads of a fifth to a third of the mean on this host.
- `-c 4096` — **the model declares a 1,048,576-token context.** Left to default, the KV cache
  allocation would dominate and the run would measure an allocation. Pinned explicitly.
- `-fit off` if `llama-bench` accepts it — `common_fit_params` sizes parameters to free memory
  and is **not neutral for a rate**. If `llama-bench` has no such flag, confirm it does not run
  that step rather than assuming.
- **BOTH bindings**: `--interleave=all` and `--cpunodebind=0,1 --membind=0,1`. Round 69's two
  controls, same family and same depth, **preferred opposite bindings** and differed 4x. I
  therefore cannot predict which this model prefers, and guessing one is exactly the error that
  cost five rounds. Measure both; the better is the answer.
- Load average read before and after; any claim qualified by how far it moved.

## Prediction

The controls **bound** the answer rather than predict it — they disagree 4x and prefer opposite
bindings, so a narrow prediction would be false precision. From the 8B's best, 13.7 tok/s; from
the 4B's best, 25.0.

**Point estimate 15 tok/s, band [8, 30], confidence 0.6 that it lands in the band.**

| outcome | reading |
|---|---|
| **F1 below 6.49** | **target MISSED** despite every control estimate clearing it by 2-4x. Would mean the dense controls mispredict an MoE's decode on this host in the unfavourable direction, and the campaign's answer is a measured miss after a 10.5-hour transfer |
| **F2 6.49 to 13** | **target MET**, below the control-implied range. The MoE gather costs something the dense controls do not show |
| **F3 13 to 25** | target met, inside the range the controls bracketed |
| **F4 above 25** | above both controls; check that residency held and that the rate did not decay across repetitions |

**F1 is the branch to look for, not F3.** The campaign has flipped direction twice today -- a
measured miss in rounds 63-66, then a comfortable hit in 68-69 -- and both flips came from my own
measurement errors rather than from the machine. A third flip is more likely than the record's
current direction suggests.

## What this measurement settles, and what it does not

**Settles**: whether a resident Inkling-2-Small reaches 6.49 single-stream decode tok/s on 910c.
That is the KPI and it has never been answerable before.

**Does not settle**: whether the model is "as capable" as the retired DeepSeek-V4.1-Flash. That
axis was closed **by the operator's decision** on 2026-12-08, accepting Inkling-2-Mini's 19/20 at
24.4 tok/s, and no rate measurement reopens it. Nor does it settle anything about the Studio,
where the capacity wall is real and unchanged: 190.6 GB does not fit in 137 GB.

## The honest frame for the result, whichever way it goes

The campaign's original question was whether retiring DeepSeek-V4.1-Flash for Inkling-2-Small was
justified by Inkling being "as capable". The capability axis closed by decision. **This number
answers the narrower question the campaign could actually measure**, and it answers it on a host
that was never the deployment target -- a 2 TB four-socket aarch64 server, not the Studio. A hit
here does not mean the retirement was justified on the machine the user actually uses. That
limitation belongs in the result and not in a footnote.
