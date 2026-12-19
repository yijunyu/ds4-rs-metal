# A verdict on this KPI without se/t/n is not a verdict

2026-12-19. Written from the meta channel, before acking it.

`crsi meta show` carried **49 unreviewed signals**, and they are not noise.
Two classes account for most of them, and both are about this campaign's
method rather than any one round.

## 1. `no_uncertainty`, ten times over rounds 50-66

> verdict improved/regressed recorded with no se/t/n: the size of the noise is
> unknown (a KPI with no sampling noise declares `"kpi_deterministic": true`
> in its charter)

`spec.json` declares no `kpi_deterministic`, correctly: this KPI is a median
of three 128-token runs on a shared Mac, and the campaign measured its own
spread at a **20.3% pooled relative sd** (`ab57ffc`,
`notes/what-this-kpi-can-and-cannot-decide.md`). So the tool is right: every
`improved` and every `regressed` recorded without se/t/n claimed to see
something the instrument cannot resolve.

The arithmetic, with the campaign's own number and its own n=3:

* se of one round's median: `20.3% / sqrt(3)` = **11.7%**
* 1 sigma on a difference of two rounds: `11.7% * sqrt(2)` = **16.6%**
* 95% on that difference: `1.96 * 16.6%` = **32.5%**

**No round-to-round change below about a third of the KPI is resolvable at
95% on three runs.** The command-buffer lever rounds 62-67 pursued is 96 of
979 buffers - 2% - which is sixteen times below the 1 sigma figure, let alone
the 95% one. Round 67's own P4 said as much for that round; this makes it the
rule rather than a per-round remark.

### The rule, from round 69 on

A round records `improved` or `regressed` **only** with `se`, `t` and `n` in
the attempt. Otherwise it records `inconclusive` and says why, whatever the
point estimate did. A round whose predicted effect is below 16.6% does not
name the KPI as its witness at all: it is judged on counts, codes, selftest
arms and per-kernel rows, as round 68 is.

This does not change the KPI, the reader, the fixture or the target, so every
recorded round stays comparable. It changes what a verdict is allowed to say.

## 2. `idle_ready`, six times, and today four more

> go reported READY 3 times with no round recorded: READY by contract is not
> READY in fact

This is today, exactly: the contract is satisfiable, the prediction is
written, the binary is built, and the round cannot run because
`crsi device acquire` counts another lane's 25.9 GB as occupancy. The campaign
has already recorded the structural form of this
(`lease_blocks_only_the_lease_holder`: the pool grants a slot but cannot
exclude a non-participant, so the only party the gate blocks is the one
holding the lease).

What follows for this campaign: **READY and BLOCKED-device are different
states and the turn must say which.** A turn that ends READY with no round is
a turn that chose not to measure; a turn that ends BLOCKED-device is one that
was refused. Rounds 68's two turns are the second kind, and the note
`round68-blocked-on-the-lease.md` names the holder by binary path, as the
campaign's own rule about same-named processes requires.

## 3. `prediction_unrealised`, "N of M named claims refuted"

Twenty-odd signals, mostly 1-4 refuted of 4-8 claims. That rate is not by
itself a defect - a round that names eight falsifiable claims and has three
refuted has learnt three things - and the campaign's claim tally (205 realised,
65 refuted) is the healthier reading. No method change is drawn from these;
they are acked as seen.
