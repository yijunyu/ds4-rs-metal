# v41-prefill round 23 -- prediction (written before measuring, 2026-12-06)

## What reading the engine changed about round 22's question

Round 22 asked whether concurrency raises the device rate. Reading
`ExpertCache::ensure` answers half of it for free: **the engine already reads
concurrently.** `seed_ranked` calls `ensure` in chunks of 32, and `ensure`
spawns `std::thread::scope` one thread per miss, three `pread_span` calls each.
So seeding already runs ~32 concurrent readers -- and reaches only 480 MB/s,
*below* the 640-740 MB/s a single-threaded `os.read` loop got in rounds 21-22.

Concurrency is therefore not being left on the table. Something in the engine's
read path costs more than the device does.

## The hypothesis, and why this number is hard to ignore

`ensure` does this for every miss, before the parallel copy:

    madvise(expert_slice, len, MADV_WILLNEED)     // serial, over all pending
    ...
    pread_span(src, dst, len)                     // then reads the same bytes

`MADV_WILLNEED` asks the kernel to fault the mmap'd range in -- one full pass
over those bytes through the page cache -- and then `pread` reads the same bytes
again. If both reach the device, every expert byte is paid for twice.

    seeding, round 18     472 MB/s
    seeding, round 20     483 MB/s
    full prefill, mean    478 MB/s
    half the measured sequential rate, 958/2 = 479 MB/s

Four numbers at half the device's sequential rate, three of them measured on
different days and volumes. The madvise is only needed for the
`copy_nonoverlapping` FALLBACK, which runs when `pread_span` declines.

## Stage 1 is a gate, not an edit

I do not yet know whether `pread_span` is taken on this model. `PREAD_TAKEN` and
`PREAD_DECLINED` exist but print only behind `DS4_V41_COST=1`, and round 20's
server log carries no `ds4-cost-pread` line. A switch needs a counter proving it
fired, so stage 1 runs the frozen reader with `DS4_V41_COST=1` and reads

    ds4-cost-pread: spans=.. taken=.. declined=..

- if `taken` dominates, the madvise is redundant for those bytes and stage 2 is
  justified.
- if `declined` dominates, the mmap+copy fallback is the real path, the madvise
  is doing necessary work, **the hypothesis is dead and no edit is made.** The
  479 agreement would then be a coincidence, and the shared-fd and
  MTLBuffer-destination candidates below are next instead.

Stage 1 also yields a KPI reading at the 40 GB default as a by-product, which is
a free drift point against round 18's 254.7.

## Stage 2, only if the gate passes

Skip `madvise(MADV_WILLNEED)` when `pread_span` will serve the slice; keep it on
the fallback path. Then re-read the KPI.

## Prediction

- stage 1: `taken / (taken + declined)` exceeds 0.9.
- magnitude **+350** on the campaign KPI (prefill ~206 s). 148.77 GB at the
  740-958 MB/s the device gives a single reader is 155-201 s, i.e. +359 to +404;
  +350 takes the conservative end and leaves room for compute that cannot be
  hidden. Band accepted as realised: +320 to +390.
- falsifiers, in order of what each would mean:
  - `declined` >= `taken`: hypothesis dead, no edit, as above.
  - the edit lands and the KPI moves under +30, i.e. inside drift: the madvise is
    not a second DEVICE read -- the kernel coalesces it with the pread, or
    WILLNEED on an already-faulted range is cheap. The 2x factor then needs
    another cause, and the next candidates are named: all 32 threads `pread` on
    ONE shared fd (my synthetic benchmark used one fd per thread), and the
    destination is an `MTLBuffer`'s `contents()` rather than heap memory.
  - the KPI moves but seeding time does not (84.8 s at 40 GB, 185.9 s at 90 GB):
    the two paths do not share the cost, so whatever moved the KPI is not this
    mechanism and the attribution is wrong even though the number improved.
  - the generated text changes by a single byte: `madvise` is ADVISORY, so
    removing it must be output-neutral. If output moves, the edit is voided
    outright and something else is wrong -- that is a correctness stop, not a
    performance result.
- **expected tension, declared now:** +350 exceeds this contract's 324 target. If
  it lands, the stop rule's first clause fires and the campaign FINISHES. That is
  the outcome to expect, not another re-cut -- the target was set at 85% of a
  single-stream device rate on the assumption the engine was already reading
  once per byte.
