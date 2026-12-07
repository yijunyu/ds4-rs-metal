# v41-prefill round 64 -- prediction (written before measuring)

**Does `F_NOCACHE` actually bypass the cache here?** Both `probe_after` readings --
1012.4 and 1001.4 MB/s -- exceed today's bulk sequential rate of 834, which a strided
random read cannot do on this device. **Yet the probe sets `F_NOCACHE`.** Either the
flag does not bypass pages already resident from the run's mmap, or the speed has
another source.

Round 63 proposed a "cooling interval" as the fix. **That assumed the first explanation
without testing it**, and a cooling interval does nothing to macOS page cache anyway,
which persists until evicted. 20 seconds settles which it is; the lease has 7 minutes
and cannot hold another pair.

## Prediction

- metric: ratio of a `F_NOCACHE` probe to a plain cached probe, run back to back on the
  file left hot by pair 2. magnitude **+1.00**, band 0.85-1.15.
- reasoning: predicting the flag makes **no difference**, i.e. `F_NOCACHE` is not
  bypassing resident pages, because the 1001-1012 readings are otherwise unexplainable
  on a device whose sequential ceiling is 834.
- falsifiers, meanings fixed now:
  - **ratio below 0.7**: `F_NOCACHE` *does* bypass, the flagged probe is a true device
    reading, and the 1001-1012 figures came from somewhere else entirely -- then the
    830-610 probe values are device truth and only `probe_after`'s offsets were
    unlucky, which I would have no explanation for.
  - **both probes above 834**: neither is a device reading on a hot file, so **no probe
    taken after a run can serve as a device reference, whatever flag it sets** -- the
    paired design must take its reference only BEFORE a run, and `probe_after` should
    be deleted from the script rather than fixed.
  - **both probes below 700**: the file is no longer hot eight minutes after pair 2, so
    the cache decays fast and the whole problem is smaller than I have been treating it.
- not claimed: that this rescues anything measured so far. `probe_before` was always
  under 834 and remains the valid reference; this round only decides whether
  `probe_after` is repairable or should be removed.
