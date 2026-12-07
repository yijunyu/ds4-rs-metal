#!/usr/bin/env python3
"""Measure the device's strided read rate, and REFUSE to report one that is contaminated.

Round 64 found F_NOCACHE does not stop reads from resident pages: a second F_NOCACHE
pass over offsets a plain pass had cached read 14,504 MB/s. So the flag does not make a
probe valid -- residency does. Round 65 then measured residency directly and found it
is 0.000 after a run, because the engine does not populate the page cache; the "7%
cache overstatement" round 64 inferred was band noise. Both of those were found AFTER
reporting a number, so this probe certifies itself instead:

  * each read is timed separately, so cache hits are counted rather than assumed
  * the rate is computed from the DEVICE reads only
  * a resident fraction over the threshold ABORTS rather than reporting

usage: probe_device.py <file> [n_reads] [max_resident_fraction]
"""
import os, fcntl, time, random, sys

F = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
MAXRES = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
CHUNK = 4 << 20
F_NOCACHE = 48          # macOS fcntl constant
CACHE_MS = 0.002        # a hit returns in microseconds; a device read took 6.3-6.7 ms

fd = os.open(F, os.O_RDONLY)
fcntl.fcntl(fd, F_NOCACHE, 1)
span = os.fstat(fd).st_size - CHUNK
random.seed(int(time.time()))
ts = []
for _ in range(N):
    o = (random.randrange(span) // CHUNK) * CHUNK
    t0 = time.perf_counter(); os.pread(fd, CHUNK, o); ts.append(time.perf_counter() - t0)
os.close(fd)

mb = CHUNK / (1 << 20)
hits = [t for t in ts if t < CACHE_MS]
miss = [t for t in ts if t >= CACHE_MS]
res = len(hits) / N
if res > MAXRES:
    print(f"ABORT resident_fraction={res:.3f} > {MAXRES} -- this is not a device reading",
          file=sys.stderr)
    sys.exit(3)
if not miss:
    print("ABORT every read was a cache hit", file=sys.stderr)
    sys.exit(3)
print(f"{len(miss)*mb/sum(miss):.1f} resident={res:.3f} n_device={len(miss)}")
