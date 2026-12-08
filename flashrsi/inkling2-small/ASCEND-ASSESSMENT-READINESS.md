# Can ds4-rs-ascend be assessed today? Measured 2026-12-08.

Operator's correction: *"testing llama.cpp on 910c doesn't help our assessment of
ds4-rs-ascend."* That is right, and it redirects the work rather than fixing a number.

What rounds 59 and 60 established is real and is about a **different question**. 910c's
memory bandwidth (32.9 GB/s on one thread, 182.3 GB/s at eighty, 23% WORSE at 160 because
the copy crosses NUMA nodes) and the loader now built there with gcc 10.3.1 together make
**llama.cpp CPU inference on an aarch64 host** answerable. The subject of the assessment is
`ascend-rs-priv/crates/ds4_ascend` -- 10,203 lines of Rust, with `kernels/` and `probes/` --
and that runs on NPUs. So the two are orthogonal: the CPU numbers neither support nor
contradict anything about ds4-rs-ascend.

## What the assessment needs, from the crate's own README

`crates/ds4_ascend/probes/README.md` is explicit: these probes are kept out of `src/`
because **they cannot build off-device** -- they link `libruntime` and `libascendcl`, which
exist only where CANN is installed. The path is three `libruntime` calls, not ACL:
`rtDevBinaryRegister` on a device-only ELF from `ccec --cce-aicore-only`,
`rtFunctionRegister` to bind a host stub address to the mangled device name, then
`rtKernelLaunch`. Its recorded verification is the e8m0 scale expansion at 262,144 scales,
blockDim 48, **0 wrong bitwise** against an independently written host oracle.

So an assessment needs, in order: CANN on the box, a Rust toolchain on the box, **device
nodes we can open**, and free HBM.

## Three Ascend hosts, three different blockers, none of them clear

| host | NPUs | can we open them? | state |
|---|---|---|---|
| **910c** | 16, `/dev/davinci0..15` | **NO** | cannot be queried at all |
| **910b** | **8x Ascend 910B2** (A2, DAV_2201), 65,536 MB HBM each | **yes, as root** | **fully booked** |
| **910b2** | unknown | **refused** | host key changed |
| `ultrahub` (crsi pool) | 1 "chip", 131,072 MB, FREE | n/a | this is the Mac Studio, not an NPU |

### 910c -- a permission, and we cannot grant it ourselves

The devices exist and the toolkit is installed (driver 26.0.rc1, ascendhal 7.35.23,
`/usr/local/Ascend/ascend-toolkit/latest`), but `npu-smi info` fails:

    DrvMngGetConsoleLogLevel failed. (ret=4)
    dcmi module initialize failed. ret is -8005

That is not a driver fault. The nodes are `crw-rw---- HwHiAiUser HwHiAiUser`, i.e. mode
0660, and our account is `uid=1043(yuyijun) gid=1043(yuyijun) groups=1043(yuyijun)` -- a
single group, not the device group. `getent group HwHiAiUser` returns **gid 1000 with 15
members** and `yuyijun` is not among them. Tested directly rather than inferred: all three
of `/dev/davinci0`, `/dev/davinci_manager` and `/dev/devmm_svm` report **NO ACCESS** for
read and for write. `sudo -n` answers `a password is required`, and `docker` is installed
but our account is in no docker group, so the container route with device passthrough is
shut as well.

**The one action that opens this**, for whoever administers the box:

    usermod -aG HwHiAiUser yuyijun     # then a fresh login session

Until then nothing on 910c can touch an NPU, and the 190.6 GB landing there is only useful
for the CPU-placement question rounds 59 and 60 are pursuing.

### 910b -- access is fine and the chips are someone else's

All 8 chips are Health OK and we are root, `npu-smi 25.5.1` answers, CANN **9.2.0** and
8.5.2 are both installed, 192 cores and 1506 GB of host RAM. And every chip is occupied:

    chip 0..3   VLLMWorker_TP   pids 1168470, 1173025, 1178214, 1182686   55,900-55,980 MB
    chip 4..7   VLLMWorker_TP   pids 1811752, 1816961, 1822436, 1826747   58,238-58,246 MB

That is two vLLM tensor-parallel groups holding **55.9-58.2 GB of each chip's 65.5 GB**,
with AICore at 45-52%, plus a 56 GB `java` on the host. Free HBM per chip is roughly
**7 GB**. This is a live service belonging to someone else; stopping a tenant outside the
approved list needs the operator's decision, and this one was not approved and was not
touched.

Second blocker on the same host, independent of the first: **there is no Rust toolchain**.
`command -v cargo rustc` returns nothing. `ds4_ascend` is a Rust crate whose probes must be
built on the device, so the probes cannot be built there today even with free HBM. Previous
ds4 work on this box went through a C++/ELF path -- `/root/ds4-device-elf`,
`/root/ds4-generate-aarch64`, `/root/ds4-generate-v31x`, `/root/ds4-generate-v32`,
`/root/ds4build.log` are all there -- which is consistent with the README's note that every
device result before the Rust launcher came from a C++ runner with the kernel compiled in.

Third, smaller: the probes README sources `/usr/local/Ascend/cann-9.0.0/set_env.sh`. This
box has **9.2.0 and 8.5.2**, not 9.0.0, so the documented command needs its version
changed and the result is unverified against either.

### 910b2 -- not touched, on purpose

    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!
    The fingerprint for the ED25519 key sent by the remote host is
    SHA256:UGSsi2ogYJ+ss88+KOjOnc29CQRBy875FJwd+Jq70eo.
    Offending ED25519 key in /Users/yijun/.ssh/known_hosts:78
    Host key for [36.141.21.142]:32222 has changed

A changed host key is a security event, not an inconvenience. It was **not** bypassed: no
key was added, `StrictHostKeyChecking` was not lowered, and nothing was run there. It needs
the operator to confirm whether that host was legitimately rebuilt before the key is
replaced.

## What this means for the campaign's framing

The KPI in flight -- 6.49 tok/s, measured 0.011-0.5 on the Studio -- is a **llama.cpp**
number on both placements by design: round 60's stated reason for shipping the Mac's own
tree rather than cloning master was that "the same code now runs on both placements, so the
eventual difference is the PLACEMENT and not the engine". That is a sound experiment and it
is an experiment about placement. **It yields no evidence about ds4-rs-ascend**, whose
engine is a different engine on a different processor, and which has never been in the
measurement path on either host.

So if the goal is to assess ds4-rs-ascend, the campaign's current next action is not on the
path, and the path is blocked at a permission on one host and a tenant plus a missing
toolchain on another.
