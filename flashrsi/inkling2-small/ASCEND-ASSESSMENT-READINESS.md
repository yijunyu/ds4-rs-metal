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
path, and the path is blocked at a permission on one host and a tenant on another. *The
"missing toolchain" half of that sentence is retracted in Addendum 1 below: the toolchain
was there and my probe was wrong.*

---

# Addendum 1: two of the three blockers are gone, and one of them was never real

Operator decisions, 2026-12-08:

1. **910c's group add will not happen.** `usermod -aG HwHiAiUser yuyijun` is not available,
   so that host's 16 NPUs stay unopenable by us. 910c is closed for ds4-rs-ascend, not
   pending.
2. **910b's vLLM is not ours**, but installing a Rust toolchain there was authorised.
3. **910b2 has been released.** It is no longer our host, so its changed key needs no
   decision and the survey drops it. Three hosts become two.

## The missing Rust toolchain was a PATH artifact, not a missing toolchain

**Retracted.** 910b has had a full toolchain since 2026-10-10. Measured:

```
$ ssh 910b 'command -v cargo'                      # -> nothing, exit 1
$ ssh 910b 'echo $PATH'
/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
$ ssh 910b 'export PATH=/root/.cargo/bin:$PATH; cargo --version; rustc --version'
cargo 1.98.1 (797e8a9bc 2026-08-05)
rustc 1.98.1 (48a229cea 2026-09-01)
```

`/root/.rustup` is **4.4 GB** with three toolchains installed --
`stable`, `nightly-2025-08-04` (the channel `/root/ascend-fix/rust-toolchain.toml` pins)
and `1.98` (default, active) -- and `/root/.cargo` is 276 MB with a populated registry and
an `rsproxy.cn` sparse mirror configured. **Nothing was installed**; the fix is one line:

```sh
export PATH=/root/.cargo/bin:$PATH     # or: . /root/.cargo/env
```

No login profile sources `~/.cargo/env`, so a non-interactive `ssh host 'cmd'` never sees
it. The defect was in my probe: `command -v` asks the PATH, and I read its silence as the
absence of a toolchain. **`command -v` is not a capability check** -- the same mistake shape
as reading `tile --list-forms` as a capability, and as reading `--list-ops`' dash as the
backend's. The check is to run the binary.

## The CANN 9.0.0-vs-9.2.0 mismatch is also not a blocker

Neither place that needs the version reads a version string:

* `crates/ds4_ascend/build.rs` takes the install from `ACLRS_CANN_PATH`,
  `ASCEND_TOOLKIT_HOME` or `CANN_HOME` and only falls back to the literal
  `/usr/local/Ascend/cann-9.0.0`. `cann-9.2.0/set_env.sh` exports
  `ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.2.0`, so the right path arrives on its own.
* `/root/ubbisect/build_ds4_device_elf.sh` decides whether to include the
  `ds4_cann9_shim.hpp` TCOLSUM shim by **grepping the installed header's own parameter
  list**, not the version -- and its comment already records the 9.2.0 measurement:
  *"including the shim where the header already has it is a hard error, not a harmless
  duplicate (`redefinition of 'TCOLSUM_IMPL'`, measured on CANN 9.2.0/910B2)"*.

Also present under 9.2.0, contrary to a first search of mine that `head -10` had silently
truncated: `aarch64-linux/include/pto/pto-inst.hpp` and `.../pto/npu/a2a3/TColSum.hpp`.
`ptoas` is 0.71 at `/usr/local/bin/ptoas`; `ccec` is clang 15.0.5 at
`$ASCEND_TOOLKIT_HOME/bin/ccec`.

## What now builds on 910b against CANN 9.2.0

Everything in the probe path except the launch. No device was opened at any point; chip
HBM stayed at 59.4-59.5 GB of 65.5 GB per chip across the work, i.e. the vLLM tenancy was
undisturbed.

| step | result under CANN 9.2.0 |
|---|---|
| `cargo build -p ds4_ascend --features ascend --release` | exit 0, 12.0 s, 4 warnings |
| `ds4_multidev_probe`, `ds4_generate` (bins -- an rlib never links) | linked, 620 KB / 1.41 MB |
| `NEEDED` entries | `libruntime.so`, `libascendcl.so` |
| `RUNPATH` | `/usr/local/Ascend/cann-9.2.0/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64/driver` |
| `ldd` | all three resolve, including `libruntime_common.so`; nothing "not found" |
| four rt symbols in 9.2.0's `libruntime.so` | `rtDevBinaryRegister`, `rtFunctionRegister`, `rtKernelLaunch`, `rtDevBinaryUnRegister` -- 1 definition each |
| device ELF: `CANN_HOME=.../cann-9.2.0/aarch64-linux build_ds4_device_elf.sh rebuild/e8k.cpp /tmp/e8k_dev.o` | exit 0, 2208 B, `note: ... defines the 2-arg TCOLSUM_IMPL; shim not included` |
| that ELF's `e_machine` | `0x1029` (aicore), not host aarch64 |
| that ELF's symbol | `_Z15ds4_e8m0_262144PaPf` -- exactly the `stub_name` hardcoded in `probes/rust_kernel_launch.rs` |
| `__CCE_KernelArgSize` section (the script's own launchability backstop) | present |
| the probe itself, built as the README's standalone `rustlaunch` crate | linked, 509,592 B, same NEEDED/RUNPATH/ldd |

**Negative control.** The same probe source, same compiler, with `RUSTFLAGS`,
`ASCEND_TOOLKIT_HOME`, `LD_LIBRARY_PATH`, `ACLRS_CANN_PATH` and `CANN_HOME` all unset:

```
error: linking with `cc` failed: exit status: 1
  = note: /usr/bin/ld: cannot find -lruntime: No such file or directory
          /usr/bin/ld: cannot find -lascendcl: No such file or directory
exit=101
```

So the positive result above is sensitive to the thing under test, and is not the linker
finding these libraries by some other route. (`ldd` resolves them from
`cann-9.2.0/lib64` rather than the `aarch64-linux/lib64` in `RUNPATH`, via
`set_env.sh`'s `LD_LIBRARY_PATH` -- which means a *run* needs that environment, not just
the rpath.)

## The one remaining blocker, stated exactly

`probes/rust_kernel_launch.rs` calls `aclrtSetDevice(0)` and launches at `blockDim 48` on
chip 0 -- a chip currently serving someone else's vLLM TP worker with 59.4 of 65.5 GB
resident and AICore at 13-54%. **It was not run.** Authorisation covered installing a
toolchain, not launching a kernel on a chip under someone else's live service, and a launch
fault on a shared chip is not a cost this session gets to impose.

The build artefacts are left in place so the run is a single command once a chip is free:

```sh
. /usr/local/Ascend/cann-9.2.0/set_env.sh
/root/ds4-rustlaunch-9.2.0/target/release/rustlaunch 48      # needs /tmp/e8k_dev.o
```

What that would establish is already written down in `probes/README.md`: the e8m0 scale
expansion over 262,144 scales, bitwise against an independently written host oracle, which
is the first kernel launch from Rust in this project and the piece `launch.rs`'s
`KernelLaunch` trait has been missing.

---

# Addendum 2: `ops` is the first host with FREE chips, and the route to it is the new blocker

Operator, 2026-12-09: "ops host is back". It was reachable for about four minutes, then the
route dropped mid-command. What the window established:

| | ops (`wuhphis05988`-era alias, HostName 80.48.5.55) |
|---|---|
| identity | `uid=0(root) gid=1005(hwhiaiuser)` -- **the permission that closes 910c is not a problem here** |
| devices | **16** `/dev/davinci0..15`, driver 26.0.rc1.b060, ascendhal 7.35.23 (same as 910c) |
| **per-chip tenancy** | `lsof /dev/davinci0..7` names **no process at all**; only `npu-smi` holds `davinci_manager` |
| host | x86_64, up 29 days, load average **33.2 / 38.0 / 37.2**, 7 logged-in users |
| CANN | **8.0 and 8.0.T108 only** -- not the 9.2.0 that Addendum 1's results were measured on |

This inverts 910b's situation. 910b has the permission and the chips are full; ops has the
permission and **the chips are empty**. It is the first host in this survey where the
device side is not the obstacle.

## Its monitoring plane is wedged, which is not the same as its runtime plane

`npu-smi info` returns **no output and exit 124** after 30 s. `dmesg` names the cause:

```
[drv_pcie] [ERROR] [devdrv_sync_non_trans_status_handle 1437]
  Message send finish, no resp. (dev_id=11; msg_type="common_msg_dpmng"; status=1; ret=-38)
[dp_proc_mng] [ERROR] [dp_proc_mng_ioctl_get_mem_stats 108]
  Dp_proc_mng_query_mem_stats msg failed! (ret=-70)
```

Chip 11 does not answer `common_msg_dpmng`, and `npu-smi info` enumerates all sixteen, so
it blocks. The consequence is a pile-up: **ten or more `npu-smi info` processes stuck**,
ages 52 s to 724 s, arriving about one per 50 s, i.e. a monitor looping on a call that never
returns. **They are not mine** -- my own per-chip probes carry `-t`/`-i` arguments and were
reaped by `timeout` -- so they are not mine to stop either. A per-chip census was no better:
all queries tried returned `rc=124`, so the stall is the dcmi/monitoring channel generally
and not chip 11 alone.

**That says nothing yet about `aclInit` / `aclrtSetDevice`.** Those go through a different
channel, and `chip-910`'s own receipts were "measured on ops chips 5 and 14", so this host
has run kernels before. The cheap decisive test -- an ACL probe that opens device 0 and
launches nothing -- is written and unrun, because the route went away first.

### A trap this hit, already written down and hit anyway

The first per-chip probe read `npu-smi info -l | head -12` and then `exit=$?`, which
reported **0** -- `head`'s status, not `npu-smi`'s. Storing the output in a variable first
and reading `$?` immediately showed **124** everywhere. This is the exact trap
`references/TARGETS.md` warns about ("capture the exit code on its own line; `rc=$?` after
a pipe reports the pipe's status"), and reading the pipe's 0 as the tool's 0 would have
reported a healthy monitoring plane on a host whose monitoring plane is dead.

## The route, which is now what blocks the host

`ops` has `ProxyJump laptop`, and `laptop` is `localhost:2422` -- a **reverse tunnel from
the laptop**, not a host. It dropped mid-command:

```
ssh: connect to host localhost port 2422: Connection refused
```

The ssh config's own note on that stanza says a dead tunnel and a revoked key look
identical from here and to check `ssh laptop true` first. Done: also refused, and `lsof
-iTCP:2422` shows **nothing listening**, so it is the tunnel and not the key. Measured
alternatives, all closed:

* 60 retries over 20 minutes, every 20 s: refused every time.
* Direct, `-o ProxyJump=none` to `80.48.5.55:22`: **Operation timed out** -- only the
  laptop can route, as the config says.
* Other fleet members as a substitute jump, so the ProxyJump could be re-pointed:
  **none can route to it.** `/dev/tcp/80.48.5.55/22` times out from `adablue` (`rc=124`),
  and `us-vps-euler` and `yy` both report "cannot reach ops:22". `mini` refuses our key;
  `oracle` refuses it too; `pi`, `james`, `amd` and `onion` are down or unreachable. This
  confirms the config's claim rather than taking it on trust: the laptop is the only route.
* Total polling: **75 minutes** across two waiters (60 attempts at 20 s, then 110 at 30 s),
  plus direct retries. `lsof -nP -iTCP:2422` never showed a listener. Polling was then
  stopped: a tunnel only the laptop can create is not something this end can wait into
  existence.

So the readiness picture is now: **910c closed on a permission we cannot get, 910b2
released, 910b permission-clear but its eight chips full, ops permission-clear with all
sixteen chips free but reachable only through a tunnel that is down.** The nearest thing to
an assessment is ops, and what stands between is a reverse tunnel on a laptop.

---

# Addendum 3: the tunnel came back, and the host still does not answer

Measured 2026-12-09, on resuming. The reverse tunnel is **up** -- `lsof -nP -iTCP:2422` shows
`sshd-session` listening on both loopbacks, and `ssh laptop true` returns "laptop-ok"
(A2503023456AA). So the thing Addendum 2 was waiting on is no longer the blocker.

`ssh ops` still fails, and the failure has moved one hop:

```
debug1: channel_connect_stdio_fwd: 80.48.5.55:22
...
Connection timed out during banner exchange
```

`ProxyJump` accepts the direct-tcpip channel **blind** -- the jump host forwards whether or not the
target answers -- so that message alone does not say where the timeout is. Measured from the jump
host itself, which is the only host with a route:

| from `laptop` | result |
|---|---|
| `ip route get 80.48.5.55` | `via 192.168.192.1 dev eth0 src 192.168.202.94` -- a route exists |
| TCP 80.48.5.55:22, 8 s | **rc=124, timeout** |
| `nc -z -w 5 80.48.5.55 22` | **rc=1** |
| `ping -c 2` | **0 of 2 received** |

So the route is configured and the packets are not coming back: `ops` is unreachable **from the jump
host**, not merely from here, and the tunnel was never the whole story. The nearest host with free
chips is still ops; what stands between is now the target's own reachability from a network that
used to reach it, which is a question for whoever runs that network rather than for a tunnel.

Polling it again was not attempted: the previous wait was 75 minutes, and this addendum is the
measurement that says why that wait could not have succeeded even with a live tunnel.
