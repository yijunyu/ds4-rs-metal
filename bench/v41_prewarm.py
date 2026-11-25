#!/usr/bin/env python3
"""Make one prompt's decode working set resident in the page cache.

The six-shard Coder IQ2_XXS export is ~170 GB and the page cache holds ~104 GB,
so neither a sequential cat nor a prefill leaves a predictable set resident
(rows 212-217). A greedy decode of a fixed prompt routes to a fixed set of
experts, though, and DS4_V41_DUMP_ROUTE writes it out ("pos,layer[,slot],ids").
This reads exactly that: every non-expert tensor in full, plus, for each routed
(layer, expert), its slice of ffn_gate_exps / ffn_up_exps / ffn_down_exps,
with pread in file order.

  python3 bench/v41_prewarm.py [--routes FILE] [--snapshot FILE] [--dry-run]

Measured layout (2026-11-25): experts 66.0 GB, per_layer_token_embd 110.6 GB
(indexed by token id), everything else ~6 GB. The embedding table is what made
a whole-file cat useless: it fills the cache with rows no prompt uses.
"""
import argparse, os, struct, sys, time
from pathlib import Path

TYPE_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, t):
    if t in TYPE_SIZE:
        return f.read(TYPE_SIZE[t])
    if t == 8:
        return read_str(f)
    if t == 9:
        (it,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if it in TYPE_SIZE:
            f.seek(TYPE_SIZE[it] * n, 1)
        else:
            for _ in range(n):
                skip_value(f, it)
        return None
    raise ValueError(f"gguf: unknown kv type {t}")


def tensors(path):
    """[(name, abs_offset)] plus the data end, for one shard."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        (_ver,) = struct.unpack("<I", f.read(4))
        n_t, n_kv = struct.unpack("<QQ", f.read(16))
        align = 32
        for _ in range(n_kv):
            k = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            v = skip_value(f, t)
            if k == "general.alignment" and t == 4:
                (align,) = struct.unpack("<I", v)
        info = []
        for _ in range(n_t):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            f.seek(8 * nd, 1)
            _ty, off = struct.unpack("<IQ", f.read(12))
            info.append((name, off))
        base = (f.tell() + align - 1) // align * align
    size = os.path.getsize(path)
    info.sort(key=lambda x: x[1])
    out = []
    for i, (name, off) in enumerate(info):
        end = info[i + 1][1] if i + 1 < len(info) else size - base
        out.append((name, base + off, end - off))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Volumes/Data/coder/IQ2_XXS")
    ap.add_argument("--routes", help="DS4_V41_DUMP_ROUTE file; without it every expert is read")
    ap.add_argument("--snapshot", help="DS4_V41_PREFIX_DISK snapshot: its prompt tokens pick the per-token rows")
    ap.add_argument("--vocab", type=int, default=129280)
    ap.add_argument("--extra-tokens", type=int, default=0, help="also read rows 0..N-1 (cheap insurance)")
    ap.add_argument("--n-expert", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    want = set()
    for line in (open(a.routes) if a.routes else []):
        p = line.strip().split(",")
        if len(p) < 3:
            continue
        layer = int(p[1])
        ids = p[3:] if len(p) > 3 and len(p) - 3 in (6, 8) and len(p) - 2 not in (6, 8) else p[2:]
        for e in ids:
            if e.strip():
                want.add((layer, int(e)))
    per_layer = {}
    for l, e in want:
        per_layer.setdefault(l, set()).add(e)

    toks = set(range(a.extra_tokens))
    if a.snapshot:
        with open(a.snapshot, "rb") as f:
            if f.read(8) != b"V41SNAP1":
                raise SystemExit(f"{a.snapshot}: not a V4.1 prefill snapshot")
            (n,) = struct.unpack("<Q", f.read(8))
            toks.update(struct.unpack(f"<{n}i", f.read(4 * n)))

    plan = []  # (path, offset, length)
    dense = experts = rows = 0
    for shard in sorted(Path(a.model).glob("*.gguf")):
        for name, off, ln in tensors(shard):
            if "_exps." in name:
                layer = int(name.split(".")[1])
                sl = ln // a.n_expert
                chosen = per_layer.get(layer, ()) if a.routes else range(a.n_expert)
                if not a.routes:
                    plan.append((shard, off, ln))
                    experts += ln
                    continue
                for e in sorted(chosen):
                    plan.append((shard, off + e * sl, sl))
                    experts += sl
            elif name == "per_layer_token_embd.weight":
                # 110 GB indexed by token id; one prompt needs ~1k rows of it.
                rl = ln // a.vocab
                for t in sorted(toks):
                    plan.append((shard, off + t * rl, rl))
                    rows += rl
            else:
                plan.append((shard, off, ln))
                dense += ln
    print(f"prewarm: {'all experts' if not a.routes else f'{len(want)} (layer, expert) pairs'}; "
          f"dense {dense / 1e9:.2f} GB + experts {experts / 1e9:.2f} GB + "
          f"{len(toks)} per-token rows {rows / 1e9:.2f} GB", file=sys.stderr)
    if a.dry_run:
        return
    t = time.perf_counter()
    plan.sort(key=lambda x: (str(x[0]), x[1]))
    chunk = 64 << 20
    fds = {}
    for path, off, ln in plan:
        fd = fds.setdefault(path, os.open(path, os.O_RDONLY))
        end = off + ln
        while off < end:
            n = min(chunk, end - off)
            os.pread(fd, n, off)
            off += n
    dt = time.perf_counter() - t
    tot = dense + experts + rows
    print(f"prewarm: read {tot / 1e9:.2f} GB in {dt:.1f} s ({tot / 1e9 / dt:.2f} GB/s)", file=sys.stderr)


if __name__ == "__main__":
    main()
