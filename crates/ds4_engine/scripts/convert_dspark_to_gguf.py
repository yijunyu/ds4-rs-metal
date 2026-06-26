#!/usr/bin/env python3
"""Convert the DeepSeek-V4-Flash-DSpark *module* (safetensors) → a single F16 GGUF
that `ds4_engine::dspark::DsparkWeights::from_gguf` loads for the CPU oracle path.

The DSpark drafter = **3 MTP stages `mtp.{0,1,2}.*`**, each a full DeepSeek-V4 block.
They ship in 3 shards (`model-00046/47/48-of-00048.safetensors`) with NO
`model.safetensors.index.json` — each shard self-lists its own `mtp.N.*` tensors.

This writer emits every tensor under its REAL `mtp.N.*` name (NO prefix stripping —
that is exactly what the Rust loader's `dspark_tensor_names()` resolves) as **F16,
fully dequantized**. The loader then sees `QTensor.scale == None` and treats the F16
weight as already-dequantized (F16→f32 in the oracle). We therefore bake every block
scale into the weight and DO NOT write the `.scale` siblings.

Source dtypes handled (observed in the real checkpoint, see `inference/{kernel,convert}.py`):
  • F8_E4M3  weight + F8_E8M0 `.scale`  → 128×128-block FP8 dequant  (MLA attn, main_proj,
                                          shared_experts).
  • I8       weight + F8_E8M0 `.scale`  → **packed FP4 (e2m1fn_x2)**: each int8 byte holds
                                          TWO FP4 values (low,high nibble); logical in-dim is
                                          2× the stored width, with a per-row × 32-col E8M0
                                          scale grid (routed `ffn.experts.*`).
  • BF16 / F32 / F16                    → straight cast to F16.

Dequant math (cross-checked against `inference/kernel.py` + `inference/convert.py`):
  E8M0 scale byte b  →  2^(b-127)        (kernel.py fast_pow2: reinterpret((x+127)<<23);
                                          E8M0 is exponent-only, bias 127. b==0xFF → 0.)
  FP8-E4M3 byte      →  IEEE 1-4-3, bias 7, no Inf, 0x7F/0xFF = NaN.
  FP4-E2M1 nibble    →  convert.py FP4_TABLE[nibble].
  FP8 weight value   =  fp8(byte)        * E8M0_scale[block]      (kernel.py fp8_gemm).
  FP4 weight value   =  FP4_TABLE[nibble] * E8M0_scale[row, col//32]  (convert.py
                        cast_e2m1fn_to_e4m3fn: (x*offset)*scale_max = x*scale).

Usage:
  convert_dspark_to_gguf.py <dir_or_safetensors> <out.gguf>          # all-F16
  convert_dspark_to_gguf.py --q8 <dir_or_safetensors> <out.gguf>     # matvec weights → Q8_0
  convert_dspark_to_gguf.py --selftest          # synth → convert → reload, no model

With `--q8` the big MATVEC operands (attn wq_a/wq_b/wkv/wo_a/wo_b, ffn gate.weight,
experts/shared w1/w2/w3, mtp.0 main_proj, mtp.2 markov_w2) are re-quantized to GGUF
`block_q8_0` (per-32 f16 scale = amax/127 + 32×int8) where `d_out % 2 == 0 and
d_in % 32 == 0`; everything else (norms, attn_sink, gate.bias, hc_*, markov_w1,
confidence proj) stays F16. ~3× smaller than the F16 GGUF. The Rust loader keys on the
GGUF `Q8_0` tensor type and feeds the raw blocks to `KernelDispatcher::matvec_q8`.
"""
import glob
import json
import os
import struct
import sys

import numpy as np

# ── DSpark module constants (mirror ds4_engine::dspark::consts) ──────────────
N_MTP_LAYERS = 3
N_EXPERTS = 256
BLOCK_SIZE = 5          # γ — dspark_block_size
MARKOV_RANK = 256       # r — dspark_markov_rank
NOISE_TOKEN_ID = 128799 # dspark_noise_token_id (the "mask")
HC_MULT = 4

# convert.py FP4_TABLE (e2m1fn: low nibble = sign 0 / high bit = sign 1).
FP4_TABLE = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


# ── tensor-name set: HARD MIRROR of dspark.rs::dspark_tensor_names() ─────────
# Pinned to the Rust loader (the source of truth). `n_experts` is parameterised so
# --selftest can synth a tiny module; the real conversion uses N_EXPERTS=256.
def dspark_tensor_names(n_experts=N_EXPERTS):
    names = []
    for i in range(N_MTP_LAYERS):
        p = f"mtp.{i}"
        names += [
            f"{p}.attn.wq_a.weight", f"{p}.attn.wq_b.weight", f"{p}.attn.wkv.weight",
            f"{p}.attn.wo_a.weight", f"{p}.attn.wo_b.weight",
            f"{p}.attn.q_norm.weight", f"{p}.attn.kv_norm.weight", f"{p}.attn.attn_sink",
            f"{p}.attn_norm.weight", f"{p}.ffn_norm.weight",
            f"{p}.ffn.gate.weight", f"{p}.ffn.gate.bias",
        ]
        for e in range(n_experts):
            names += [
                f"{p}.ffn.experts.{e}.w1.weight",
                f"{p}.ffn.experts.{e}.w2.weight",
                f"{p}.ffn.experts.{e}.w3.weight",
            ]
        names += [
            f"{p}.ffn.shared_experts.w1.weight",
            f"{p}.ffn.shared_experts.w2.weight",
            f"{p}.ffn.shared_experts.w3.weight",
        ]
        for hc in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale",
                   "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
            names.append(f"{p}.{hc}")
    # mtp.0 extras
    names += ["mtp.0.main_proj.weight", "mtp.0.main_norm.weight"]
    # mtp.2 extras (last stage)
    names += [
        "mtp.2.norm.weight",
        "mtp.2.markov_head.markov_w1.weight",
        "mtp.2.markov_head.markov_w2.weight",
        "mtp.2.confidence_head.proj.weight",
        "mtp.2.hc_head_base", "mtp.2.hc_head_fn", "mtp.2.hc_head_scale",
    ]
    return names


# ── dtype decoders ───────────────────────────────────────────────────────────
_E4M3 = None
def e4m3_table():
    """256-entry FP8 E4M3 → f32 lookup (1-4-3, bias 7, no inf, NaN=S1111111)."""
    global _E4M3
    if _E4M3 is not None:
        return _E4M3
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b >> 7) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            val = s * (m / 8.0) * (2.0 ** -6)          # subnormal
        elif e == 0xF and m == 0x7:
            val = np.nan                                # the single NaN
        else:
            val = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        t[b] = val
    _E4M3 = t
    return t


def e8m0_decode(u8):
    """UE8M0 scale bytes → f32, value = 2^(byte-127); 0xFF → 0 (mirrors Rust ue8m0_scale)."""
    b = np.asarray(u8, dtype=np.uint8)
    val = np.exp2((b.astype(np.int32) - 127).astype(np.float64))
    val[b == 255] = 0.0
    return val.astype(np.float32)


def block_dequant(weight_f32, scale_f32):
    """Broadcast a per-block scale grid `[sr, sc]` over a weight `[R, C]` and multiply.
    Block size is derived as (R//sr, C//sc): 128×128 for FP8, 1×32 for FP4 experts."""
    r, c = weight_f32.shape
    sr, sc = scale_f32.shape
    br, bc = r // sr, c // sc
    full = np.repeat(np.repeat(scale_f32, br, axis=0), bc, axis=1)
    return weight_f32 * full[:r, :c]


# ── q8_0 re-quantization (matvec weights, --q8) ──────────────────────────────
# GGUF `block_q8_0`: per 32 contiguous weights of a torch row → 34 B = f16 scale
# (amax/127) + 32×int8 round(w/scale). We quantize over the torch IN-dim (the last
# axis of the [d_out, d_in] array = the matvec row), matching the Rust
# `KernelDispatcher::matvec_q8` block layout (row-major [d_out, d_in]).
def quantize_q8_0(arr):
    """f32 `[R, C]` (C % 32 == 0) → uint8 `[R, (C//32)*34]` block_q8_0 bytes."""
    R, C = arr.shape
    assert C % 32 == 0, f"q8_0 needs in-dim {C} % 32 == 0"
    nb = C // 32
    a = arr.reshape(R, nb, 32).astype(np.float32)
    amax = np.max(np.abs(a), axis=2)                       # [R, nb]
    d = amax / 127.0
    out = np.empty((R, nb, 34), dtype=np.uint8)
    s16 = d.astype(np.float16).view(np.uint16)             # f16 scale bits
    out[:, :, 0] = (s16 & 0xFF).astype(np.uint8)
    out[:, :, 1] = (s16 >> 8).astype(np.uint8)
    id_ = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)[:, :, None]
    q = np.clip(np.rint(a * id_), -128, 127).astype(np.int8).view(np.uint8)
    out[:, :, 2:] = q
    return out.reshape(R, nb * 34)


def dequant_q8_0(buf, R, C):
    """Inverse of `quantize_q8_0` (selftest only): uint8 `[R,(C//32)*34]` → f32 `[R,C]`."""
    nb = C // 32
    b = buf.reshape(R, nb, 34)
    sc = (b[:, :, 0].astype(np.uint16) | (b[:, :, 1].astype(np.uint16) << 8)).view(np.float16).astype(np.float32)
    q = b[:, :, 2:].view(np.int8).astype(np.float32)
    return (q * sc[:, :, None]).reshape(R, C)


import re as _re
_Q8_MATVEC_RE = [
    _re.compile(r"^mtp\.\d+\.attn\.(wq_a|wq_b|wkv|wo_a|wo_b)\.weight$"),
    _re.compile(r"^mtp\.\d+\.ffn\.gate\.weight$"),
    _re.compile(r"^mtp\.\d+\.ffn\.experts\.\d+\.(w1|w2|w3)\.weight$"),
    _re.compile(r"^mtp\.\d+\.ffn\.shared_experts\.(w1|w2|w3)\.weight$"),
]
_Q8_MATVEC_EXACT = {"mtp.0.main_proj.weight", "mtp.2.markov_head.markov_w2.weight"}


def is_q8_matvec_name(name):
    """True iff `name` is a DSpark MATVEC operand the Rust draft block routes through
    `DraftWeight::mv` (q8-able). NOT: norms, attn_sink, gate.bias, hc_*, markov_w1
    (embedding lookup), confidence_head.proj (d_out=1), q/kv_norm."""
    if name in _Q8_MATVEC_EXACT:
        return True
    return any(p.match(name) for p in _Q8_MATVEC_RE)


def should_q8(name, shape):
    """q8 only matvec operands whose torch `[d_out, d_in]` satisfies the kernel
    constraints `d_out % 2 == 0 and d_in % 32 == 0` (else keep F16)."""
    return (
        is_q8_matvec_name(name)
        and len(shape) == 2
        and shape[0] % 2 == 0
        and shape[1] % 32 == 0
    )


# ── self-contained safetensors reader (numpy lacks bf16/fp8) ─────────────────
def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr, 8 + n


def read_raw(path, info, data_start):
    s, e = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + s)
        return f.read(e - s)


def load_logical_f32(path, info, data_start):
    """Decode a non-quantized (or bare quantized-weight) tensor to a logical f32 array.
    For F8_E4M3 / I8 this returns the per-element decoded values WITHOUT the block scale
    (FP4 also unpacks the nibbles, doubling the last dim); the caller applies the scale."""
    dt = info["dtype"]
    shape = list(info["shape"])
    raw = read_raw(path, info, data_start)
    if dt == "F32":
        return np.frombuffer(raw, "<f4").astype(np.float32).reshape(shape)
    if dt == "F16":
        return np.frombuffer(raw, "<f2").astype(np.float32).reshape(shape)
    if dt == "BF16":
        u = np.frombuffer(raw, "<u2").astype(np.uint32)
        return (u << 16).view(np.float32).reshape(shape)
    if dt in ("F8_E4M3", "FP8_E4M3"):
        idx = np.frombuffer(raw, np.uint8)
        return e4m3_table()[idx].reshape(shape)
    if dt == "I8":
        # packed FP4 e2m1fn_x2: 2 FP4 values per byte → logical last-dim ×2.
        u = np.frombuffer(raw, np.uint8).reshape(shape)
        low = u & 0x0F
        high = (u >> 4) & 0x0F
        out = np.empty((shape[0], shape[1] * 2), dtype=np.float32)
        out[:, 0::2] = FP4_TABLE[low]
        out[:, 1::2] = FP4_TABLE[high]
        return out
    raise ValueError(f"{info.get('__name__', '?')}: unsupported dtype {dt}")


# ── locate every module tensor across the (un-indexed) shard set ─────────────
def build_index(src):
    """Return {tensor_name: (path, info)} and {path: (header, data_start)}.
    A dir with no index.json is scanned shard-by-shard via each file's own header."""
    files, out = {}, {}
    if os.path.isdir(src):
        shards = sorted(glob.glob(os.path.join(src, "*.safetensors")))
        if not shards:
            sys.exit(f"no *.safetensors in {src}")
        for p in shards:
            hdr, ds = st_header(p)
            files[p] = (hdr, ds)
            for n, info in hdr.items():
                if n != "__metadata__":
                    out[n] = (p, info)
    else:
        hdr, ds = st_header(src)
        files[src] = (hdr, ds)
        out = {n: (src, info) for n, info in hdr.items() if n != "__metadata__"}
    return out, files


def load_tensor_f32(name, name_info, files):
    """Fully dequantize one named weight to a contiguous f32 array (scale baked in)."""
    path, info = name_info[name]
    info = dict(info, __name__=name)
    _, data_start = files[path]
    arr = load_logical_f32(path, info, data_start)
    if info["dtype"] in ("F8_E4M3", "FP8_E4M3", "I8"):
        sc_name = name[: -len(".weight")] + ".scale" if name.endswith(".weight") else None
        if sc_name and sc_name in name_info:
            sp, si = name_info[sc_name]
            _, sds = files[sp]
            scale = e8m0_decode(np.frombuffer(read_raw(sp, si, sds), np.uint8)
                                ).reshape(si["shape"])
            arr = block_dequant(arr, scale)
        else:
            raise SystemExit(f"[dspark] {name}: {info['dtype']} weight missing `.scale` sibling")
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_tensor_f16(name, name_info, files):
    """Fully dequantize one named weight to a contiguous F16 array (scale baked in)."""
    return np.ascontiguousarray(load_tensor_f32(name, name_info, files), dtype=np.float16)


def convert(src, out_path, n_experts=N_EXPERTS, use_temp_file=True, q8=False):
    name_info, files = build_index(src)
    from gguf import GGUFWriter
    from gguf.constants import GGMLQuantizationType
    w = GGUFWriter(out_path, arch="dspark", use_temp_file=use_temp_file)
    w.add_uint32("dspark.block_size", BLOCK_SIZE)
    w.add_uint32("dspark.markov_rank", MARKOV_RANK)
    w.add_uint32("dspark.n_mtp_layers", N_MTP_LAYERS)
    w.add_uint32("dspark.n_experts", n_experts)
    w.add_uint32("dspark.hc_mult", HC_MULT)
    w.add_uint32("dspark.noise_token_id", NOISE_TOKEN_ID)

    want = dspark_tensor_names(n_experts)
    missing, written, n_q8, n_f16 = [], 0, 0, 0
    for name in want:
        if name not in name_info:
            missing.append(name)
            continue
        if q8:
            arr32 = load_tensor_f32(name, name_info, files)
            if should_q8(name, arr32.shape):
                R, C = arr32.shape
                qbytes = quantize_q8_0(arr32)  # uint8 [R, (C//32)*34]
                w.add_tensor(name, qbytes, raw_shape=[R, (C // 32) * 34],
                             raw_dtype=GGMLQuantizationType.Q8_0)
                n_q8 += 1
            else:
                w.add_tensor(name, np.ascontiguousarray(arr32, dtype=np.float16))
                n_f16 += 1
        else:
            w.add_tensor(name, load_tensor_f16(name, name_info, files))
            n_f16 += 1
        written += 1
        if written % 256 == 0:
            print(f"[dspark]  …converted {written}/{len(want)} tensors "
                  f"(q8={n_q8}, f16={n_f16})", flush=True)
    if missing:
        sys.exit(f"[dspark] MISSING {len(missing)} module tensors (first 8): {missing[:8]}")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    sz = os.path.getsize(out_path)
    print(f"[dspark] wrote {written} tensors ({n_q8} Q8_0 matvec + {n_f16} F16) → "
          f"{out_path} ({sz/1e9:.2f} GB)")
    return written


# ── selftest: synth a tiny module under REAL names, convert, reload, verify ──
def _pack_bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16).tobytes()


def _write_safetensors(path, tensors):
    """tensors: {name: (dtype_str, np.ndarray-of-raw-bytes-source)}. Values already in the
    storage dtype's natural numpy form (uint8 for F8_*/I8, float32 for F32, etc.)."""
    hdr, blob, off = {}, bytearray(), 0
    for n, (dt, a) in tensors.items():
        if dt == "F32":
            b = a.astype("<f4").tobytes()
        elif dt == "BF16":
            b = _pack_bf16(a)
        elif dt in ("F8_E4M3", "F8_E8M0", "I8"):
            b = a.astype(np.uint8).tobytes()
        else:
            raise ValueError(dt)
        hdr[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blob += b
        off += len(b)
    hj = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(blob)


def _synth_module(path, n_experts):
    """Tiny stand-in carrying every dtype under the real mtp.* names.
    Also embeds a KNOWN expert-0 w1 (FP4) + a KNOWN FP8 wq_a for numeric checks."""
    d, dl = 8, 4          # hidden, lora-ish dims (small, divisible)
    inter_st = 4          # stored int8 width for experts → logical 8
    rng = np.random.default_rng(0)
    e4m3 = e4m3_table()
    # E4M3 bytes whose decode is finite & non-NaN (avoid 0x7F/0xFF):
    good_e4m3 = np.array([b for b in range(256) if np.isfinite(e4m3[b])], dtype=np.uint8)

    def fp8(shape):  # random valid F8_E4M3 bytes
        return good_e4m3[rng.integers(0, len(good_e4m3), size=shape)]

    def e8m0(shape):  # scale bytes near 2^0 (120..130)
        return rng.integers(120, 131, size=shape).astype(np.uint8)

    def i8(shape):    # random packed-FP4 bytes
        return rng.integers(0, 256, size=shape).astype(np.uint8)

    t = {}
    # KNOWN check tensors (overwritten below into mtp.0 expert0.w1 + attn.wq_a):
    known_w1 = np.array([[0x10, 0x71]], dtype=np.uint8)        # logical [0,0.5, 0.5,6.0]
    known_w1_scale = np.array([[128, 125]], dtype=np.uint8)    # 2.0, 0.25 (per 1-col block)
    known_wqa = np.array([[0x38, 0x38, 0x38, 0x38]], dtype=np.uint8)  # all 1.0 (e4m3)
    known_wqa_scale = np.array([[127]], dtype=np.uint8)        # 1.0

    for i in range(N_MTP_LAYERS):
        p = f"mtp.{i}"
        for (nm, sh) in [("attn.wq_a", (d, d)), ("attn.wq_b", (d, d)),
                         ("attn.wkv", (d, d)), ("attn.wo_a", (d, d)), ("attn.wo_b", (d, d))]:
            t[f"{p}.{nm}.weight"] = ("F8_E4M3", fp8(sh))
            t[f"{p}.{nm}.scale"] = ("F8_E8M0", e8m0((sh[0] // 4, sh[1] // 4)))
        t[f"{p}.attn.q_norm.weight"] = ("BF16", rng.standard_normal(d).astype(np.float32))
        t[f"{p}.attn.kv_norm.weight"] = ("BF16", rng.standard_normal(d).astype(np.float32))
        t[f"{p}.attn.attn_sink"] = ("F32", rng.standard_normal(d).astype(np.float32))
        t[f"{p}.attn_norm.weight"] = ("BF16", rng.standard_normal(d).astype(np.float32))
        t[f"{p}.ffn_norm.weight"] = ("BF16", rng.standard_normal(d).astype(np.float32))
        t[f"{p}.ffn.gate.weight"] = ("BF16", rng.standard_normal((4, d)).astype(np.float32))
        t[f"{p}.ffn.gate.bias"] = ("F32", rng.standard_normal(4).astype(np.float32))
        for e in range(n_experts):
            for wn in ("w1", "w2", "w3"):
                t[f"{p}.ffn.experts.{e}.{wn}.weight"] = ("I8", i8((d, inter_st)))
                # per-row × 2-col scale grid (logical cols = 8 → block=4)
                t[f"{p}.ffn.experts.{e}.{wn}.scale"] = ("F8_E8M0", e8m0((d, 2)))
        for wn in ("w1", "w2", "w3"):
            t[f"{p}.ffn.shared_experts.{wn}.weight"] = ("F8_E4M3", fp8((d, d)))
            t[f"{p}.ffn.shared_experts.{wn}.scale"] = ("F8_E8M0", e8m0((d // 4, d // 4)))
        for hc in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale",
                   "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
            sh = (3,) if hc.endswith("scale") else ((4,) if hc.endswith("base") else (4, 6))
            t[f"{p}.{hc}"] = ("F32", rng.standard_normal(sh).astype(np.float32))
    t["mtp.0.main_proj.weight"] = ("F8_E4M3", fp8((d, 3 * d)))
    t["mtp.0.main_proj.scale"] = ("F8_E8M0", e8m0((d // 4, 3 * d // 4)))
    t["mtp.0.main_norm.weight"] = ("BF16", rng.standard_normal(d).astype(np.float32))
    t["mtp.2.norm.weight"] = ("BF16", rng.standard_normal(d).astype(np.float32))
    t["mtp.2.markov_head.markov_w1.weight"] = ("BF16", rng.standard_normal((4, 3)).astype(np.float32))
    t["mtp.2.markov_head.markov_w2.weight"] = ("BF16", rng.standard_normal((4, 3)).astype(np.float32))
    t["mtp.2.confidence_head.proj.weight"] = ("F32", rng.standard_normal(d + 3).astype(np.float32))
    t["mtp.2.hc_head_base"] = ("F32", rng.standard_normal(4).astype(np.float32))
    t["mtp.2.hc_head_fn"] = ("F32", rng.standard_normal((4, 4 * d)).astype(np.float32))
    t["mtp.2.hc_head_scale"] = ("F32", rng.standard_normal(1).astype(np.float32))

    # plant the KNOWN tensors for the numeric round-trip check
    t["mtp.0.ffn.experts.0.w1.weight"] = ("I8", known_w1)
    t["mtp.0.ffn.experts.0.w1.scale"] = ("F8_E8M0", known_w1_scale)
    t["mtp.0.attn.wq_a.weight"] = ("F8_E4M3", known_wqa)
    t["mtp.0.attn.wq_a.scale"] = ("F8_E8M0", known_wqa_scale)

    _write_safetensors(path, t)
    # expected dequants (FP4: nibble*scale per 1-col block of width 1 logical→ here block=1)
    exp_w1 = np.array([[0.0 * 2.0, 0.5 * 2.0, 0.5 * 0.25, 6.0 * 0.25]], dtype=np.float32)
    exp_wqa = np.full((1, 4), 1.0, dtype=np.float32)
    return exp_w1, exp_wqa


def _unit_checks():
    # E8M0
    assert np.allclose(e8m0_decode(np.array([127, 128, 125], np.uint8)), [1.0, 2.0, 0.25])
    assert e8m0_decode(np.array([255], np.uint8))[0] == 0.0
    # E4M3: byte 0x38 = exp7,mant0 = 1.0
    assert e4m3_table()[0x38] == 1.0
    # FP4 table landmarks
    assert FP4_TABLE[1] == 0.5 and FP4_TABLE[7] == 6.0 and FP4_TABLE[9] == -0.5
    # FP4 unpack of byte 0x71 → [low=1→0.5, high=7→6.0]; × scale 2.0 → [1.0, 12.0]
    u = np.array([[0x71]], np.uint8)
    low, high = u & 0xF, (u >> 4) & 0xF
    fp4 = np.empty((1, 2), np.float32)
    fp4[:, 0::2], fp4[:, 1::2] = FP4_TABLE[low], FP4_TABLE[high]
    assert np.allclose(fp4 * 2.0, [[1.0, 12.0]]), fp4 * 2.0
    print("[selftest] unit checks OK (E8M0 / E4M3 / FP4 dequant numerics)")


def _q8_checks():
    """q8_0 predicate + write→read→dequant round-trip (the --q8 path)."""
    # predicate: matvec operands @ qualifying shapes → True; everything else → False.
    assert should_q8("mtp.0.attn.wq_a.weight", (1024, 4096))
    assert should_q8("mtp.1.ffn.experts.7.w2.weight", (4096, 2048))
    assert should_q8("mtp.0.ffn.shared_experts.w3.weight", (2048, 4096))
    assert should_q8("mtp.0.main_proj.weight", (4096, 12288))
    assert should_q8("mtp.2.markov_head.markov_w2.weight", (129280, 256))
    # NOT q8: norms / sink / gate.bias / hc_* / markov_w1 (lookup) / confidence (d_out=1).
    assert not should_q8("mtp.0.attn_norm.weight", (4096,))
    assert not should_q8("mtp.0.attn.attn_sink", (64,))
    assert not should_q8("mtp.0.ffn.gate.bias", (256,))
    assert not should_q8("mtp.2.markov_head.markov_w1.weight", (129280, 256))
    assert not should_q8("mtp.2.confidence_head.proj.weight", (4100,))
    assert not should_q8("mtp.0.hc_attn_fn", (24, 6))
    # shape guards: odd d_out OR in-dim not %32 ⇒ keep F16 even for a matvec name.
    assert not should_q8("mtp.0.attn.wq_a.weight", (3, 64))      # d_out odd
    assert not should_q8("mtp.0.attn.wq_a.weight", (64, 48))     # d_in % 32 != 0

    # round-trip: quantize a known f32 → GGUF Q8_0 → read back → dequant within q8 grain.
    import tempfile
    from gguf import GGUFWriter, GGUFReader
    from gguf.constants import GGMLQuantizationType
    R, C = 6, 96  # d_out even, d_in % 32 == 0
    rng = np.random.default_rng(7)
    arr = (rng.standard_normal((R, C)) * 0.5).astype(np.float32)
    qbytes = quantize_q8_0(arr)
    assert qbytes.shape == (R, (C // 32) * 34)
    tmp = tempfile.mkdtemp()
    gg = os.path.join(tmp, "q8.gguf")
    w = GGUFWriter(gg, arch="dspark", use_temp_file=False)
    w.add_tensor("mtp.0.attn.wq_a.weight", qbytes, raw_shape=[R, (C // 32) * 34],
                 raw_dtype=GGMLQuantizationType.Q8_0)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    r = GGUFReader(gg)
    t = r.tensors[0]
    assert t.tensor_type == GGMLQuantizationType.Q8_0, t.tensor_type
    # GGUF stores dims reversed: logical [R, C] → file shape [C, R].
    assert list(int(x) for x in t.shape) == [C, R], list(t.shape)
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    assert raw.size == R * (C // 32) * 34, raw.size
    deq = dequant_q8_0(raw, R, C)
    grain = np.max(np.abs(arr)) / 127.0  # half-LSB of the coarsest block ≈ amax/127
    err = float(np.max(np.abs(deq - arr)))
    assert err <= grain, f"q8 round-trip err {err} > granularity {grain}"
    print(f"[selftest] q8_0 round-trip OK: predicate + write→read→dequant "
          f"max|Δ|={err:.4e} ≤ granularity {grain:.4e}")


def selftest():
    import tempfile
    _unit_checks()
    _q8_checks()

    # name-mirror gate: the full 256-expert list must have the landmarks + count the Rust
    # loader test (`loader_targets_real_tensor_names`) asserts.
    full = dspark_tensor_names(N_EXPERTS)
    fs = set(full)
    for nm in ("mtp.0.attn.wq_a.weight", "mtp.0.attn.attn_sink", "mtp.0.main_proj.weight",
               "mtp.0.ffn.experts.255.w3.weight", "mtp.2.markov_head.markov_w1.weight",
               "mtp.2.confidence_head.proj.weight", "mtp.2.hc_head_scale"):
        assert nm in fs, f"name mirror missing {nm}"
    assert "embed.weight" not in fs and "head.weight" not in fs
    assert "mtp.1.main_proj.weight" not in fs and "mtp.1.markov_head.markov_w1.weight" not in fs
    w1cnt = sum(1 for n in full if n.endswith(".w1.weight") and ".experts." in n)
    assert w1cnt == N_MTP_LAYERS * N_EXPERTS, w1cnt
    print(f"[selftest] name mirror OK ({len(full)} tensors, {w1cnt} expert-w1 = 3×256)")

    # pipeline: synth tiny module (2 experts) covering every dtype → convert → reload.
    n_exp = 2
    tmp = tempfile.mkdtemp()
    st = os.path.join(tmp, "dspark.safetensors")
    gg = os.path.join(tmp, "dspark.gguf")
    exp_w1, exp_wqa = _synth_module(st, n_exp)
    convert(st, gg, n_experts=n_exp, use_temp_file=False)

    from gguf import GGUFReader
    r = GGUFReader(gg)
    got = {t.name for t in r.tensors}
    want = set(dspark_tensor_names(n_exp))
    assert want <= got, f"GGUF missing {sorted(want - got)[:8]}"
    assert got == want, f"GGUF has unexpected tensors {sorted(got - want)[:8]}"
    # no .scale leaked into the GGUF (scales are baked into the F16 weights)
    assert not any(n.endswith(".scale") for n in got)

    # numeric round-trip: the KNOWN FP4 expert + FP8 attn weight dequant to expected f32.
    by_name = {t.name: t for t in r.tensors}
    got_w1 = np.asarray(by_name["mtp.0.ffn.experts.0.w1.weight"].data, np.float16).astype(np.float32)
    got_wqa = np.asarray(by_name["mtp.0.attn.wq_a.weight"].data, np.float16).astype(np.float32)
    assert np.allclose(got_w1.reshape(exp_w1.shape), exp_w1, atol=1e-3), (got_w1, exp_w1)
    assert np.allclose(got_wqa.reshape(exp_wqa.shape), exp_wqa, atol=1e-3), (got_wqa, exp_wqa)
    print(f"[selftest] numeric round-trip OK: FP4 expert {exp_w1.ravel().tolist()}, "
          f"FP8 wq_a all-1.0")
    print(f"[selftest] OK — {len(got)} tensors round-tripped synth→GGUF under the real "
          f"mtp.* names. GGUF at {gg}")
    print(f"SYNTH_GGUF={gg}")  # for the Rust round-trip step (n_experts=2; loader wants 256)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--selftest"]:
        selftest()
    else:
        q8 = "--q8" in args
        rest = [a for a in args if a != "--q8"]
        if len(rest) == 2:
            convert(rest[0], rest[1], q8=q8)
        else:
            print(__doc__)
            sys.exit(1)
