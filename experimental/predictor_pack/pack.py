"""Regenerate a predictor from its original BF16 SafeTensors on Apple Silicon."""

import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
DT = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I8": "i1", "U8": "u1", "I32": "<i4"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensors(path):
    with safe_open(path, framework="numpy") as f:
        names = set(f.keys())
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        data = json.loads(f.read(n))
    return {
        k: np.memmap(
            path,
            mode="r",
            offset=n + 8 + v["data_offsets"][0],
            shape=tuple(v["shape"]),
            dtype=DT[v["dtype"]],
        )
        for k, v in data.items()
        if k in names
    }


def save(path, arrays):
    header = {}
    offset = 0
    for key, x in sorted(arrays.items(), key=lambda kv: (-kv[1].itemsize, kv[0])):
        dtype = next(k for k, v in DT.items() if x.dtype == np.dtype(v))
        header[key] = dict(dtype=dtype, shape=x.shape, data_offsets=[offset, offset + x.nbytes])
        offset += x.nbytes
    meta = json.dumps(header, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(meta)) + meta)
        for key in header:
            arrays[key].tofile(f)
    with safe_open(path, framework="numpy") as f:
        if set(f.keys()) != set(arrays):
            raise ValueError("Output validation failed")


def factor(n):
    p = n // (n & -n)
    if p == 1:
        return np.ones((1, 1), np.float32)
    while p <= n:
        q = p - 1
        if q % 4 == 3 and all(q % d for d in range(2, math.isqrt(q) + 1)):
            result = np.eye(p, dtype=np.float32)
            result[0, 1:] = 1
            result[1:, 0] = -1
            chi = np.full(q, -1, np.float32)
            r = np.arange(1, q)
            chi[r * r % q] = 1
            chi[0] = 0
            idx = np.arange(q)
            result[1:, 1:] += chi[(idx[None, :] - idx[:, None]) % q]
            return result
        p *= 2
    raise ValueError(f"Unsupported Hadamard width {n}")


def encoder(tmp, refine=False):
    lib = tmp / "encode.dylib"
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-O3",
            "-std=c++17",
            "-fblocks",
            "-dynamiclib",
            *(["-DREFINE_PACK"] if refine else []),
            HERE / "encode.cpp",
            "-framework",
            "Accelerate",
            "-o",
            lib,
        ],
        check=True,
    )
    fn = ct.CDLL(str(lib)).encode
    ptr = ct.c_void_p
    fn.argtypes = [ptr, ct.c_int, ct.c_int, ptr, ptr, ct.c_int, ptr, ct.c_int, ptr, ptr, ptr]
    fn.restype = ct.c_int
    return fn


def encode(fn, x, sign, lut, bits):
    m, n = x.shape
    if (
        bits not in (3, 4, 5, 6, 8)
        or not 0 < n <= 16384
        or not 0 < m
        or x.dtype != np.uint16
        or not x.flags.c_contiguous
        or n % 32
        or n > 16384
        or m > 1 << 20
        or sign.dtype != np.int8
        or sign.shape != (n,)
        or not sign.flags.c_contiguous
        or lut.dtype != np.float32
        or lut.shape != ((4096 if bits == 3 else 1 << bits),)
        or not np.isfinite(lut).all()
        or not lut.flags.c_contiguous
        or (bits != 3 and not np.all(np.diff(lut) > 0))
    ):
        raise ValueError("Invalid row encoder inputs")
    h = factor(n)
    codes = np.empty((m, n // 32 * bits), np.int32)
    scale = np.empty(m, np.float16)
    stats = np.empty((m, 2), np.float64)
    if not fn(
        x.ctypes.data,
        m,
        n,
        sign.ctypes.data,
        h.ctypes.data,
        len(h),
        lut.ctypes.data,
        bits,
        codes.ctypes.data,
        scale.ctypes.data,
        stats.ctypes.data,
    ):
        raise ValueError("Invalid weight or unrepresentable scale")
    power, loss = stats.sum(0)
    return codes, scale, float(loss / power) if power else 0.0


def signs(n, seed):
    return np.random.default_rng(seed).choice(np.array([-1, 1], np.int8), size=n)


def dense_pack(fn, kind, src, out, luts, bits):
    file = "mtp.safetensors" if kind == "dspark" else "model.safetensors"
    weights = tensors(src / file)
    if len(weights) != {"dspark": 54, "dflash2": 81}[kind] or any(
        x.dtype != np.uint16 for x in weights.values()
    ):
        raise ValueError(f"Expected original Inkling-2-Mini {kind} BF16 weights")
    doc = {"format": "lamq-1", "matrices": {}, "tables": {}, "dense weights": 0}
    arrays = {}
    errors = {}
    for i, (key, x) in enumerate(sorted(weights.items())):
        if x.ndim != 2 or x.size < 1 << 18 or x.shape[-1] % 32:
            arrays[key] = x
            doc["dense weights"] += x.size
            continue
        seed = 1000 + i
        sign = signs(x.shape[1], seed)
        codes, scale, errors[key] = encode(fn, x, sign, luts[f"lm{bits}"], bits)
        doc["matrices"][key] = dict(bits=bits, shape=x.shape, out_rot=False, in_seed=seed)
        arrays[key + ".codes"] = codes
        arrays[key + ".scales"] = scale
        arrays[key + ".s_in"] = sign
    save(out / "model.safetensors", arrays)
    (out / "lamq.json").write_text(json.dumps(doc, indent=2))
    shutil.copyfile(src / "config.json", out / "config.json")
    return src / file, errors


def mtp(fn, source, out, template):
    weights = tensors(source)
    if (
        digest(template / "layer_00_meta.json")
        != "8a156a7717da3a8dca288a53b2fc741b4e4bd7f021108e11db6343cb611e6408"
    ):
        raise ValueError("Expected the tested Qwen4 MTP layout")
    if len(weights) != 31 or any(v.dtype != np.uint16 for v in weights.values()):
        raise ValueError("Expected the 31 original BF16 MTP tensors")
    meta = json.loads((template / "layer_00_meta.json").read_text())
    luts = tensors(template / "luts.safetensors")
    packed, steer, errors = {}, {}, {}
    for key in meta["steering_dtypes"]:
        x = weights.pop(key)
        if x.ndim == 1 and not key.startswith("mtp.hyper_connection_mixer."):
            x = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        steer[key] = x
    for i, (key, info) in enumerate(sorted(meta["linears"].items())):
        x = weights.pop("mtp.layers.0." + key + ".weight")
        if list(x.shape) != info["shape"] or info["fmt"] != "lm8" or info["out_rot"]:
            raise ValueError(key)
        sign = signs(x.shape[1], 1000 + i)
        codes, scale, errors[key] = encode(fn, x, sign, luts["lm8"], 8)
        prefix = "lin." + key + "."
        packed[prefix + "codes"] = codes.view(np.uint8)
        packed[prefix + "scales"] = scale
        packed[prefix + "s_in"] = sign
    for side, name, m, n in [("gu", "gate_up", 1024, 2048), ("dn", "down", 2048, 512)]:
        x = weights.pop("mtp.layers.0.mlp.experts." + name + "_proj")
        if x.shape != (256, m, n):
            raise ValueError(name)
        prefix = "exp." + side + "."
        ids = np.arange(256, dtype=np.int32)
        packed[prefix + "slot"] = packed[prefix + "rtr3.eids"] = ids
        packed[prefix + "fmt"] = np.full(256, 2, np.uint8)
        sign = signs(n, 2048 + n)
        if side == "gu":
            packed[prefix + "s_in"] = sign
        else:
            packed[prefix + "rtr3.s_in_bits"] = np.tile(
                np.packbits(sign > 0, bitorder="little"), (256, 1)
            )
        codes, scale, errors[side] = encode(fn, x.reshape(-1, n), sign, luts["rtr3"], 3)
        packed[prefix + "rtr3.codes"] = codes.reshape(256, m, -1)
        packed[prefix + "rtr3.scales"] = scale.reshape(256, m)
        print(side, errors[side], flush=True)
    if weights:
        raise ValueError("Unconsumed MTP tensors")
    for file, arrays in [("layer_00_packed.safetensors", packed), ("steering.safetensors", steer)]:
        save(out / file, arrays)
    for file in ("layer_00_meta.json", "luts.safetensors"):
        shutil.copyfile(template / file, out / file)
    files = {f.name: dict(bytes=f.stat().st_size, sha256=digest(f)) for f in out.iterdir()}
    manifest = dict(
        format="qwen4-mtp-1",
        base_model="Qwen/Qwen4-35B-A3B",
        tier="rtr3",
        tensor_count=31,
        files=files,
        calibration=None,
        weight_bytes=sum(x["bytes"] for x in files.values()) - files["layer_00_meta.json"]["bytes"],
        source_weight_bytes=1717249536,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return source, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["mtp", "dspark", "dflash2"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--tables", type=Path, required=True, help="MTP template directory or LAMQ LUT SafeTensors"
    )
    parser.add_argument("--bits", type=int, choices=[4, 5, 6, 8])
    parser.add_argument("--refine", action="store_true", help="Compare RTR3 beams 4 and 8 and fit row scales")
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.kind == "mtp" and a.bits:
        parser.error("Qwen4 MTP uses RTR3 with LM8 dense weights")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        fn = encoder(Path(tmp), a.refine)
        out = Path(tmp) / "pack"
        out.mkdir()
        if a.kind == "mtp":
            source, errors = mtp(fn, a.source, out, a.tables)
        else:
            source, errors = dense_pack(fn, a.kind, a.source, out, tensors(a.tables), a.bits or 6)
        report = dict(
            kind=a.kind,
            refined=a.refine,
            source_sha256=digest(source),
            source_bytes=source.stat().st_size,
            serialized_bytes=sum(p.stat().st_size for p in out.iterdir()),
            relative_squared_error=errors,
            tables_sha256=digest(a.tables / "luts.safetensors" if a.kind == "mtp" else a.tables),
        )
        (out / "pack_report.json").write_text(json.dumps(report, indent=2))
        out.rename(a.out)
        print(a.kind, report["serialized_bytes"], len(errors), max(errors.values()))


if __name__ == "__main__":
    main()
