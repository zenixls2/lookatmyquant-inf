"""Decode sampled weights in NumPy independently of the native bit packer."""

import json
import sys
from pathlib import Path
import numpy as np
from pack import tensors, factor, digest


def unpack(words, n, bits):
    padded = np.pad(words.view(np.uint32).astype(np.uint64), ((0, 0), (0, 1)))
    windows = padded[:, :-1] | (padded[:, 1:] << 32)
    idx = np.arange(n, dtype=np.uint64) * bits
    if bits == 3:
        idx = idx[::-1]
    return (windows[:, idx // 32] >> (idx % 32)) & (4095 if bits == 3 else (1 << bits) - 1)


def inverse(v, sign):
    n = v.shape[-1]
    h = factor(n)
    p = len(h)
    v = v.reshape(len(v), -1, p) @ h
    step = 1
    while step < n // p:
        a = v.reshape(len(v), -1, 2, step, p)
        lo, hi = a[:, :, 0].copy(), a[:, :, 1].copy()
        a[:, :, 0], a[:, :, 1] = lo + hi, lo - hi
        step *= 2
    return v.reshape(len(v), n) * sign / np.sqrt(n)


def verify(source, directory, tables):
    report = json.loads((directory / "pack_report.json").read_text())
    if digest(source) != report["source_sha256"] or digest(tables) != report["tables_sha256"]:
        raise ValueError("Source or LUT mismatch")
    src = tensors(source)
    mtp = report["kind"] == "mtp"
    weights = tensors(directory / ("layer_00_packed.safetensors" if mtp else "model.safetensors"))
    luts = tensors(tables)
    meta = json.loads((directory / ("layer_00_meta.json" if mtp else "lamq.json")).read_text())
    errors = []
    for key in report["relative_squared_error"]:
        if mtp and key in ("gu", "dn"):
            side = "gate_up" if key == "gu" else "down"
            name = "mtp.layers.0.mlp.experts." + side + "_proj"
            prefix = "exp." + key + ".rtr3."
            bits = 3
        elif mtp:
            name = "mtp.layers.0." + key + ".weight"
            prefix = "lin." + key + "."
            bits = 8
        else:
            name = key
            prefix = key + "."
            bits = meta["matrices"][key]["bits"]
        x = src.pop(name)
        n = x.shape[-1]
        count = x.size // n
        rows = np.linspace(0, count - 1, min(count, 1024 if bits == 3 else 32), dtype=int)
        original = (x.reshape(count, n)[rows].astype(np.uint32) << 16).view(np.float32)
        raw = weights[prefix + "codes"].reshape(count, -1)[rows]
        if bits == 3:
            if key == "gu":
                sign = weights["exp.gu.s_in"]
            else:
                packed = weights[prefix + "s_in_bits"][rows // x.shape[1]]
                sign = np.unpackbits(packed, axis=1, bitorder="little").astype(np.int8) * 2 - 1
        else:
            sign = weights[prefix + "s_in"]
        lut = luts["rtr3" if bits == 3 else f"lm{bits}"]
        q = raw if mtp and bits == 8 else unpack(raw, n, bits)
        decoded = inverse(lut[q] * weights[prefix + "scales"].reshape(-1)[rows, None], sign)
        energy = np.sum(original.astype(float) ** 2)
        loss = np.sum((original - decoded) ** 2)
        error = loss / energy if energy else (0.0 if loss == 0 else np.inf)
        if not np.isfinite(error) or error > max(0.001, 3 * report["relative_squared_error"][key]):
            raise ValueError((key, error))
        errors.append(error)
    kept = tensors(directory / "steering.safetensors") if mtp else weights
    for key, x in src.items():
        if kept[key].dtype == np.float16:
            x = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        if not np.array_equal(kept[key], x):
            raise ValueError(key)
    print(
        report["kind"],
        len(errors),
        "coded,",
        len(src),
        "kept, max sampled relative squared error",
        max(errors),
    )


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
