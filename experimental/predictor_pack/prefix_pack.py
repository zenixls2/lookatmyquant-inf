"""Experimental LAMQ2 hybrid payload. Keep original qwen4-mtp-1 weights external."""

import json
import tempfile
from pathlib import Path

import numpy as np

from pack import digest, encode, encoder, save, signs, tensors, factor

FORMAT = "lamq2-experimental-qwen4-prefix-v1"


def export(out, model, config, identity, tables, bits):
    import mlx.core as mx

    out.mkdir()
    matrices = {}
    errors = {}
    arrays = {}
    lut = tensors(tables)[f"lm{bits}"]
    with tempfile.TemporaryDirectory() as tmp:
        fn = encoder(Path(tmp))
        for i, (key, w) in enumerate(sorted(model.items())):
            x = np.ascontiguousarray(w.astype(mx.bfloat16).view(mx.uint16))
            if key in ("position", "time"):
                arrays[key] = x
                continue
            sign = signs(x.shape[1], 1000 + i)
            codes, scale, err = encode(fn, x, sign, lut, bits)
            matrices[key] = list(x.shape)
            arrays[key + ".codes"] = codes
            arrays[key + ".scales"] = scale
            arrays[key + ".s_in"] = sign
            errors[key] = err
    weights = out / "extension.safetensors"
    save(weights, arrays)
    doc = dict(
        format=FORMAT,
        base_format="qwen4-mtp-1",
        identity=identity,
        config=config,
        matrices=matrices,
        bits=bits,
        relative_squared_errors=errors,
        sha256=digest(weights),
    )
    (out / "manifest.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)
    )


def load(src, tables, identity):
    """Independent NumPy bit unpack, inverse Hadamard and sign restoration."""
    import mlx.core as mx

    doc = json.loads((src / "manifest.json").read_text())
    file = src / "extension.safetensors"
    if (
        doc["format"] != FORMAT
        or doc["identity"] != identity
        or digest(file) != doc["sha256"]
        or digest(tables) != identity["target"]["luts.safetensors"]
    ):
        raise ValueError("Wrong format, model identity or payload digest")
    bits = doc["bits"]
    if bits not in (4, 5, 6, 8):
        raise ValueError("Invalid LM precision")
    lut = tensors(tables)[f"lm{bits}"]
    arrays = tensors(file)
    result = {}
    for key, (m, n) in doc["matrices"].items():
        codes, scale, sign = [
            arrays.pop(key + "." + k) for k in ("codes", "scales", "s_in")
        ]
        if (
            codes.dtype != np.int32
            or codes.shape != (m, n // 32 * bits)
            or scale.shape != (m,)
            or sign.shape != (n,)
            or len(factor(n)) != 1
        ):
            raise ValueError(key)
        offsets = np.arange(n, dtype=np.uint32) * bits
        words = offsets // 32
        shift = offsets % 32
        out = np.empty((m, n), np.float32)
        for a in range(0, m, 64):
            chunks = np.pad(codes[a : a + 64].view(np.uint32), ((0, 0), (0, 1)))
            ids = (
                (chunks[:, words] >> shift) | (chunks[:, words + 1] << (32 - shift))
            ) & ((1 << bits) - 1)
            x = lut[ids]
            k = 1
            while k < n:
                y = x.reshape(len(x), -1, 2, k)
                left, right = y[:, :, 0].copy(), y[:, :, 1].copy()
                y[:, :, 0] = left + right
                y[:, :, 1] = left - right
                k *= 2
            out[a : a + 64] = (
                x
                * sign
                * (scale[a : a + 64, None].astype(np.float32) / np.sqrt(np.float32(n)))
            )
        result[key] = mx.array(out).astype(mx.bfloat16).astype(mx.float32)
    if set(arrays) != {"position", "time"}:
        raise ValueError("Unexpected payload tensors")
    for key, value in arrays.items():
        result[key] = mx.array(value).view(mx.bfloat16).astype(mx.float32)
    return result, doc["config"]
