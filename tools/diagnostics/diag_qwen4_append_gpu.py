"""Numerical M3 parity probe for Qwen4 full-attention Q/K normalization and RoPE."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "qwen4_full_attention.metal"
HARNESS = Path(__file__).with_suffix(".m")
UPSTREAM = Path.home() / "qwen4-upstream-review"


def to_bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def from_bf16(values):
    return (np.asarray(values, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def norm(value, weight):
    x = from_bf16(value).astype(np.float32)
    w = from_bf16(weight).astype(np.float32)
    mean = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    return to_bf16((x / np.sqrt(mean + np.float32(1e-6))) * (1.0 + w))


def rope(value, cos, sin):
    result = from_bf16(value).copy()
    first = from_bf16(value[..., :64])
    rotated = np.concatenate((-first[..., 32:], first[..., :32]), axis=-1)
    result[..., :64] = from_bf16(to_bf16(
        from_bf16(value[..., :64]) * from_bf16(cos)
        + rotated * from_bf16(sin)
    ))
    return to_bf16(result)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/diagnostics/diag_qwen4_append_gpu.py OUTPUT_PREFIX")
    prefix = Path(sys.argv[1])
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    paths = {suffix: Path(str(prefix) + suffix) for suffix in (".input.bin", ".output.bin", ".json")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(90301)
    qg = to_bf16(rng.normal(0, 0.5, (16, 512)))
    key = to_bf16(rng.normal(0, 0.5, (2, 256)))
    value = to_bf16(rng.normal(0, 0.5, (2, 256)))
    q_norm = to_bf16(rng.normal(0, 0.1, (256,)))
    k_norm = to_bf16(rng.normal(0, 0.1, (256,)))
    theta = np.float32(10_000_000.0)
    inv_freq = 1.0 / (theta ** (np.arange(0, 64, 2, dtype=np.float32) / np.float32(64)))
    positions = np.arange(64, dtype=np.float32)
    freqs = positions[:, None] * inv_freq[None, :]
    emb = np.concatenate((freqs, freqs), axis=-1)
    cosine = to_bf16(np.cos(emb))
    sine = to_bf16(np.sin(emb))
    keys = np.zeros((64, 512), dtype=np.uint16)
    values = np.zeros((64, 512), dtype=np.uint16)
    query = np.zeros((16, 256), dtype=np.uint16)
    with paths[".input.bin"].open("xb") as file:
        for array in (qg, key, value, q_norm, k_norm, cosine, sine, keys, values, query):
            file.write(array.tobytes())

    exe = prefix.parent / f"{prefix.name}-metal"
    subprocess.run([
        "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-framework", "Metal",
        "-framework", "Foundation", str(HARNESS), "-o", str(exe),
    ], check=True)
    subprocess.run([str(exe), str(SHADER), str(paths[".input.bin"]), "63",
                    str(paths[".output.bin"])], check=True)

    sys.path.insert(0, str(UPSTREAM))
    import mlx.core as mx
    from runtime_mlx.qwen4.model import _apply_partial_rope_mx, qwen4_rms_norm_mx

    q_mx = mx.array(from_bf16(qg[:, :256]), dtype=mx.bfloat16).reshape(1, 16, 1, 256)
    k_mx = mx.array(from_bf16(key), dtype=mx.bfloat16).reshape(1, 2, 1, 256)
    q_norm_mx = mx.array(from_bf16(q_norm), dtype=mx.bfloat16)
    k_norm_mx = mx.array(from_bf16(k_norm), dtype=mx.bfloat16)
    c_mx = mx.array(from_bf16(cosine[63:64]), dtype=mx.bfloat16)
    s_mx = mx.array(from_bf16(sine[63:64]), dtype=mx.bfloat16)
    qn_mx = qwen4_rms_norm_mx(q_mx, q_norm_mx, eps=1e-6)
    kn_mx = qwen4_rms_norm_mx(k_mx, k_norm_mx, eps=1e-6)
    expected_q_mx, expected_k_mx = _apply_partial_rope_mx(
        qn_mx, kn_mx, c_mx, s_mx, axis=1,
    )
    mx.eval(expected_q_mx, expected_k_mx)
    expected_q = to_bf16(np.asarray(expected_q_mx.astype(mx.float32)).reshape(16, 256))
    expected_k = to_bf16(np.asarray(expected_k_mx.astype(mx.float32)).reshape(2, 256))
    expected_v = value
    expected = np.concatenate((expected_q.reshape(-1), expected_k.reshape(-1), expected_v.reshape(-1)))
    observed = np.fromfile(paths[".output.bin"], dtype=np.uint16)
    delta = from_bf16(observed) - from_bf16(expected)
    report = {
        "diagnostic_only": True,
        "gpu": "Apple Metal default device",
        "position": 63,
        "query_heads": 16,
        "kv_heads": 2,
        "bf16_output_elements": int(observed.size),
        "exact_bf16_matches": int(np.count_nonzero(observed == expected)),
        "max_abs_output_error": float(np.max(np.abs(delta))),
        "rmse_output_error": float(np.sqrt(np.mean(delta * delta))),
        "reference": "Qwen4 upstream MLX RMSNorm and partial RoPE on identical BF16 inputs",
        "input_path": str(paths[".input.bin"].resolve()),
        "output_path": str(paths[".output.bin"].resolve()),
    }
    with paths[".json"].open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
