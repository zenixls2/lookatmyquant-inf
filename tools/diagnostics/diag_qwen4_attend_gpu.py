"""Numerical M3 parity probe for the Qwen4 online grouped-query attention kernel."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "qwen4_full_attention.metal"
HARNESS = Path(__file__).with_suffix(".m")


def to_bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def from_bf16(values):
    return (np.asarray(values, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/diagnostics/diag_qwen4_attend_gpu.py OUTPUT_PREFIX")
    prefix = Path(sys.argv[1])
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    paths = {suffix: Path(str(prefix) + suffix) for suffix in (".input.bin", ".output.bin", ".json")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(91421)
    qh = to_bf16(rng.normal(0, 0.35, (16, 256)))
    keys = to_bf16(rng.normal(0, 0.35, (64, 2, 256)))
    values = to_bf16(rng.normal(0, 0.35, (64, 2, 256)))
    qg = to_bf16(rng.normal(0, 1.0, (16, 512)))
    with paths[".input.bin"].open("xb") as file:
        for array in (qh, keys, values, qg):
            file.write(array.tobytes())

    exe = prefix.parent / f"{prefix.name}-metal"
    subprocess.run([
        "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-framework", "Metal",
        "-framework", "Foundation", str(HARNESS), "-o", str(exe),
    ], check=True)
    subprocess.run([str(exe), str(SHADER), str(paths[".input.bin"]), "63",
                    str(paths[".output.bin"])], check=True)

    q = from_bf16(qh)
    k = from_bf16(keys)
    v = from_bf16(values)
    gates = from_bf16(qg).reshape(16, 2, 256)[:, 1]
    context = np.empty((16, 256), dtype=np.float32)
    for head in range(16):
        kv_head = head // 8
        scores = (k[:, kv_head] @ q[head]) * (1.0 / 16.0)
        weights = np.exp(scores - np.max(scores)).astype(np.float32)
        weights /= np.sum(weights, dtype=np.float32)
        context[head] = weights @ v[:, kv_head]

    sigmoid = 1.0 / (1.0 + np.exp(-gates))
    expected = to_bf16(from_bf16(to_bf16(context)) * from_bf16(to_bf16(sigmoid)))
    observed = np.fromfile(paths[".output.bin"], dtype=np.uint16).reshape(16, 256)
    delta = from_bf16(observed) - from_bf16(expected)
    report = {
        "diagnostic_only": True,
        "gpu": "Apple Metal default device",
        "position": 63,
        "attention_context_tokens": 64,
        "query_heads": 16,
        "kv_heads": 2,
        "bf16_output_elements": int(observed.size),
        "exact_bf16_matches": int(np.count_nonzero(observed == expected)),
        "max_abs_output_error": float(np.max(np.abs(delta))),
        "rmse_output_error": float(np.sqrt(np.mean(delta * delta))),
        "reference": "FP32 grouped-query softmax followed by the native BF16 cast boundaries",
        "input_path": str(paths[".input.bin"].resolve()),
        "output_path": str(paths[".output.bin"].resolve()),
    }
    with paths[".json"].open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
