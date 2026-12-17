"""Replay native MoE router inputs through upstream MLX in isolation."""
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics.diag_native_logits import MODEL, ROOT

UPSTREAM = Path.home() / "qwen4-upstream-review"


def bf16_to_float(path, shape):
    bits = np.fromfile(path, dtype=np.uint16).reshape(shape).astype(np.uint32) << 16
    return bits.view(np.float32)


def main():
    sys.path.insert(0, str(UPSTREAM))
    import mlx.core as mx
    from runtime_mlx.qwen4.model import load_qwen4

    capture = ROOT / "results/native-layer-drift-003"
    out = ROOT / "results/native-layer-drift-003/router-replay-mlp.json"
    if out.exists():
        raise FileExistsError(out)
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    model, _ = load_qwen4(str(MODEL), router_mode="stock")
    layers = []
    try:
        for i, layer in enumerate(model.layers):
            x_path = capture / f"step0063-layer{i:02d}-mlp_input.bin"
            x = bf16_to_float(x_path, (1, 2048))
            x_mx = mx.array(x, dtype=mx.float32)
            weight = layer.mlp.router_w
            logits = x_mx @ weight.astype(mx.float32).T
            probs = mx.softmax(logits, axis=-1)
            ids = mx.argpartition(-probs, 8, axis=-1)[:, :8]
            mx.eval(logits, probs, ids)
            replay = np.asarray(logits, dtype=np.float32).reshape(-1)
            replay_probs = np.asarray(probs, dtype=np.float32).reshape(-1)
            replay_ids = np.asarray(ids, dtype=np.uint32).reshape(-1)

            mlp_output = layer.mlp(mx.array(x.reshape(1, 1, 2048), dtype=mx.bfloat16))
            mx.eval(mlp_output)
            replay_mlp = np.asarray(mlp_output.astype(mx.float32), dtype=np.float32).reshape(-1)
            native_mlp = bf16_to_float(
                capture / f"step0063-layer{i:02d}-mlp_output.bin", (2048,)
            )
            mlp_delta = native_mlp.astype(np.float64) - replay_mlp.astype(np.float64)
            mlp_denom = np.linalg.norm(native_mlp.astype(np.float64)) * np.linalg.norm(
                replay_mlp.astype(np.float64)
            )

            native_logits = np.fromfile(capture / f"step0063-layer{i:02d}-route_logits.bin",
                                        dtype=np.float32)
            native_probs = np.fromfile(capture / f"step0063-layer{i:02d}-route_probs.bin",
                                       dtype=np.float32)
            native_ids = np.fromfile(capture / f"step0063-layer{i:02d}-route_ids.bin",
                                     dtype=np.uint32)
            delta = native_logits.astype(np.float64) - replay.astype(np.float64)
            order = np.argsort(-replay_probs, kind="stable")
            margin = float(replay_probs[order[7]] - replay_probs[order[8]])
            layers.append({
                "layer": i,
                "logit_rmse": float(np.sqrt(np.mean(delta * delta))),
                "logit_max_abs": float(np.max(np.abs(delta))),
                "logit_cosine": float(np.dot(native_logits, replay) /
                    (np.linalg.norm(native_logits) * np.linalg.norm(replay))),
                "prob_rmse": float(np.sqrt(np.mean((native_probs - replay_probs) ** 2))),
                "same_router_argpartition_set": bool(
                    np.array_equal(np.sort(native_ids), np.sort(replay_ids))),
                "native_ids": native_ids.tolist(),
                "replay_ids": replay_ids.tolist(),
                "replay_top8_top9_probability_margin": margin,
                "native_vs_replay_top8_exact": bool(
                    np.array_equal(np.sort(native_ids), np.sort(replay_ids))),
                "same_native_input_mlp_output_rmse": float(
                    np.sqrt(np.mean(mlp_delta * mlp_delta))),
                "same_native_input_mlp_output_max_abs": float(np.max(np.abs(mlp_delta))),
                "same_native_input_mlp_output_cosine": float(
                    np.dot(native_mlp, replay_mlp) / mlp_denom) if mlp_denom else None,
            })
        result = {
            "diagnostic_only": True,
            "checkpoint": str(MODEL),
            "input": "captured native BF16 mlp_input; upstream router weights and MLX matmul",
            "layers": layers,
        }
        with out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(json.dumps({"output": str(out), "first_layers": layers[:4]}, indent=2))
    finally:
        model.close()


if __name__ == "__main__":
    main()
