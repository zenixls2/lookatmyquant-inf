"""Profile original Intuit dense projections with alternative MLX operand types."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time


def projections(draft):
    return [(f"layer{i}.{name}", layer[name])
            for i, layer in enumerate(draft.layers)
            for name in ("qkv_proj", "kv_ctx_proj", "o_proj", "gate_up_proj", "down_proj")] + [
                (name, getattr(draft, name)) for name in ("rnn_proj_w", "hidden_out_w")]


def use_projection_dtype(draft, precision):
    """Keep dense projection operands in the requested MLX compute dtype."""
    import mlx.core as mx

    dtype = {"bf16": mx.bfloat16, "fp16": mx.float16}[precision]

    class DenseProjection:
        def __init__(self, original):
            if original.quantized:
                raise ValueError("expected original dense Intuit weights")
            self.w = original.w.astype(dtype)
            mx.eval(self.w)

        def __call__(self, x, out_dtype=mx.float32):
            return (x.astype(dtype) @ self.w.T).astype(out_dtype)

    for qualified, linear in projections(draft):
        replacement = DenseProjection(linear)
        if qualified.startswith("layer"):
            layer, name = qualified.split(".")
            draft.layers[int(layer[5:])][name] = replacement
        else:
            setattr(draft, qualified, replacement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeat count required")
    sys.path.insert(0, str(args.upstream.resolve()))
    import mlx.core as mx
    import numpy as np
    from runtime_mlx.inkling.drafter import DSparkDrafterMLX

    draft = DSparkDrafterMLX(args.drafter / "mtp.safetensors",
                            args.drafter / "config.json")
    rows = []
    for name, linear in projections(draft):
        if linear.quantized:
            raise ValueError("expected original dense Intuit weights")
        for count in (1, 8):
            x = mx.random.normal((count, linear.w.shape[1])).astype(mx.bfloat16)
            mx.eval(x)
            reference = linear(x)
            mx.eval(reference)
            expected = np.asarray(reference, dtype=np.float32)
            for label, dtype in (("fp32", mx.float32), ("bf16", mx.bfloat16),
                                 ("fp16", mx.float16)):
                w = linear.w.astype(dtype)
                mx.eval(w)
                # Ensure weight conversion is outside the timed projection.
                def run():
                    return (x.astype(dtype) @ w.T).astype(mx.float32)

                mx.eval(run())
                timings = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    result = run()
                    mx.eval(result)
                    timings.append((time.perf_counter() - start) * 1000)
                actual = np.asarray(result, dtype=np.float32)
                rows.append(dict(projection=name, tokens=count,
                                 shape=list(w.shape), dtype=label,
                                 weight_bytes=w.nbytes,
                                 median_ms=statistics.median(timings),
                                 max_abs=float(np.max(np.abs(actual - expected))),
                                 rmse=float(np.sqrt(np.mean((actual - expected) ** 2)))))
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for dtype in ("fp32", "bf16", "fp16"):
        print(dtype, "sum of projection median milliseconds:",
              sum(row["median_ms"] for row in rows if row["dtype"] == dtype))


if __name__ == "__main__":
    main()
