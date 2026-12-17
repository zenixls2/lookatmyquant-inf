"""Guarded diagnostic: compare individual MLX blocks on captured native inputs."""
import json
import argparse
import os
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics.diag_native_logits import MODEL, inputs
from tools.diagnostics.diag_qwen4_layer_capture import UPSTREAM, compare
from qwen4_lm5_guard import supervise


def replay(source, output):
    if os.environ.get("QWEN4_MEMORY_GUARD_PID") != str(os.getppid()):
        raise RuntimeError("Missing watchdog")
    sys.path.insert(0, str(UPSTREAM))
    import mlx.core as mx
    import runtime_mlx.qwen4.model as q

    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    original = q._repack_packed_linear_to_mlx_q8
    packed = {}

    def retain(linear, *args, **kwargs):
        result = original(linear, *args, **kwargs)
        packed[id(result)] = linear
        return result

    q._repack_packed_linear_to_mlx_q8 = retain
    try:
        model, _ = q.load_qwen4(str(MODEL), router_mode="stock")
    finally:
        q._repack_packed_linear_to_mlx_q8 = original
    try:
        rows = []
        for i, layer in enumerate(model.layers):
            def path(name):
                return source / f"step0063-layer{i:02d}-{name}.bin"

            def read(name, size):
                bits = np.fromfile(path(name), np.uint16).reshape(1, 1, size)
                return mx.array((bits.astype(np.uint32) << 16).view(np.float32)).astype(mx.bfloat16)

            def check(name, value):
                arr = np.asarray(value.astype(mx.float32)).ravel()
                return compare(path(name), {name: arr}, name, arr.shape)

            hc = layer.mlp_hc
            hidden = read("attn_hidden", 8192)
            mixed, _, inj = hc(hidden)
            expected = layer.mlp(read("mlp_input", 2048))
            row = dict(layer=i, q8=hc._fast_q8, mixed=check("mlp_input", mixed),
                       inj=check("mlp_inj", inj), moe=check("mlp_output", expected))
            if path("shared").exists():
                x = read("mlp_input", 2048).reshape(1, 2048)
                mlp = layer.mlp
                g, u = mlp.shared_gu_fused(x)
                down = mlp.shared_down(q.nn.silu(g) * u)
                gate = mlp.shared_gate_w.T
                correct = mx.sigmoid(x @ gate)
                doubled = mx.sigmoid(mx.concatenate([x[:, :1024], 2*x[:, 1024:]], axis=1) @ gate)
                shared = correct * down
                row.update(shared=check("shared", shared),
                           doubled=check("shared", doubled * down),
                           gate=float(correct.item()), doubled_gate=float(doubled.item()))
                routes = np.fromfile(path("routes"), np.float32).reshape(8, 2048)
                weights = np.fromfile(path("route_weights"), np.float32).reshape(8, 1)
                routed = mx.array((weights * routes).sum(axis=0)).astype(mx.bfloat16)
                delta = (routed + shared).astype(mx.float32) - expected.astype(mx.float32)
                row["corrected_rmse"] = float(mx.sqrt(mx.mean(delta * delta)).item())
            if hc._fast_q8:
                from copy import copy
                direct = copy(hc)
                direct._fast_q8 = False
                direct.down = packed[id(hc._dn_q8)]
                direct.up = packed[id(hc._up_q8)]
                mixed, _, inj = direct(hidden)
                row.update(direct=check("mlp_input", mixed), direct_inj=check("mlp_inj", inj))
            rows.append(row)
        with (output / "replay.json").open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)
    finally:
        mx.synchronize()
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Capture directory or diagnostic build with --capture")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--shaders", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    src, dst = args.source, args.output
    if args.worker:
        return replay(src, dst)
    dst.mkdir()
    if args.capture:
        prompt, _ = inputs()
        with (dst / "prompt.bin").open("xb") as f:
            prompt.astype("<u4").tofile(f)
        os.environ.update(NATIVE_QWEN4_LM5_T1="1", NATIVE_QWEN4_DUMP_DIR=str(dst),
                          NATIVE_QWEN4_DUMP_POSITION="63", NATIVE_QWEN4_DUMP_LAYER="all")
        supervise([src / "native_qwen4", MODEL, args.shaders or src / "shaders",
                   dst / "prompt.bin", dst / "screen.json"], dst / "guard.json")
        src = dst
    supervise([sys.executable, __file__, src, dst, "--worker"], dst / "mlx-guard.json")


if __name__ == "__main__":
    main()
