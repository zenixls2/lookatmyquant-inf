"""Guarded T1 GDN chain references from the pinned Qwen4 MLX kernels.

references(upstream) returns attempts in execution order. Compare core before
the out_proj cast and both candidate histories even on rejected attempts.
All arrays are contiguous FP32; projected inputs and conv history are widened
BF16. Use zero_start=True for a newly allocated native cache.
"""
import ast
from dataclasses import dataclass
from importlib.metadata import version
import subprocess

import numpy as np

from tools.exporters.export_qwen4_project import REVISION
from parity_native_qwen4_cold_encode import MLX
from parity_native_qwen4_project import require_guard


@dataclass(frozen=True)
class Step:
    position: int
    accepted: bool
    qkv: np.ndarray
    z: np.ndarray
    a: np.ndarray
    b: np.ndarray
    conv: np.ndarray
    a_exp_neg: np.ndarray
    dt_bias: np.ndarray
    norm: np.ndarray
    conv_in: np.ndarray
    rec_in: np.ndarray
    normalized: np.ndarray
    y: np.ndarray
    core: np.ndarray
    conv_out: np.ndarray
    rec_out: np.ndarray


def _kernels(upstream, mx):
    # Load only the three kernel factories and their source strings, never
    # import the checkout or substitute local Metal sources for the oracle.
    path = "runtime_mlx/qwen4/model.py"
    source = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", upstream, "show", f"{REVISION}:{path}"],
        text=True)
    wanted = {"_QWEN4_GDN_PRE_SRC", "_QWEN4_GDN_STEP_SRC", "_QWEN4_GDN_POST_SRC",
              "_q4_gdn_pre_k", "_q4_gdn_step_k", "_get_q4_gdn_post_k"}
    body = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        elif isinstance(node, ast.FunctionDef):
            name = node.name
        else:
            continue
        if name in wanted:
            body.append(node)
            wanted.remove(name)
    if wanted:
        raise ValueError(f"Missing pinned GDN symbols: {sorted(wanted)}")
    ns = {"mx": mx, "_q4_gdn_post_ks": {}}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns["_q4_gdn_pre_k"], ns["_q4_gdn_step_k"], ns["_get_q4_gdn_post_k"](1e-6, True)


def _sequence(mx, kernels, seed, zero_start):
    pre, step, post = kernels
    rng = np.random.default_rng(seed)

    def exact(shape, scale=128):
        # Signed eight-bit significands and power-of-two scaling need no rounding.
        return rng.integers(-128, 128, size=shape).astype(np.float32) / np.float32(scale)

    conv = exact((4, 8192), 256)
    a_exp_neg = -np.exp(exact(32))
    dt_bias = exact(32)
    norm = 1 + exact(128, 256)
    cs = exact((3, 8192))
    state = exact((32, 128, 128), 2048)
    if zero_start:
        cs.fill(0)
        state.fill(0)
    w, decay, bias, nw = map(mx.array, (conv, a_exp_neg, dt_bias, norm))
    attempts = []
    position = 0
    for accepted in (True, True, False, True, True):
        qkv, z, a, b = exact(8192), exact(4096), exact(32), exact(32)
        x, cs_next = pre(
            inputs=[mx.array(qkv), mx.array(cs), w],
            template=[("CD", 8192), ("HK", 16), ("DK", 128), ("ACT", mx.bfloat16)],
            grid=(8192, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(8192,), (3, 8192)], output_dtypes=[mx.float32, mx.float32])
        y, state_next = step(
            inputs=[x, mx.array(a), mx.array(b), decay, bias, mx.array(state)],
            template=[("HK", 16), ("HV", 32), ("DK", 128), ("DV", 128)],
            grid=(32, 128, 32), threadgroup=(32, 1, 1),
            output_shapes=[(4096,), (32, 128, 128)], output_dtypes=[mx.float32, mx.float32])
        (core,) = post(
            inputs=[y, mx.array(z), nw], template=[("DV", 128), ("ACT", mx.bfloat16)],
            grid=(4096, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(4096,)], output_dtypes=[mx.float32])
        outputs = (x, y, core, cs_next, state_next)
        mx.eval(*outputs)
        arrays = [np.array(v, copy=True, order="C") for v in outputs]
        shapes = [(8192,), (4096,), (4096,), cs.shape, state.shape]
        for value, shape in zip(arrays, shapes):
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid GDN output shape, precision or values")
        attempts.append(Step(position, accepted, qkv, z, a, b, conv, a_exp_neg,
                             dt_bias, norm, cs, state, *arrays))
        if accepted:
            # cs contains only shifted widened BF16 inputs, so the T1 cache
            # cast back to BF16 and subsequent widening are exact identities.
            cs, state = arrays[-2:]
            position += 1
    return attempts


def references(upstream, seed=42, *, zero_start=False):
    """Return five Step records: accept, accept, reject, retry, accept."""
    require_guard()
    git = ["git", "--no-replace-objects", "-C", upstream]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong upstream revision")
    if version("mlx") != MLX or version("mlx-metal") != MLX:
        raise ValueError("Pinned MLX and mlx-metal required")
    import mlx.core as mx
    if mx.__version__ != MLX or not mx.metal.is_available():
        raise RuntimeError("Pinned Metal MLX required")
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    mx.set_default_device(mx.gpu)
    return _sequence(mx, _kernels(upstream, mx), seed, zero_start)
