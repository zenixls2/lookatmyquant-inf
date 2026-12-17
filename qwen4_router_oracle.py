"""Guarded T1 reference for a native stock-router parity worker.

Inside a direct qwen4_lm5_guard.supervise child call references(upstream, model).
Returns a dict of named Case objects containing owned C-contiguous NumPy arrays.
Pass x and router_w as raw BF16 words to the bridge. Compare logits, probs,
ids and weights in the exact order returned (partition order, not sorted).
Only 'stock' and 'equal' use real layer-0 weights. The other cases synthesize
BF16 matrices to force a boundary tie before or after softmax rounding.
"""
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import numpy as np

from tools.exporters.export_qwen4_project import REVISION
from parity_native_qwen4_cold_encode import MLX
from parity_native_qwen4_project import require_guard
from qwen4_moe_oracle import STOCK


@dataclass(frozen=True)
class Case:
    x: np.ndarray         # uint16 [1,2048]
    router_w: np.ndarray  # uint16 [256,2048]
    logits: np.ndarray    # float32 [1,256]
    probs: np.ndarray     # float32 [1,256]
    ids: np.ndarray       # uint32 [1,8]
    weights: np.ndarray   # float32 [1,8], normalized gathered probabilities


def _stock_bits(path):
    """Read just the selected tensor, never load the whole steering pack."""
    require_guard()
    with path.open("rb", buffering=0) as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 16 << 20:
            raise ValueError("Invalid steering header size")
        header = f.read(size)
        if len(header) != size:
            raise ValueError("Truncated steering header")
        entry = json.loads(header).get(STOCK, {})
        if entry.get("shape") != [256, 2048] or entry.get("dtype") != "BF16":
            raise ValueError(f"Expected BF16 [256,2048] {STOCK}")
        start, end = entry["data_offsets"]
        if (type(start) is not int or type(end) is not int or start < 0 or start % 2
                or end - start != 256 * 2048 * 2):
            raise ValueError("Invalid stock router span")
        f.seek(8 + size + start)
        data = f.read(end - start)
        if len(data) != end - start:
            raise ValueError("Truncated stock router")
        bits = np.frombuffer(data, dtype="<u2").reshape(256, 2048)
        if np.any((bits & 0x7f80) == 0x7f80):
            raise ValueError("Nonfinite router weights")
        return bits.copy()


def _boundary(rounded):
    # One-hot x makes the first column the exact logits. Seven winners,
    # then two nonadjacent contenders. The tiny difference disappears when
    # subtracting the maximum (1.75) in FP32 softmax, not during GEMV.
    x = np.zeros((1, 2048), np.float32)
    x[0, 0] = 1
    w = np.zeros((256, 2048), np.float32)
    w[:, 0] = -1
    w[[8, 55, 87, 111, 147, 183, 251], 0] = np.arange(1, 8) / 4
    w[3, 0] = -2**-30 if rounded else 0
    w[233, 0] = 0
    return x, w


def _stable_witness():
    # Stable probability ranking chooses ID 7; logits alone choose ID 8.
    x = np.zeros((1, 2048), np.float32)
    x[0, 0] = 1
    w = np.zeros((256, 2048), np.float32)
    w[:7, 0] = 1
    w[8, 0] = 2**-30
    return x, w


def _route(mx, x, router_w):
    # PackedQwen4MoEMLX.__init__ casts the router once. __call__ selects
    # on full-softmax probabilities, including ties, with kth=8 (not 7).
    router_w = router_w.astype(mx.float32)
    logits = x.astype(mx.float32) @ router_w.T
    probs = mx.softmax(logits, axis=-1)
    part = mx.argpartition(-probs, 8, axis=-1)[:, :8]
    top_w = mx.take_along_axis(probs, part, axis=-1)
    top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)
    return logits, probs, part, top_w


def _case(mx, x, router_w):
    require_guard()
    if x.dtype != mx.bfloat16 or router_w.dtype != mx.bfloat16:
        raise ValueError("Expected BF16 inputs")
    outputs = _route(mx, x, router_w)
    mx.eval(*outputs)
    case = Case(*(np.array(a, copy=True, order="C") for a in
                  (x.view(mx.uint16), router_w.view(mx.uint16), *outputs)))
    for a, dtype, shape in ((case.x, np.uint16, (1, 2048)),
                            (case.router_w, np.uint16, (256, 2048)),
                            (case.logits, np.float32, (1, 256)),
                            (case.probs, np.float32, (1, 256)),
                            (case.ids, np.uint32, (1, 8)),
                            (case.weights, np.float32, (1, 8))):
        if a.dtype != dtype or a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Invalid router output shape, precision or values")
    if (np.any(case.ids >= 256) or np.unique(case.ids).size != 8
            or not np.isclose(case.probs.sum(), 1) or not np.isclose(case.weights.sum(), 1)):
        raise ValueError("Invalid router selection or normalization")
    return case


def references(upstream, model):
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
    bits = _stock_bits(Path(model) / "steering.safetensors")
    w = mx.array(bits, dtype=mx.uint16).view(mx.bfloat16)
    x = np.random.default_rng(42).standard_normal((1, 2048), dtype=np.float32)
    cases = {"stock": _case(mx, mx.array(x, dtype=mx.bfloat16), w),
             "equal": _case(mx, mx.zeros((1, 2048), dtype=mx.bfloat16), w)}
    for name, rounded in (("tied_eighth", False), ("rounded_tie", True)):
        x, w = _boundary(rounded)
        case = _case(mx, mx.array(x, dtype=mx.bfloat16), mx.array(w, dtype=mx.bfloat16))
        if ((case.logits[0, 3] != case.logits[0, 233]) != rounded
                or case.probs[0, 3] != case.probs[0, 233]):
            raise ValueError(f"Failed to construct {name}")
        cases[name] = case
    x, w = _stable_witness()
    witness = _case(mx, mx.array(x, dtype=mx.bfloat16), mx.array(w, dtype=mx.bfloat16))
    if (witness.logits[0, 7] >= witness.logits[0, 8]
            or witness.probs[0, 7] != witness.probs[0, 8]):
        raise ValueError("Failed to construct stable probability tie")
    cases["stable_witness"] = witness
    return cases
