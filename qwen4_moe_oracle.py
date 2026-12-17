"""Layer-0 split MoE reference for a future native parity worker.

In a fresh direct child of qwen4_lm5_guard.supervise, call
``cases = references(upstream_checkout, packed_dir)`` once. Each value is a
materialized MLX Case. Feed x, ids, weights and gated shared to the bridge;
compare unweighted routes in original token/slot order and final separately.
Copy BF16 via .view(mx.uint16) to preserve bits. Only expert selection is
forced; weights come from the stock router at those IDs. No CLI or GPU launch
on import. The worker owns the imported upstream packages until process exit.
"""
from contextlib import closing
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import FunctionType

from tools.exporters.export_qwen4_project import REVISION
from parity_native_qwen4_cold_encode import META, MLX
from parity_native_qwen4_project import read, require_guard

STOCK = "split.routers.stock.layer_00"


def check_stock(path):
    """Check only the safetensors header; avoid buffered payload read-ahead."""
    with path.open("rb", buffering=0) as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 16 << 20:
            raise ValueError("Invalid steering header length")
        entry = json.loads(f.read(size)).get(STOCK, {})
    if entry.get("dtype") != "BF16" or entry.get("shape") != [256, 2048]:
        raise ValueError(f"Expected BF16 [256,2048] {STOCK}")


@dataclass(frozen=True)
class Case:
    x: object        # BF16 [N,2048]
    ids: object      # uint32 [N,8]
    weights: object  # FP32 [N,8]
    shared: object   # BF16 [N,2048]
    routes: object   # FP32 [N,8,2048]
    final: object    # BF16 [N,2048]


def patterns(gu_slot, dn_slot):
    """Use the pack's actual residency, including non-contiguous hot IDs."""
    hot, cold = [], []
    if len(gu_slot) != 256 or len(dn_slot) != 256:
        raise ValueError("Expected 256 experts")
    for eid, (gu, dn) in enumerate(zip(gu_slot, dn_slot)):
        if (gu < 0) != (dn < 0):
            raise ValueError("Inconsistent GU/DN residency")
        (cold if gu < 0 else hot).append(eid)
    if min(len(hot), len(cold)) < 8:
        raise ValueError("Need eight experts of each residency")
    mixed = tuple(e for pair in zip(hot[:4], cold[:4]) for e in pair)
    return {"all_hot": (tuple(hot[:8]),), "all_cold": (tuple(cold[:8]),),
            "mixed": (mixed,),
            "repeated": tuple(mixed[i:] + mixed[:i] for i in range(4))}


def _stream(moe, x, ids, weights, shared):
    # Tap the exact input to the compiled reducer without changing module
    # globals or duplicating the stock grouping, cold eval and inverse scatter.
    stream = type(moe)._stream_experts
    reduce = stream.__globals__["_moe_reduce_c"]
    captured = []

    def capture(routes, *args):
        captured.append(routes)
        return reduce(routes, *args)

    run = FunctionType(stream.__code__, dict(stream.__globals__, _moe_reduce_c=capture))
    final = run(moe, x, ids, weights, shared)
    routes, = captured
    return routes, final


def _case(model, moe, rows):
    require_guard()
    mx = model.mx
    n = len(rows)
    x = mx.array(model.np.random.default_rng(42).standard_normal((n, 2048), dtype=model.np.float32),
                 dtype=mx.bfloat16)
    ids = mx.array([list(row) for row in rows], dtype=mx.uint32)
    return _assemble(model, moe, x, ids)


def _assemble(model, moe, x, ids=None):
    mx = model.mx
    n = x.shape[0]
    gate, up = moe.shared_gu_fused(x)
    shared = moe.shared_down(model.nn.silu(gate) * up)
    shared = mx.sigmoid(x @ moe.shared_gate_w.T) * shared
    probs = mx.softmax(x.astype(mx.float32) @ moe.router_w.T, axis=-1)
    if ids is None:
        ids = mx.argpartition(-probs, 8, axis=-1)[:, :8]
    weights = mx.take_along_axis(probs, ids, axis=-1)
    if moe.cfg.norm_topk_prob:
        weights = weights / mx.sum(weights, axis=-1, keepdims=True)
    routes, final = _stream(moe, x, ids, weights, shared)
    routes = routes.reshape(n, 8, 2048)
    for tensor, shape, dtype in ((weights, (n, 8), mx.float32),
                                 (shared, x.shape, mx.bfloat16),
                                 (routes, (n, 8, 2048), mx.float32),
                                 (final, x.shape, mx.bfloat16)):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError("Unexpected upstream MoE shape or precision")
    mx.eval(weights, shared, routes, final)
    return Case(x, ids, weights, shared, routes, final)


def _layer(model, root, meta, store):
    require_guard()
    mx = model.mx
    cfg = model.Qwen4Config.from_dict(json.loads((root / "config.json").read_text()))
    if cfg.num_experts_per_tok != 8:
        raise ValueError("Expected top-8 routing")
    router = "model.language_model.layers.0.mlp.gate.weight"
    prefixes = ("model.language_model.layers.0.mlp.shared_expert_gate.",
                "lora.0.mlp.shared_expert.", "stage4_row_scale.0.mlp.shared_expert.")
    steering = {router if k == STOCK else k: v
                for k, v in mx.load(str(root / "steering.safetensors")).items()
                if k == STOCK or k.startswith(prefixes)}
    luts = mx.load(str(root / "luts.safetensors"))
    fast = model.build_fast_luts({k: v.astype(mx.float16) for k, v in luts.items()
                                  if model.is_rtr_fmt(k)})
    tensors = mx.load(str(root / "layer_00_packed.safetensors"))
    moe = model.PackedQwen4MoEMLX(0, tensors, meta, steering, luts, fast, cfg, store)
    if (moe.H, moe.I) != (2048, 512) or set(moe._streamed_sides) != {"gu", "dn"}:
        raise ValueError("Expected split streamed GU and DN")
    return moe, steering[router]


def _stock_cases(model, moe, gate):
    require_guard()
    mx, np = model.mx, model.np
    if (gate.dtype != mx.bfloat16 or gate.shape != (256, 2048)
            or moe.router_w.dtype != mx.float32 or not moe.cfg.norm_topk_prob):
        raise ValueError("Expected normalized BF16 stock gate with FP32 router")

    def words(a):
        return np.array(a.view(mx.uint16), copy=True, order="C")

    gate_bits = words(gate)
    rows = np.random.default_rng(42).standard_normal((2, 2048), dtype=np.float32)
    cases = {}
    for i in range(2):
        require_guard()
        x = mx.array(rows[i:i+1], dtype=mx.bfloat16)
        case = _assemble(model, moe, x)
        if case.ids.shape != (1, 8) or case.ids.dtype != mx.uint32:
            raise ValueError("Unexpected stock IDs")
        require_guard()
        actual = moe(x.reshape(1, 1, 2048))
        final = words(case.final)
        if (actual.shape != (1, 1, 2048) or actual.dtype != mx.bfloat16
                or not np.array_equal(final, words(actual).reshape(1, 2048))):
            raise ValueError(f"Stock T1 row {i} differs from upstream MoE")
        cases[f"stock_{i}"] = Case(words(x), np.array(case.ids, copy=True, order="C"),
                                   np.array(case.weights, copy=True, order="C"), words(case.shared),
                                   np.array(case.routes, copy=True, order="C"), final)
    return gate_bits, cases


def stock_references(upstream, packed_dir):
    """Return (gate_bits, {'stock_0': Case, 'stock_1': Case}) in a fresh guarded worker.

    Independent T1 calls, replayable as owned contiguous NumPy arrays. Gate
    [256,2048], x/shared/final [1,2048] are uint16 BF16 words. Ordered ids
    (uint32) and normalized weights (float32) are [1,8]; unweighted routes
    are float32 [1,8,2048]. Each final matches upstream __call__ bitwise.
    """
    return _references(upstream, packed_dir, stock=True)


def references(upstream, packed_dir):
    return _references(upstream, packed_dir, stock=False)


def _references(upstream, packed_dir, *, stock):
    require_guard()
    git = ["git", "--no-replace-objects", "-C", upstream]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong upstream revision")
    if version("mlx") != MLX:
        raise ValueError(f"Requires MLX {MLX}")
    if any(name.split(".")[0] in {"runtime_mlx", "runtime_cuda"} for name in sys.modules):
        raise RuntimeError("Use a fresh worker without preloaded runtime packages")
    root = Path(packed_dir)
    check_stock(root / "steering.safetensors")
    raw = read(root / "layer_00_meta.json", 350412)
    if hashlib.sha256(raw).hexdigest() != META:
        raise ValueError("Wrong layer-0 metadata")
    meta = json.loads(raw)
    with tempfile.TemporaryDirectory() as tmp:
        archive = str(Path(tmp) / "upstream.zip")
        subprocess.run([*git, "archive", "--format=zip", "-o", archive, REVISION,
                        "runtime_cuda", "runtime_mlx"], check=True)
        require_guard()
        sys.path.insert(0, archive)
        try:
            from runtime_mlx.qwen4 import model
            with closing(model.ColdExpertBlobStore(root, [meta], max_cache_bytes=0)) as store:
                moe, gate = _layer(model, root, meta, store)
                if stock:
                    return _stock_cases(model, moe, gate)
                return {name: _case(model, moe, rows)
                        for name, rows in patterns(moe.gu_slot, moe.dn_slot).items()}
        finally:
            sys.path.remove(archive)
