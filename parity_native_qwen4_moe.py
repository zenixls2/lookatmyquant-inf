"""CPU comparison adapter for qwen4_moe_oracle.references().

Call compare(cases, bridge) with a freshly initialized layer-0 bridge and an
empty persistent cold stage. bridge(x, ids, weights, shared) synchronously
returns (routes, final) after fencing. All buffers are C-contiguous NumPy
arrays, native endian. Inputs are borrowed read-only until return:
uint16 BF16 bits [N,2048], uint32 [N,8], float32 [N,8], uint16 BF16 bits
[N,2048]. Return unweighted float32 [N,8,2048] in original slot order and
uint16 BF16 bits [N,2048], valid until the next invocation.

bridge.stats() returns (hot, cold), dictionaries of cumulative Python ints
named as native_qwen4_hot_stats and native_qwen4_cold_stats. Snapshot after
setup and each call. compare returns a JSON-ready report; require report['ok'].
Malformed buffers/counters raise ValueError. CPU fixtures use Case with NumPy
arrays in the above formats. MLX cases require the direct watchdog.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import signal
import sys
import tempfile

import numpy as np

from tools.exporters.export_qwen4_project import REVISION
from parity_native_qwen4_cold_encode import META, MLX
from parity_native_qwen4_project import ROOT, interrupted, require_guard
from qwen4_lm5_guard import supervise
from qwen4_moe_oracle import Case, references


def _check(name, a, dtype, shape):
    if (not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape != shape
            or not a.flags.c_contiguous):
        raise ValueError(f"{name}: expected contiguous {dtype} {shape}")


def _raw(case, n):
    if not isinstance(case.x, np.ndarray):
        require_guard()
        import mlx.core as mx
        case = Case(case.x.view(mx.uint16), case.ids, case.weights, case.shared.view(mx.uint16),
                    case.routes, case.final.view(mx.uint16))
    arrays = []
    for name, dtype, shape in (("x", np.uint16, (n, 2048)), ("ids", np.uint32, (n, 8)),
                               ("weights", np.float32, (n, 8)), ("shared", np.uint16, (n, 2048)),
                               ("routes", np.float32, (n, 8, 2048)), ("final", np.uint16, (n, 2048))):
        a = np.array(getattr(case, name), order="C", copy=True)
        _check(name, a, dtype, shape)
        if not _finite(a):
            raise ValueError(f"nonfinite reference {name}")
        a.flags.writeable = False
        arrays.append(a)
    raw = Case(*arrays)
    if np.any(raw.ids >= 256) or any(len(set(row)) != 8 for row in raw.ids):
        raise ValueError("invalid top-8 IDs")
    return raw


def _finite(a):
    if a.dtype == np.uint16:
        return not np.any((a & 0x7f80) == 0x7f80)
    return np.isfinite(a).all()


def _stats(bridge):
    hot, cold = map(dict, bridge.stats())
    for stats, keys in ((hot, "layers experts slab_bytes sign_bytes payload_bytes payload_preads"),
                        (cold, "hits misses read_bytes slots slot_bytes slab_bytes")):
        if any(type(stats.get(k)) is not int or stats[k] < 0 for k in keys.split()):
            raise ValueError("invalid bridge stats")
    if (hot["layers"] != 1 or hot["experts"] < 8 or hot["sign_bytes"] != 2048
            or not hot["slab_bytes"] or hot["payload_bytes"] <= hot["sign_bytes"]
            or not hot["payload_preads"]):
        raise ValueError("invalid hot setup")
    if not cold["slab_bytes"] or cold["slab_bytes"] != cold["slots"] * cold["slot_bytes"]:
        raise ValueError("invalid cold slab")
    return hot, cold


def compare(cases, bridge):
    hot, prev = _stats(bridge)
    counters = ("hits", "misses", "read_bytes")
    if any(prev[k] for k in counters):
        raise ValueError("expected empty cold stage")
    errors, runs = [], {}
    for name, n, unique in (("all_hot", 1, 0), ("all_cold", 1, 8), ("mixed", 1, 4),
                            ("repeated", 4, 4), ("repeated_warm", 4, 4)):
        ref = _raw(cases[name.removesuffix("_warm")], n)
        routes, final = bridge(ref.x, ref.ids, ref.weights, ref.shared)
        _check(name + ".routes", routes, np.float32, ref.routes.shape)
        _check(name + ".final", final, np.uint16, ref.final.shape)
        bad = routes.view(np.uint32) != ref.routes.view(np.uint32)
        counts = bad.sum(axis=-1)
        final_counts = (final != ref.final).sum(axis=-1)
        for row, slot in np.argwhere(counts):
            errors.append(f"{name}: route [{row},{slot}] expert {ref.ids[row, slot]}: "
                          f"{counts[row, slot]} bitwise mismatches")
        if final_counts.any():
            errors.append(f"{name}: final bitwise mismatches by row {final_counts.tolist()}")
        for label, output in (("routes", routes), ("final", final)):
            if not _finite(output):
                errors.append(f"{name}: nonfinite {label}")

        current, cold = _stats(bridge)
        if current != hot:
            errors.append(f"{name}: hot store changed after setup")
        if any(cold[k] != prev[k] for k in ("slots", "slot_bytes", "slab_bytes")):
            errors.append(f"{name}: cold slab changed")
        delta = {k: cold[k] - prev[k] for k in counters}
        hits, misses, size = (delta[k] for k in counters)
        if (min(delta.values()) < 0 or hits + misses != unique
                or not misses <= size <= misses * cold["slot_bytes"]
                or (name == "all_cold" and misses != 8)):
            errors.append(f"{name}: invalid cold counters {delta}")
        if name == "repeated_warm" and cold["slots"] >= unique and (misses or size):
            errors.append(f"{name}: unexpected warm read")
        runs[name] = dict(route_mismatches=counts.tolist(), final_mismatches=final_counts.tolist(),
                          cold_delta=delta, hot=current)
        prev = cold
    return dict(ok=not errors, errors=errors, runs=runs, hot_setup=hot, cold_end=prev)


def worker(upstream, model, tmp, routed=False, reduce_tail=False):
    require_guard()
    if version("mlx") != MLX or version("mlx-metal") != MLX:
        raise ValueError("Pinned MLX and mlx-metal required")
    import mlx.core as mx
    if mx.__version__ != MLX or not mx.metal.is_available():
        raise RuntimeError("Pinned Metal MLX required")
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    mx.set_default_device(mx.gpu)
    if routed:
        from qwen4_moe_oracle import stock_references
        from qwen4_routed_compare import compare as compare_routed
        gate, cases = stock_references(upstream, model)
        raw = (model / "layer_00_meta.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != META:
            raise ValueError("Wrong routed layer metadata")
        index = json.loads(raw)["experts"]["cold_index"]
        sizes = {int(e): entry["nbytes"] for e, entry in index.items()}
    else:
        cases = references(upstream, model)
    mx.synchronize()
    require_guard()
    from qwen4_moe_bridge import open_bridge
    options = {"gate": gate} if routed else {}
    if reduce_tail:
        options["reduce_tail"] = True
    with open_bridge(upstream, model, tmp, **options) as bridge:
        if _stats(bridge)[1]["slots"] < 8:
            raise ValueError("Mixed parity requires at least eight cold slots")
        require_guard()
        if routed:
            results = compare_routed((cases["stock_0"], cases["stock_1"]),
                                     bridge, sizes)
        else:
            results = compare(cases, bridge)
    require_guard()
    with (tmp / "results.json").open("x") as out:
        json.dump(dict(**results, reduce_tail=reduce_tail), out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.add_argument("--routed", action="store_true", help="Run actual stock routing for T1")
    parser.add_argument("--reduce-tail", action="store_true", help="Append T1 reduction to final expert command")
    parser.add_argument("upstream", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        tmp = Path(directory)
        mode = "--routed-worker" if args.routed else "--worker"
        supervise([sys.executable, Path(__file__).resolve(), mode + ("-tail" if args.reduce_tail else ""),
                   args.upstream.resolve(strict=True), args.model.resolve(strict=True), tmp],
                  args.output / "guard.json")
        results = json.loads((tmp / "results.json").read_bytes())
        with (args.output / "parity.json").open("x") as out:
            json.dump(dict(**results, upstream_revision=REVISION, mlx=MLX, layer=0,
                           metadata_sha256=META), out, indent=2)
        if results["ok"] is not True:
            raise SystemExit("Mixed MoE mismatch; see parity.json")


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] in ("--worker", "--routed-worker", "--worker-tail", "--routed-worker-tail"):
        worker(*map(Path, sys.argv[2:]), routed=sys.argv[1].startswith("--routed"),
               reduce_tail=sys.argv[1].endswith("-tail"))
    else:
        main()
