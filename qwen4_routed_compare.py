"""Layer-zero T1 parity. Only hidden and gated shared rows enter native dispatch."""
from itertools import combinations

import numpy as np

from parity_native_qwen4_moe import _check, _finite, _raw, _stats


def compare(rows, bridge, cold_bytes):
    first, second = (_raw(row, 1) for row in rows)
    if np.array_equal(first.x, second.x):
        raise ValueError("Expected two different hidden states")
    hot, prev = _stats(bridge)
    keys = ("hits", "misses", "read_bytes")
    if (any(prev[k] for k in keys) or prev["slots"] < 8 or
            hot["experts"] + len(cold_bytes) != 256):
        raise ValueError("Invalid layer-zero cache setup")
    errors, runs = [], []
    for i, ref in enumerate((first, first, second, second)):
        if not np.isclose(ref.weights.sum(), 1) or np.any(ref.weights < 0):
            raise ValueError("Invalid normalized reference")
        record = dict(ids=ref.ids[0].tolist())
        outputs = bridge(ref.x, ref.shared)
        for key, value in zip(("ids", "weights", "routes", "final"), outputs, strict=True):
            target = getattr(ref, key)
            _check(key, value, target.dtype, target.shape)
            bits = np.uint16 if target.dtype == np.uint16 else np.uint32
            count = int(np.count_nonzero(value.view(bits) != target.view(bits)))
            record[key+"_mismatches"] = count
            if count or not _finite(value):
                errors.append(f"call {i}: {key} differs")
        current, cold = _stats(bridge)
        if current != hot or any(cold[k] != prev[k] for k in ("slots", "slot_bytes", "slab_bytes")):
            errors.append(f"call {i}: storage changed")
        requested = [cold_bytes[e] for e in record["ids"] if e in cold_bytes]
        hits, misses, size = (cold[k]-prev[k] for k in keys)
        record["cold_delta"] = dict(zip(keys, (hits, misses, size)))
        if (min(hits, misses, size) < 0 or hits+misses != len(requested)
                or (i == 0 and (hits or size != sum(requested)))
                or (i % 2 and (misses or size))
                or not any(sum(group) == size for group in combinations(requested, misses))):
            errors.append(f"call {i}: inconsistent cache accounting")
        runs.append(record)
        prev = cold
    return dict(ok=not errors, errors=errors, runs=runs, hot_setup=hot, cold_end=prev)
