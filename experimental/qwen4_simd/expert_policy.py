"""Select and audit cache policies for the native adaptive worker."""
from pathlib import Path
import re

POLICIES = ("standard", "wide", "auto", "fixed", "lru", "demand")
BASE = 1444937728
LIMIT = 40 * 64 * 1318912


def choose(policy, plan, trace, layers, budget, headroom, base=BASE):
    if policy not in POLICIES or not 0 <= layers <= 40 or budget < 0:
        raise ValueError("Invalid expert policy, layer count or extra MiB")
    if budget and policy != "auto":
        raise ValueError("Use --extra-cache-mib only with auto sizing")
    if trace and (layers or plan or policy != "standard" or Path(trace).exists()):
        raise ValueError("Calibration needs a fresh trace and the standard streamed cache")
    if policy == "auto":
        # Reserve the measured standard footprint plus margin before growing.
        available = min(budget << 20, max(0, headroom - (4 << 30)))
        policy = "wide" if available >= base else "standard"
        if layers or plan:
            raise ValueError("Automatic sizing selects uniform banks only")
    if bool(plan) != (policy in ("fixed", "lru", "demand")):
        raise ValueError("Only fixed, lru and demand require an expert plan")
    flags = {}
    if policy == "wide":
        flags["LAMQ_EXPERT_WIDE"] = "1"
    if plan:
        flags["LAMQ_EXPERT_PLAN"] = str(Path(plan).resolve(strict=True))
        if policy == "lru":
            flags["LAMQ_EXPERT_LRU_ONLY"] = "1"
        elif policy == "demand":
            flags["LAMQ_EXPERT_ON_DEMAND"] = "1"
    if trace:
        flags["LAMQ_EXPERT_TRACE"] = str(Path(trace).absolute())
    if layers:
        flags["Q4_RESIDENT_LAYERS"] = str(layers)
    return policy, flags


def audit(lines, policy, layers, geometry=None):
    def tags(name):
        return [s.split()[1:] for s in lines if s.startswith(name + " ")]

    slots = 2560 if policy == "wide" else 1280
    lower, upper, min_stride, max_stride = geometry or (BASE, BASE, 1318912, 1318912)
    if not (4096 <= min_stride <= max_stride <= 1318912
            and 1280 * 4096 <= lower <= upper <= 1280 * max_stride):
        raise ValueError("Invalid archive bounds")
    minimum, maximum = lower * (slots // 1280), upper * (slots // 1280)
    slab = None
    profiles, promotions = tags("q4profile"), tags("q4promoted")
    if policy in ("lru", "fixed", "demand"):
        if len(profiles) != 1:
            raise ValueError("Missing cache profile")
        enabled, extra, slab, hits, cold = map(int, profiles[0])
        if (enabled != (policy != "lru") or not 0 <= extra <= 10240 or
                not lower + 4096 * extra <= slab <= min(LIMIT, upper + max_stride * extra)
                or min(hits, cold) < 0 or (policy == "lru" and (hits or cold))
                or (policy == "demand" and cold)):
            raise ValueError("Inconsistent cache profile")
        slots += extra
        if policy == "demand":
            if len(promotions) != 1 or len(promotions[0]) != 1 or not 0 <= int(promotions[0][0]) <= extra:
                raise ValueError("Invalid promotion count")
    elif policy not in ("wide", "standard") or profiles:
        raise ValueError("Unexpected cache policy")
    if policy != "demand" and promotions:
        raise ValueError("Unexpected promotion")
    if slab is None:
        banks, = tags("q4banks")
        slab = int(banks[1].removeprefix("slab="))
        if slab % 4096 or not minimum <= slab <= maximum:
            raise ValueError("Invalid cache slab size")
    if tags("q4banks") != [[f"slots={slots // 40}", f"slab={slab}"]]:
        raise ValueError("Unexpected bank allocation")
    records = [s for s in lines if s.startswith("qwen4_layer_cache ")]
    match = len(records) == 1 and re.fullmatch(
        rf"qwen4_layer_cache slots={slots} stride=(\d+) hits=(\d+) misses=(\d+) bytes=(\d+)", records[0])
    if not match:
        raise ValueError("Unexpected expert cache")
    stride, hits, misses, size = map(int, match.groups())
    if stride % 4096 or not min_stride <= stride <= max_stride:
        raise ValueError("Invalid cache stride")
    parts = [list(map(int, row[:5])) for row in tags("q4parts")]
    if (bool(parts) != (layers < 40) or sum(r[3] for r in parts) != misses
            or sum(r[4] for r in parts) != size or hits + misses != sum(8*r[2] for r in parts)):
        raise ValueError("Inconsistent verification traffic")
    return parts


def bank_bounds(model):
    """Bound per-layer slot bytes before the native archive is opened.

    Cold descriptors name exact sizes. For gathered experts the largest
    gate/up and down formats need not belong to the same expert.
    """
    import json
    bounds, minima = [], []
    for layer in range(40):
        meta = json.loads((model / f"layer_{layer:02d}_meta.json").read_bytes())
        e = meta["experts"]
        if (meta["layer_idx"] != layer or not meta["is_split"] or
                (e["num_experts"], e["hidden_size"], e["intermediate_size"]) != (256, 2048, 512)):
            raise ValueError("Unsupported Qwen4 expert geometry")
        cold = max((record["nbytes"] for record in e["cold_index"].values()), default=0)
        hot = 0
        if e["hot_count"]:
            hot = 2048 + 128 + 4096 + 64 + 256
            for key, width in (("gu_formats", 262144), ("dn_formats", 131072)):
                formats = e[key]
                if not formats or set(formats) - {"rtr2", "rtr3", "rtr4"}:
                    raise ValueError("Unsupported gathered expert format")
                hot += width * max(int(name[3:]) for name in formats)
        stride = (max(hot, cold) + 4095) & ~4095
        if not 0 < stride <= 1318912:
            raise ValueError("Unsupported expert stride")
        minima.append((max(cold, 793024 if hot else 0)+4095) & ~4095)
        bounds.append(stride)
    return bounds, (sum(minima)*32, sum(bounds)*32, max(minima), max(bounds))


def preflight(layers, policy, bounds, headroom):
    # Reserve 2.5 GiB for model state, prompt, draft and transient buffers.
    # Profiled banks may grow to their native hard limit.
    bank = LIMIT if policy in ("lru", "fixed", "demand") else sum(bounds) * (64 if policy == "wide" else 32)
    required = bank + 256 * sum(bounds[:layers]) + (5 << 29)
    if required > headroom:
        raise ValueError(f"Expert configuration needs up to {required / 2**30:.2f} GiB "
                         f"with margin, available guarded budget {headroom / 2**30:.2f} GiB")
