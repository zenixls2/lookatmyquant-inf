"""Build-time Qwen4 shape checks and reachable expert dispatch masks."""

from collections import Counter
from hashlib import sha256
import json

FORMATS = {"rtr2": 4, "rtr3": 5, "rtr4": 6}
SIDES = {"gu": (1024, 2048), "dn": (2048, 512)}


def layer_plan(meta, layer):
    if meta["layer_idx"] != layer or meta["is_split"] is not True:
        raise ValueError(f"layer {layer}: expected split metadata")
    experts = meta["experts"]
    if tuple(experts[k] for k in ("num_experts", "hidden_size", "intermediate_size")) != (
        256,
        2048,
        512,
    ):
        raise ValueError(f"layer {layer}: unsupported expert dimensions")
    shapes = {"mlp.shared_expert." + k + "_proj": [512, 2048] for k in ("gate", "up")}
    shapes["mlp.shared_expert.down_proj"] = [2048, 512]
    if layer % 4 == 3:
        shapes.update(
            {
                "self_attn." + k + "_proj": [r, c]
                for k, r, c in [("q", 8192, 2048), ("k", 512, 2048), ("v", 512, 2048), ("o", 2048, 4096)]
            }
        )
    else:
        shapes.update(
            {
                "linear_attn.in_proj_qkv": [8192, 2048],
                "linear_attn.in_proj_z": [4096, 2048],
                "linear_attn.out_proj": [2048, 4096],
            }
        )
    for key, shape in shapes.items():
        if meta["linears"][key]["shape"] != shape:
            raise ValueError(f"layer {layer}: unexpected {key} shape")
    result = {"linears": {k: [*v, meta["linears"][k]["fmt"]] for k, v in shapes.items()}}
    for side in SIDES:
        counts = Counter({k: v["count"] for k, v in experts[side + "_formats"].items()})
        if (
            any(type(n) is not int or n <= 0 for n in counts.values())
            or sum(counts.values()) != experts["hot_count"]
            or len(experts["cold_index"]) != experts["cold_count"]
        ):
            raise ValueError(f"layer {layer}: inconsistent {side} split")
        counts.update(e[side + "_fmt"] for e in experts["cold_index"].values())
        allowed = {"rtr2", "rtr3"} if side == "gu" else set(FORMATS)
        if sum(counts.values()) != 256 or not counts.keys() <= allowed:
            raise ValueError(f"layer {layer}: unsupported {side} expert mix {counts}")
        result[side] = {"mask": sum(1 << FORMATS[k] for k in counts), "counts": dict(counts)}
    return result


def plan(model):
    layers, digest = [], sha256()
    for i in range(40):
        raw = (model / f"layer_{i:02d}_meta.json").read_bytes()
        digest.update(sha256(raw).digest())
        layers.append(layer_plan(json.loads(raw), i))
    projections = {}
    for side, shape in SIDES.items():
        union = 0
        masks = set()
        for layer in layers:
            mask = layer[side]["mask"]
            union |= mask
            # Any nonempty subset may be selected dynamically by the router.
            subset = mask
            while subset:
                masks.add(subset)
                subset = (subset - 1) & mask
        projections[side] = dict(shape=shape, union=union, masks=sorted(masks | {union}))
    return dict(schema=1, metadata_sha256=digest.hexdigest(), layers=layers, projections=projections)
