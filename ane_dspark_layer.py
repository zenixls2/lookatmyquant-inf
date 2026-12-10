"""Fixed-context Core ML full attention + FFN layer for DSpark.

Historical KV enters as explicit padded tensors; newly projected KV returns
to the upstream cache. No persistent Core ML state or target changes are
required. Over-capacity histories and non-eight-row calls use upstream MLX.
"""

import time
from types import MethodType

from ane_dspark import (FFN_ROWS, CoreMLProjection, checked_block8_runner,
                        compute_plan, run_block8)


def mil_layer(x, past_k, past_v, mask, cos, sin, weights, heads, kv_heads, dim,
              eps, scale, fp16_norm=False, *, conv_layout=False):
    import numpy as np
    from coremltools.converters.mil import Builder as mb

    q_width, kv_width = heads * dim, kv_heads * dim
    groups = np.repeat(np.arange(kv_heads, dtype=np.int32), heads // kv_heads)

    def norm(x, name):
        # Channel-first residuals keep the dense path in ANE-style BCHW.
        # Per-head Q/K normalization still uses the last dimension.
        axis = 1 if len(x.shape) == 4 else -1
        weight = weights[name]
        if axis == 1:
            weight = weight.reshape(1, -1, 1, 1)
        if fp16_norm:
            # Rescale before squaring to avoid overflow and underflow.
            floor = np.float16(np.sqrt(eps))
            magnitude = mb.maximum(x=mb.reduce_max(x=mb.abs(x=x), axes=[axis],
                                                   keep_dims=True), y=floor)
            scaled = mb.real_div(x=x, y=magnitude)
            epsilon = mb.real_div(x=floor, y=magnitude)
            mean = mb.reduce_mean(x=mb.mul(x=scaled, y=scaled), axes=[axis], keep_dims=True)
            inverse = mb.rsqrt(x=mb.add(x=mean, y=mb.mul(x=epsilon, y=epsilon)))
            return mb.mul(x=mb.mul(x=scaled, y=inverse), y=weight.astype(np.float16))
        xf = mb.cast(x=x, dtype="fp32")
        mean = mb.reduce_mean(x=mb.mul(x=xf, y=xf), axes=[axis], keep_dims=True)
        normalized = mb.mul(x=xf, y=mb.rsqrt(x=mb.add(x=mean, y=np.float32(eps))))
        return mb.cast(x=mb.mul(x=normalized, y=weight), dtype="fp16")

    def rotate(x, cos, sin):
        a, b = mb.split(x=x, num_splits=2, axis=-1)
        return mb.concat(values=[
            mb.sub(x=mb.mul(x=a, y=cos), y=mb.mul(x=b, y=sin)),
            mb.add(x=mb.mul(x=b, y=cos), y=mb.mul(x=a, y=sin))], axis=-1)

    def as_heads(x, count):
        if conv_layout:
            return mb.transpose(x=mb.reshape(x=x, shape=(count, dim, FFN_ROWS)),
                                perm=[0, 2, 1])
        return mb.transpose(x=mb.reshape(x=x, shape=(FFN_ROWS, count, dim)),
                            perm=[1, 0, 2])

    def project(x, name):
        weight = weights[name]
        if conv_layout:
            return mb.conv(x=x, weight=weight[:, :, None, None], pad_type="valid")
        return mb.linear(x=x, weight=weight)

    channel_axis = 1 if conv_layout else -1
    qkv = project(norm(x, "in_ln"), "qkv_proj")
    q, k, v = mb.split(x=qkv, split_sizes=[q_width, kv_width, kv_width], axis=channel_axis)
    q = rotate(norm(as_heads(q, heads), "q_norm"), cos, sin)
    k = rotate(norm(as_heads(k, kv_heads), "k_norm"), cos, sin)
    v = as_heads(v, kv_heads)
    keys = mb.gather(x=mb.concat(values=[past_k, k], axis=1), indices=groups, axis=0)
    values = mb.gather(x=mb.concat(values=[past_v, v], axis=1), indices=groups, axis=0)
    scores = mb.matmul(x=mb.mul(x=q, y=np.float16(scale)), y=keys, transpose_y=True)
    probs = mb.softmax(x=mb.add(x=scores, y=mask), axis=-1)
    attn = mb.matmul(x=probs, y=values)
    if conv_layout:
        attn = mb.reshape(x=mb.transpose(x=attn, perm=[0, 2, 1]),
                          shape=(1, q_width, 1, FFN_ROWS))
    else:
        attn = mb.reshape(x=mb.transpose(x=attn, perm=[1, 0, 2]),
                          shape=(FFN_ROWS, q_width))
    h = mb.add(x=x, y=project(attn, "o_proj"))
    gu = project(norm(h, "post_ln"), "gate_up_proj")
    gate, up = mb.split(x=gu, num_splits=2, axis=channel_axis)
    product = mb.mul(x=mb.mul(x=gate, y=mb.sigmoid(x=gate)), y=up)
    y = mb.add(x=h, y=project(product, "down_proj"))
    return y, k, v


def compile_layer(weights, heads, kv_heads, dim, past, eps, scale):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    hidden = weights["in_ln"].size
    if heads % kv_heads or dim % 2 or past < 1:
        raise ValueError("invalid fixed layer geometry")
    def spec(shape):
        return mb.TensorSpec(shape=shape, dtype=types.fp16)

    state_shape = (kv_heads, past, dim)
    rope_shape = (1, FFN_ROWS, dim // 2)

    @mb.program(input_specs=[spec((FFN_ROWS, hidden)), spec(state_shape),
                             spec(state_shape), spec((1, 1, past + FFN_ROWS)),
                             spec(rope_shape), spec(rope_shape)],
                opset_version=ct.target.iOS16)
    def program(x, past_k, past_v, mask, cos, sin):
        y, k, v = mil_layer(x, past_k, past_v, mask, cos, sin, weights,
                            heads, kv_heads, dim, eps, scale)
        y = mb.identity(x=y, name="y")
        return y, mb.identity(x=k, name="new_k"), mb.identity(x=v, name="new_v")

    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(program, convert_to="mlprogram",
                       minimum_deployment_target=ct.target.iOS16,
                       compute_precision=ct.precision.FLOAT32, compute_units=units)
    return model, compute_plan(model, units)


def retained_context(draft, index):
    cur = draft._ctx_cur[index]
    return min(cur, draft.window) if index in draft.local_layers else cur


def cache_inputs(draft, index, capacity, np):
    """Right-pad historical cache; all eight new tokens attend bidirectionally."""
    cur = draft._ctx_cur[index]
    length = retained_context(draft, index)
    shape = (draft.num_kv_heads, capacity, draft.head_dim)
    inputs = {}
    for name, cache in (("past_k", draft.ctx_k), ("past_v", draft.ctx_v)):
        data = np.zeros(shape, np.float16)
        if length:
            data[:, :length, :] = np.asarray(cache[index][0, :, cur-length:cur, :])
        inputs[name] = data
    mask = np.zeros((1, 1, capacity + FFN_ROWS), np.float16)
    mask[:, :, length:capacity] = -np.inf
    inputs["mask"] = mask
    return inputs


def rope_inputs(draft, np):
    freqs = draft.rope_theta ** (-np.arange(0, draft.head_dim, 2, dtype=np.float32)
                                / draft.head_dim)
    angles = np.arange(draft.ctx_len, draft.ctx_len + FFN_ROWS,
                       dtype=np.float32)[None, :, None] * freqs
    return {"cos": np.cos(angles).astype(np.float16),
            "sin": np.sin(angles).astype(np.float16)}


def layer_inputs(draft, index, h, capacity, mx, np):
    return {"x": np.ascontiguousarray(h.astype(mx.float16)),
            **cache_inputs(draft, index, capacity, np), **rope_inputs(draft, np)}


class CoreMLLayer:
    def __init__(self, model, capacity, mx, np):
        self.model, self.capacity, self.mx, self.np = model, capacity, mx, np
        self.stats = dict(coreml_calls=0, fallback_calls=0, input_seconds=0.0,
                          predict_seconds=0.0, output_seconds=0.0)

    def fits(self, draft, index):
        return retained_context(draft, index) <= self.capacity

    def __call__(self, draft, index, h):
        mx = self.mx
        start = time.perf_counter()
        inputs = layer_inputs(draft, index, h, self.capacity, mx, self.np)
        transferred = time.perf_counter()
        outputs = self.model.predict(inputs)
        predicted = time.perf_counter()
        # Preserve original ownership: speculative K/V are written but _ctx_cur
        # advances only through the upstream accepted-context update.
        k, v = (mx.array(self.np.ascontiguousarray(outputs[name]))[None, ...]
                for name in ("new_k", "new_v"))
        y = mx.array(self.np.ascontiguousarray(outputs["y"])).astype(mx.bfloat16)
        cur = draft._ctx_cur[index]
        draft._ensure_ctx_cap(index, cur + FFN_ROWS)
        draft.ctx_k[index][:, :, cur:cur + FFN_ROWS, :] = k
        draft.ctx_v[index][:, :, cur:cur + FFN_ROWS, :] = v
        mx.eval(y, draft.ctx_k[index], draft.ctx_v[index])
        end = time.perf_counter()
        self.stats["coreml_calls"] += 1
        self.stats["input_seconds"] += transferred - start
        self.stats["predict_seconds"] += predicted - transferred
        self.stats["output_seconds"] += end - predicted
        return y


def layer_weights(draft, index):
    import mlx.core as mx
    import numpy as np

    layer = draft.layers[index]
    weights = {}
    for name in ("in_ln", "q_norm", "k_norm", "post_ln"):
        weights[name] = np.asarray(layer[name].astype(mx.float32))
    for name in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
        projection = layer[name]
        if projection.quantized or isinstance(projection, CoreMLProjection):
            raise ValueError("full layer requires original dense Intuit weights")
        weights[name] = np.asarray(projection.w.astype(mx.float16))
    return weights


def build_layer(draft, index, capacity):
    import mlx.core as mx
    import numpy as np

    weights = layer_weights(draft, index)
    start = time.perf_counter()
    model, plan = compile_layer(weights, draft.num_heads, draft.num_kv_heads,
                                draft.head_dim, capacity, draft.eps, draft._sdpa_scale)
    return CoreMLLayer(model, capacity, mx, np), {
        "rows": FFN_ROWS, "past_capacity": capacity,
        "weight_bytes": sum(w.nbytes for w in weights.values()),
        "past_state_bytes_per_call": 4 * draft.num_kv_heads * capacity * draft.head_dim,
        "new_state_bytes_per_call": 4 * draft.num_kv_heads * FFN_ROWS * draft.head_dim,
        "setup_seconds": time.perf_counter() - start, "compute_plan": plan,
        "precision": "FP16 projections, RoPE, attention, FFN and residuals; "
                     "FP32 RMS normalization; BF16 hidden boundaries; FP16 cache",
    }


def use_coreml_layers(draft, indices, capacity):
    if capacity < 1:
        raise ValueError("positive static past capacity required")
    original, indices = checked_block8_runner(draft, indices)
    adapters, reports = {}, {}
    for index in indices:
        adapters[index], reports[index] = build_layer(draft, index, capacity)

    def run(self, anc_emb, n_toks=None):
        count = self.block_size if n_toks is None else max(2, min(int(n_toks), self.block_size))
        if count != FFN_ROWS:
            for adapter in adapters.values():
                adapter.stats["fallback_calls"] += 1
            return original(anc_emb, n_toks)
        return run_block8(self, anc_emb, {}, adapters)

    draft._run_3layers = MethodType(run, draft)
    return ({f"layer{i}.full": adapter for i, adapter in adapters.items()},
            {f"layer{i}.full": report for i, report in reports.items()})
