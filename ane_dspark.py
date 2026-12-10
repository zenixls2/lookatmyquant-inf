"""Optional fixed-shape Core ML projections and FFNs for Intuit DSpark."""

import time

from profile_intuit_drafter import projections


def compute_plan(model, units):
    """Report compiler device preferences; this is not execution telemetry."""
    try:
        from coremltools.models.compute_plan import MLComputePlan

        plan = MLComputePlan.load_from_path(
            model.get_compiled_model_path(), compute_units=units)
        operations = []

        def walk(block):
            for op in block.operations:
                entry = {"operator": op.operator_name}
                try:
                    usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                    entry.update(
                        preferred_device=(
                            type(usage.preferred_compute_device).__name__ if usage else None),
                        supported_devices=(
                            [type(d).__name__ for d in usage.supported_compute_devices]
                            if usage else []))
                except Exception as exc:
                    entry["unavailable"] = f"{type(exc).__name__}: {exc}"
                operations.append(entry)
                for child in op.blocks:
                    walk(child)

        for function in plan.model_structure.program.functions.values():
            walk(function.block)
        return {"operations": operations}
    except Exception as exc:
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def compile_projection(weight, rows):
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    # Constants are embedded in the program, never supplied on prediction.
    weight = np.array(weight, dtype=np.float16, copy=True, order="C")
    weight.setflags(write=False)

    @mb.program(input_specs=[mb.TensorSpec(shape=(rows, weight.shape[1]),
                                           dtype=types.fp16)],
                opset_version=ct.target.iOS16)
    def program(x):
        return mb.linear(x=x, weight=weight, name="y")

    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(program, convert_to="mlprogram",
                       minimum_deployment_target=ct.target.iOS16,
                       compute_precision=ct.precision.FLOAT16,
                       compute_units=units)
    return model, compute_plan(model, units)


class FixedShapeCoreML:
    """Share the measured host/device boundary and fixed-shape dispatch."""

    def __init__(self, original, models, input_width, mx, np):
        self.original = original
        self.models = models
        self.mx = mx
        self.np = np
        self.input_width = input_width
        self.stats = {"coreml_calls": 0, "fallback_calls": 0,
                      "input_seconds": 0.0, "predict_seconds": 0.0,
                      "output_seconds": 0.0}

    def host_input(self, x):
        return self.np.ascontiguousarray(
            self.np.asarray(x.astype(self.mx.float16)))

    def host_predict(self, model, x):
        return model.predict({"x": x})["y"]

    def device_output(self, y, out_dtype):
        result = self.mx.array(self.np.ascontiguousarray(y)).astype(out_dtype)
        self.mx.eval(result)
        return result

    def __call__(self, x, out_dtype=None):
        if out_dtype is None:
            out_dtype = self.mx.float32
        if (x.ndim != 2 or x.shape[1] != self.input_width
                or x.shape[0] not in self.models):
            self.stats["fallback_calls"] += 1
            return self.original(x, out_dtype=out_dtype)
        start = time.perf_counter()
        host = self.host_input(x)
        transferred = time.perf_counter()
        y = self.host_predict(self.models[x.shape[0]], host)
        predicted = time.perf_counter()
        result = self.device_output(y, out_dtype)
        end = time.perf_counter()
        self.stats["coreml_calls"] += 1
        self.stats["input_seconds"] += transferred - start
        self.stats["predict_seconds"] += predicted - transferred
        self.stats["output_seconds"] += end - predicted
        return result


class CoreMLProjection(FixedShapeCoreML):
    """Preserve the original contract and fall back for uncompiled shapes."""

    def __init__(self, original, models, mx, np):
        super().__init__(original, models, original.w.shape[1], mx, np)
        self.w = original.w
        self.quantized = original.quantized


def select_projections(draft, names):
    available = dict(projections(draft))
    unknown = set(names) - available.keys()
    if unknown:
        raise ValueError(f"unknown projections: {sorted(unknown)}")
    return [(name, available[name]) for name in dict.fromkeys(names)]


def build_projection(original, rows):
    import mlx.core as mx
    import numpy as np

    if original.quantized:
        raise ValueError("expected original dense Intuit weights")
    weight = np.asarray(original.w.astype(mx.float16))
    models, report = {}, []
    for count in dict.fromkeys(rows):
        start = time.perf_counter()
        models[count], plan = compile_projection(weight, count)
        report.append({"rows": count, "shape": list(weight.shape),
                       "setup_seconds": time.perf_counter() - start,
                       "compute_plan": plan})
    return CoreMLProjection(original, models, mx, np), report


def use_coreml_projections(draft, names, rows):
    adapters, reports = {}, {}
    for name, original in select_projections(draft, names):
        adapters[name], reports[name] = build_projection(original, rows)
    for name, adapter in adapters.items():
        if name.startswith("layer"):
            layer, key = name.split(".")
            draft.layers[int(layer[5:])][key] = adapter
        else:
            setattr(draft, name, adapter)
    return adapters, reports


FFN_ROWS = 8
FFN_PRECISION = (
    "FP16 projections, SiLU/product and residual; FP32 RMS reduction and "
    "normalization; BF16 input/output. Internal upstream BF16 roundings "
    "after norm, gate/up, activation/product and down are replaced by FP16. "
    "FP16 range is narrower than BF16; residual output converts back to BF16."
)


def compile_ffn(norm, gate_up, down, eps):
    """One fixed block, with constants resident in the compiled model."""
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    hidden, intermediate = down.shape
    if norm.shape != (hidden,) or gate_up.shape != (2 * intermediate, hidden):
        raise ValueError("incompatible DSpark FFN weight shapes")

    @mb.program(input_specs=[mb.TensorSpec(shape=(FFN_ROWS, hidden), dtype=types.fp16)],
                opset_version=ct.target.iOS16)
    def program(x):
        xf = mb.cast(x=x, dtype="fp32")
        mean = mb.reduce_mean(x=mb.mul(x=xf, y=xf), axes=[-1], keep_dims=True)
        scale = mb.rsqrt(x=mb.add(x=mean, y=np.float32(eps)))
        normalized = mb.mul(x=mb.mul(x=xf, y=scale), y=norm)
        gu = mb.linear(x=mb.cast(x=normalized, dtype="fp16"), weight=gate_up)
        gate, up = mb.split(x=gu, num_splits=2, axis=-1)
        product = mb.mul(x=mb.mul(x=gate, y=mb.sigmoid(x=gate)), y=up)
        delta = mb.linear(x=product, weight=down)
        return mb.add(x=x, y=delta, name="y")

    units = ct.ComputeUnit.CPU_AND_NE
    # Explicit tensor dtypes above keep the RMS sum of squares in FP32,
    # avoiding FP16 overflow even when the normalized output fits in FP16.
    model = ct.convert(program, convert_to="mlprogram",
                       minimum_deployment_target=ct.target.iOS16,
                       compute_precision=ct.precision.FLOAT32,
                       compute_units=units)
    return model, compute_plan(model, units)


def original_ffn(layer, eps, mx, silu_mul):
    def run(x, out_dtype=None):
        mn = mx.fast.rms_norm(x, layer["post_ln"], eps)
        gu = layer["gate_up_proj"](mn, out_dtype=mx.bfloat16)
        result = x + layer["down_proj"](silu_mul(gu), out_dtype=mx.bfloat16)
        return result if out_dtype is None else result.astype(out_dtype)

    return run


def build_ffn(layer, eps):
    import mlx.core as mx
    import numpy as np
    from runtime_mlx.inkling.drafter import _silu_mul_compiled

    gate_up, down = layer["gate_up_proj"], layer["down_proj"]
    if gate_up.quantized or down.quantized:
        raise ValueError("expected original dense Intuit weights")
    if isinstance(gate_up, CoreMLProjection) or isinstance(down, CoreMLProjection):
        raise ValueError("fused FFN cannot overlap Core ML projections")
    norm = np.asarray(layer["post_ln"].astype(mx.float32))
    gate_weight = np.asarray(gate_up.w.astype(mx.float16))
    down_weight = np.asarray(down.w.astype(mx.float16))
    start = time.perf_counter()
    model, plan = compile_ffn(norm, gate_weight, down_weight, eps)
    adapter = FixedShapeCoreML(
        original_ffn(layer, eps, mx, _silu_mul_compiled),
        {FFN_ROWS: model}, down_weight.shape[0], mx, np)
    return adapter, {
        "rows": FFN_ROWS, "gate_up_shape": list(gate_weight.shape),
        "down_shape": list(down_weight.shape),
        "weight_bytes": norm.nbytes + gate_weight.nbytes + down_weight.nbytes,
        "setup_seconds": time.perf_counter() - start,
        "compute_plan": plan, "precision": FFN_PRECISION,
    }


def mlx_fp16_ffn(layer, eps, mx):
    """Matched FP16 graph, including the FP32 RMS normalization."""
    norm = layer["post_ln"].astype(mx.float32)
    gate_up = layer["gate_up_proj"].w.astype(mx.float16)
    down = layer["down_proj"].w.astype(mx.float16)
    mx.eval(norm, gate_up, down)

    def run(x):
        x = x.astype(mx.float16)
        mn = mx.fast.rms_norm(x.astype(mx.float32), norm, eps).astype(mx.float16)
        gate, up = mx.split(mn @ gate_up.T, 2, axis=-1)
        return (x + ((gate * mx.sigmoid(gate)) * up) @ down.T).astype(mx.bfloat16)

    return run


def checked_block8_runner(draft, indices):
    import hashlib
    import inspect
    import textwrap

    if draft.block_size != FFN_ROWS:
        raise ValueError("fused Core ML graph requires a block-8 drafter")
    indices = list(dict.fromkeys(indices))
    if any(i < 0 or i >= len(draft.layers) for i in indices):
        raise ValueError("unknown DSpark layer")
    original = draft._run_3layers
    source = textwrap.dedent(inspect.getsource(original))
    # The upstream has no FFN hook. Reject changed attention/cache logic rather
    # than silently substituting an obsolete implementation.
    if hashlib.sha256(source.encode()).hexdigest() != (
            "fb1c75114889acf52e0cd1945ef549ae36043b4d5c4bc55625b1cd87c2040c35"):
        raise ValueError("unsupported upstream DSpark _run_3layers implementation")
    return original, indices


def use_coreml_ffns(draft, indices):
    """Install an instance-local block-8 runner for the inspected upstream version."""
    from types import MethodType

    original, indices = checked_block8_runner(draft, indices)
    adapters, reports = {}, {}
    for i in indices:
        adapters[i], reports[i] = build_ffn(draft.layers[i], draft.eps)

    def run(self, anc_emb, n_toks=None):
        count = self.block_size if n_toks is None else max(2, min(int(n_toks), self.block_size))
        if count != FFN_ROWS:
            for adapter in adapters.values():
                adapter.stats["fallback_calls"] += 1
            return original(anc_emb, n_toks)
        return run_block8(self, anc_emb, adapters)

    draft._run_3layers = MethodType(run, draft)
    return ({f"layer{i}.ffn": adapter for i, adapter in adapters.items()},
            {f"layer{i}.ffn": report for i, report in reports.items()})


def run_block8(draft, anc_emb, adapters, layer_adapters=None):
    """Upstream block-8 runner with optional full-layer or FFN interception."""
    import mlx.core as mx
    from runtime_mlx.inkling.drafter import _silu_mul_compiled, rms_norm

    masks = mx.broadcast_to(draft.mask_embed[None, :], (FFN_ROWS - 1, draft.hidden_size))
    h = mx.concatenate([anc_emb.astype(mx.bfloat16)[None, :], masks], axis=0)
    q_dim = draft._q_dim
    qk_dim = q_dim + draft._kv_dim
    off = draft.ctx_len

    for i, layer in enumerate(draft.layers):
        if layer_adapters and i in layer_adapters:
            adapter = layer_adapters[i]
            if adapter.fits(draft, i):
                h = adapter(draft, i, h)
                continue
            adapter.stats["fallback_calls"] += 1
        res = h
        xn = mx.fast.rms_norm(h, layer["in_ln"], draft.eps)
        qkv = layer["qkv_proj"](xn, out_dtype=mx.bfloat16)
        q = qkv[:, :q_dim].reshape(1, FFN_ROWS, draft.num_heads, draft.head_dim)
        k = qkv[:, q_dim:qk_dim].reshape(1, FFN_ROWS, draft.num_kv_heads, draft.head_dim)
        v = qkv[:, qk_dim:].reshape(1, FFN_ROWS, draft.num_kv_heads, draft.head_dim)
        v = v.transpose(0, 2, 1, 3).astype(mx.float16)
        q = mx.fast.rope(
            mx.fast.rms_norm(q, layer["q_norm"], draft.eps).transpose(0, 2, 1, 3),
            draft.head_dim, traditional=False, base=draft.rope_theta, scale=1.0,
            offset=off).astype(mx.float16)
        k = mx.fast.rope(
            mx.fast.rms_norm(k, layer["k_norm"], draft.eps).transpose(0, 2, 1, 3),
            draft.head_dim, traditional=False, base=draft.rope_theta, scale=1.0,
            offset=off).astype(mx.float16)

        cur = draft._ctx_cur[i]
        draft._ensure_ctx_cap(i, cur + FFN_ROWS)
        draft.ctx_k[i][:, :, cur:cur + FFN_ROWS, :] = k
        draft.ctx_v[i][:, :, cur:cur + FFN_ROWS, :] = v
        lo = max(0, cur - draft.window) if i in draft.local_layers else 0
        keys = draft.ctx_k[i][:, :, lo:cur + FFN_ROWS, :]
        values = draft.ctx_v[i][:, :, lo:cur + FFN_ROWS, :]
        attn_out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=draft._sdpa_scale)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(
            FFN_ROWS, draft.num_heads * draft.head_dim).astype(mx.bfloat16)
        h = res + layer["o_proj"](attn_out, out_dtype=mx.bfloat16)

        if i in adapters:
            h = adapters[i](h, out_dtype=mx.bfloat16)
        else:
            h = original_ffn(layer, draft.eps, mx, _silu_mul_compiled)(h)
    return rms_norm(h, draft.final_norm, draft.eps)
