"""Fixed block-8 DSpark graph, with optional committed FP16 MLState."""

import time
from types import MethodType

from ane_dspark import FFN_ROWS, checked_block8_runner, compute_plan
from ane_dspark_layer import cache_inputs, layer_weights, mil_layer, retained_context, rope_inputs

LAYERS = 3


def build_backbone_program(weights, heads, kv_heads, dim, past, eps, scale,
                           fp16_norm=True, *, resident=False, conv_layout=False):
    """Construct the fixed MIL graph without loading a model or running inference."""
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    if len(weights) != LAYERS or heads % kv_heads or dim % 2 or past < 1:
        raise ValueError("invalid fixed backbone geometry")
    if fp16_norm and not 0 < eps < 1:
        raise ValueError("invalid RMS epsilon for FP16 normalization")
    hidden = weights[0]["in_ln"].size

    def spec(shape):
        return mb.TensorSpec(shape=shape, dtype=types.fp16)

    state_shape = (LAYERS, kv_heads, past, dim)
    rope_shape = (1, FFN_ROWS, dim // 2)

    def backbone(x, past_k, past_v, mask, cos, sin):
        keys, values = [], []
        if conv_layout:
            x = mb.reshape(x=mb.transpose(x=x, perm=[1, 0]),
                           shape=(1, hidden, 1, FFN_ROWS))
        for i, layer in enumerate(weights):
            def layer_state(tensor):
                return mb.slice_by_index(x=tensor, begin=[i, 0, 0, 0],
                                         end=[i + 1, 0, 0, 0],
                                         end_mask=[False, True, True, True],
                                         squeeze_mask=[True, False, False, False])

            k, v, m = (layer_state(tensor) for tensor in (past_k, past_v, mask))
            x, k, v = mil_layer(x, k, v, m, cos, sin, layer, heads, kv_heads,
                                dim, eps, scale, fp16_norm=fp16_norm,
                                conv_layout=conv_layout)
            keys.append(k)
            values.append(v)
        if conv_layout:
            x = mb.transpose(x=mb.reshape(x=x, shape=(hidden, FFN_ROWS)), perm=[1, 0])
        return (mb.identity(x=x, name="y"), mb.stack(values=keys, axis=0, name="new_k"),
                mb.stack(values=values, axis=0, name="new_v"))

    mask_spec = spec((LAYERS, 1, 1, past + FFN_ROWS))
    if resident:
        width = min(FFN_ROWS, past)
        delta_shape = (LAYERS, kv_heads, width, dim)
        def state():
            return mb.StateTensorSpec(shape=state_shape, dtype=types.fp16)

        @mb.program(input_specs=[spec((FFN_ROWS, hidden)), state(), state(),
                                 spec(delta_shape), spec(delta_shape),
                                 mb.TensorSpec(shape=(past,), dtype=types.int32),
                                 spec((1, 1, past, 1)),
                                 mask_spec, spec(rope_shape), spec(rope_shape)],
                    opset_version=ct.target.iOS18)
        def program(x, cache_k, cache_v, delta_k, delta_v, slots, active, mask, cos, sin):
            def update(cache, delta):
                old = mb.read_state(input=cache)
                # Expand the small host delta inside the graph. A per-slot
                # selector preserves all previous state outside committed rows.
                rows = mb.gather(x=delta, indices=slots, axis=2)
                new = mb.select(cond=mb.greater(x=active, y=np.float16(0)),
                                a=rows, b=old)
                committed = mb.coreml_update_state(state=cache, value=new)
                # Local windows can mask old slots containing large/nonfinite
                # values. Match explicit right-padding by zeroing masked KV
                # before the attention matmuls, not after computing scores.
                historical = mb.slice_by_index(x=mask, begin=[0, 0, 0, 0],
                                               end=[0, 0, 0, past],
                                               end_mask=[True, True, True, False])
                visible = mb.transpose(x=mb.equal(x=historical, y=np.float16(0)),
                                       perm=[0, 1, 3, 2])
                return mb.select(cond=visible, a=committed, b=np.float16(0))

            return backbone(x, update(cache_k, delta_k), update(cache_v, delta_v),
                            mask, cos, sin)
    else:
        @mb.program(input_specs=[spec((FFN_ROWS, hidden)), spec(state_shape), spec(state_shape),
                                 mask_spec, spec(rope_shape), spec(rope_shape)],
                    opset_version=ct.target.iOS16)
        def program(x, past_k, past_v, mask, cos, sin):
            return backbone(x, past_k, past_v, mask, cos, sin)

    return program


def compile_backbone(weights, heads, kv_heads, dim, past, eps, scale, fp16_norm=True,
                     *, resident=False, compute_units=None, conv_layout=False):
    import coremltools as ct

    program = build_backbone_program(weights, heads, kv_heads, dim, past, eps, scale,
                                     fp16_norm, resident=resident, conv_layout=conv_layout)
    units = compute_units or ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(program, convert_to="mlprogram",
                       minimum_deployment_target=ct.target.iOS18 if resident else ct.target.iOS16,
                       compute_precision=ct.precision.FLOAT32, compute_units=units)
    return model, compute_plan(model, units)


def backbone_inputs(draft, h, capacity, mx, np):
    states = [cache_inputs(draft, i, capacity, np) for i in range(LAYERS)]
    return {"x": np.ascontiguousarray(h.astype(mx.float16)),
            **{name: np.stack([state[name] for state in states])
               for name in ("past_k", "past_v", "mask")}, **rope_inputs(draft, np)}


class CoreMLBackbone:
    def __init__(self, model, capacity, mx, np):
        self.model, self.capacity, self.mx, self.np = model, capacity, mx, np
        self.stats = dict(coreml_calls=0, fallback_calls=0, nonfinite_calls=0,
                          input_seconds=0.0, predict_seconds=0.0, output_seconds=0.0)

    def fits(self, draft):
        return all(retained_context(draft, i) <= self.capacity for i in range(LAYERS))

    def __call__(self, draft, h):
        mx, np = self.mx, self.np
        start = time.perf_counter()
        inputs = self.inputs(draft, h)
        transferred = time.perf_counter()
        outputs = self.predict(inputs)
        predicted = time.perf_counter()
        self.stats["coreml_calls"] += 1
        self.stats["input_seconds"] += transferred - start
        self.stats["predict_seconds"] += predicted - transferred
        # FP16 has narrower range than BF16. Do not publish any speculative
        # state when the graph overflowed; let upstream recompute the block.
        if not all(np.isfinite(outputs[name]).all() for name in ("y", "new_k", "new_v")):
            self.stats["nonfinite_calls"] += 1
            return None
        y = mx.array(np.ascontiguousarray(outputs["y"])).astype(mx.bfloat16)
        k, v = (mx.array(np.ascontiguousarray(outputs[name])) for name in ("new_k", "new_v"))
        for i in range(LAYERS):
            cur = draft._ctx_cur[i]
            draft._ensure_ctx_cap(i, cur + FFN_ROWS)
            draft.ctx_k[i][:, :, cur:cur + FFN_ROWS, :] = k[i][None, ...]
            draft.ctx_v[i][:, :, cur:cur + FFN_ROWS, :] = v[i][None, ...]
        mx.eval(y, *draft.ctx_k, *draft.ctx_v)
        self.stats["output_seconds"] += time.perf_counter() - predicted
        return y

    def inputs(self, draft, h):
        return backbone_inputs(draft, h, self.capacity, self.mx, self.np)

    def predict(self, inputs):
        return self.model.predict(inputs)


class ResidentCoreMLBackbone(CoreMLBackbone):
    """Mirror committed target KV in MLState; speculative KV stays upstream.

    Absolute slots are relative to the first retained position. Local-layer
    masking follows the upstream window even after its host cache compacts.
    """
    def __init__(self, model, capacity, mx, np):
        super().__init__(model, capacity, mx, np)
        self.width = min(FFN_ROWS, capacity)
        self.bound = None
        self.resident = None
        self.owner = object()
        self.stats.update(state_rebuilds=0, state_seed_bytes=0, state_delta_bytes=0)

    def invalidate(self):
        self.resident = None
        if self.bound is not None:
            self.bound.pop("_coreml_backbone_state", None)

    def bind(self, context):
        self.bound = context
        state = context.get("_coreml_backbone_state")
        self.resident = (state if state is not None and state["owner"] is self.owner
                         and state["context_id"] == id(context) else None)

    def detach(self):
        self.bound = None
        self.resident = None

    def starts(self, draft):
        return [draft.ctx_len - retained_context(draft, i) for i in range(LAYERS)]

    def inputs(self, draft, h):
        np = self.np
        end = draft.ctx_len
        starts = self.starts(draft)
        origin = min(starts)
        shape = (LAYERS, draft.num_kv_heads, self.capacity, draft.head_dim)
        state = self.resident
        if (state is None or origin < state["origin"] or end < state["end"]
                or state["host_k"] is not draft.ctx_k or state["host_v"] is not draft.ctx_v
                or (end == state["end"] and starts != state["starts"])
                or end - state["end"] > self.width
                or end - state["origin"] > self.capacity
                or any(start < prev for start, prev in zip(starts, state["starts"]))):
            self.invalidate()
            mlstate = self.model.make_state()
            for name, cache in (("cache_k", draft.ctx_k), ("cache_v", draft.ctx_v)):
                # Coremltools' public Python state bridge accepts float32 host
                # arrays even for FP16 state. Conversion preserves FP16 values.
                seed = np.zeros(shape, np.float32)
                for i, start in enumerate(starts):
                    length = end - start
                    cur = draft._ctx_cur[i]
                    if length:
                        seed[i, :, start-origin:end-origin] = np.asarray(
                            cache[i][0, :, cur-length:cur, :])
                mlstate.write_state(name, seed)
                self.stats["state_seed_bytes"] += seed.nbytes
            state = dict(owner=self.owner, mlstate=mlstate, origin=origin,
                         context_id=id(self.bound),
                         host_k=draft.ctx_k, host_v=draft.ctx_v,
                         end=end, starts=starts)
            self.resident = state
            if self.bound is not None:
                self.bound["_coreml_backbone_state"] = state
            self.stats["state_rebuilds"] += 1

        origin = state["origin"]
        count = end - state["end"]
        first = min(state["end"] - origin, self.capacity - self.width)
        slots = np.arange(first, first + self.width, dtype=np.int32)
        active = ((slots >= state["end"] - origin) & (slots < end - origin))
        delta_shape = (LAYERS, draft.num_kv_heads, self.width, draft.head_dim)
        absolute = np.arange(self.capacity, dtype=np.int32)
        inputs = {"x": np.ascontiguousarray(h.astype(self.mx.float16)),
                  "slots": np.clip(absolute - first, 0, self.width - 1),
                  "active": ((absolute >= state["end"] - origin) &
                             (absolute < end - origin)).astype(np.float16)[None, None, :, None],
                  **rope_inputs(draft, np)}
        for name, cache in (("delta_k", draft.ctx_k), ("delta_v", draft.ctx_v)):
            delta = np.zeros(delta_shape, np.float16)
            if count:
                for i, cur in enumerate(draft._ctx_cur):
                    length = min(count, end - starts[i])
                    if length:
                        positions = (slots >= end-origin-length) & active
                        delta[i][:, positions, :] = np.asarray(cache[i][0, :, cur-length:cur, :])
            inputs[name] = delta
            self.stats["state_delta_bytes"] += delta.nbytes
        mask = np.zeros((LAYERS, 1, 1, self.capacity + FFN_ROWS), np.float16)
        for i, start in enumerate(starts):
            mask[i, :, :, :start-origin] = -np.inf
            mask[i, :, :, end-origin:self.capacity] = -np.inf
        inputs["mask"] = mask
        self.pending = (end, starts)
        return inputs

    def predict(self, inputs):
        try:
            result = self.model.predict(inputs, state=self.resident["mlstate"])
        except Exception:
            self.invalidate()
            raise
        self.resident["end"], self.resident["starts"] = self.pending
        return result


def install_resident_lifecycle(draft, adapter):
    """Follow the upstream explicit context ownership and snapshot boundaries."""
    reset = draft.reset
    bind = draft.bind_context
    restore = draft.restore_context
    push = draft.push_context

    def reset_context(self):
        adapter.detach()
        return reset()

    def bind_context(self, context):
        result = bind(context)
        adapter.bind(context)
        return result

    def restore_context(self, context):
        adapter.detach()
        return restore(context)

    def push_context(self, taps, start_pos):
        previous = self.ctx_len
        if (start_pos != previous or
                (adapter.resident is not None and
                 (previous < adapter.resident["end"] or
                  (previous == adapter.resident["end"] and
                   adapter.starts(self) != adapter.resident["starts"])))):
            adapter.invalidate()
        try:
            return push(taps, start_pos)
        except Exception:
            adapter.invalidate()
            raise

    draft.reset = MethodType(reset_context, draft)
    draft.bind_context = MethodType(bind_context, draft)
    draft.restore_context = MethodType(restore_context, draft)
    draft.push_context = MethodType(push_context, draft)


def use_coreml_backbone(draft, capacity, fp16_norm=True, *, resident=False,
                        conv_layout=False):
    import mlx.core as mx
    import numpy as np
    from runtime_mlx.inkling.drafter import rms_norm

    if capacity < 1 or len(draft.layers) != LAYERS:
        raise ValueError("three-layer backbone requires positive static past capacity")
    original, indices = checked_block8_runner(draft, range(LAYERS))
    weights = [layer_weights(draft, i) for i in indices]
    if fp16_norm:
        for layer in weights:
            for name in ("in_ln", "post_ln", "q_norm", "k_norm"):
                layer[name] = layer[name].astype(np.float16)
    start = time.perf_counter()
    model, plan = compile_backbone(weights, draft.num_heads, draft.num_kv_heads,
                                    draft.head_dim, capacity, draft.eps,
                                    draft._sdpa_scale, fp16_norm, resident=resident,
                                    conv_layout=conv_layout)
    adapter = (ResidentCoreMLBackbone if resident else CoreMLBackbone)(model, capacity, mx, np)
    if resident:
        install_resident_lifecycle(draft, adapter)

    def run(self, anc_emb, n_toks=None):
        count = self.block_size if n_toks is None else max(2, min(int(n_toks), self.block_size))
        if count == FFN_ROWS and adapter.fits(self):
            masks = mx.broadcast_to(self.mask_embed[None, :], (FFN_ROWS - 1, self.hidden_size))
            h = mx.concatenate([anc_emb.astype(mx.bfloat16)[None, :], masks], axis=0)
            y = adapter(self, h)
            if y is not None:
                return rms_norm(y, self.final_norm, self.eps)
        adapter.stats["fallback_calls"] += 1
        return original(anc_emb, n_toks)

    draft._run_3layers = MethodType(run, draft)
    report = {"rows": FFN_ROWS, "layers": LAYERS, "past_capacity": capacity,
              "weight_bytes": sum(w.nbytes for layer in weights for w in layer.values()),
              "resident_state": resident,
              "projection_layout": "nchw_conv1x1" if conv_layout else "row_linear",
              "past_state_bytes_per_call": 4 * LAYERS * draft.num_kv_heads *
                                           (min(FFN_ROWS, capacity) if resident else capacity) *
                                           draft.head_dim,
              "new_state_bytes_per_call": 4 * LAYERS * draft.num_kv_heads * FFN_ROWS * draft.head_dim,
              "setup_seconds": time.perf_counter() - start, "compute_plan": plan,
              "precision": ("FP16 internal hidden, projections, RoPE, attention, FFN, residuals and cache; "
                            + ("scaled FP16 RMS normalization" if fp16_norm else "FP32 RMS normalization")
                             + "; BF16 external hidden boundaries; upstream final norm")}
    if resident:
        report["resident_state_bytes"] = 4 * LAYERS * draft.num_kv_heads * capacity * draft.head_dim
        report["state_seed_host_bytes"] = 2 * report["resident_state_bytes"]
        report["state_delta_index_bytes_per_call"] = 6 * capacity
        report["state_seed_policy"] = ("full seed on initial use, rollback, gap larger than block, "
                                       "or rebasing; otherwise fixed delta")
    return {"backbone": adapter}, {"backbone": report}
