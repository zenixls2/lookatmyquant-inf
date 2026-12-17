"""Compare native and upstream MLX tensors for one full-attention layer."""
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics.diag_native_logits import MODEL, ROOT, inputs

UPSTREAM = Path.home() / "qwen4-upstream-review"


def bf16_bits(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def capture_to_float(value, mx):
    mx.eval(value)
    return np.asarray(value.astype(mx.float32))


def compare(native_path, mlx, key, shape):
    raw = np.fromfile(native_path, dtype=np.uint16).reshape(shape)
    ref = bf16_bits(mlx[key].reshape(shape))
    raw_f = (raw.astype(np.uint32) << 16).view(np.float32)
    ref_f = (ref.astype(np.uint32) << 16).view(np.float32)
    delta = raw_f.astype(np.float64) - ref_f.astype(np.float64)
    denom = np.linalg.norm(raw_f.astype(np.float64)) * np.linalg.norm(ref_f.astype(np.float64))
    return {
        "native_tensor": str(native_path.resolve()),
        "shape": list(shape),
        "exact_bf16_matches": int(np.count_nonzero(raw == ref)),
        "elements": int(raw.size),
        "max_abs_error": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "cosine": float(np.dot(raw_f.ravel(), ref_f.ravel()) / denom) if denom else None,
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python tools/diagnostics/diag_qwen4_layer_capture.py NATIVE_CAPTURE_DIR OUTPUT_PREFIX")
    native_dir = Path(sys.argv[1]).resolve()
    prefix = Path(sys.argv[2])
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    arrays_path = Path(str(prefix) + ".npz")
    report_path = Path(str(prefix) + ".json")
    if arrays_path.exists() or report_path.exists():
        raise FileExistsError(prefix)
    arrays_path.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(UPSTREAM))
    import mlx.core as mx
    import runtime_mlx.qwen4.model as qwen4
    from runtime_mlx.qwen4.model import Qwen4DecoderLayerMLX, load_qwen4

    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    prompt, _ = inputs()
    model, _tokenizer = load_qwen4(str(MODEL), router_mode="stock")
    cache = model.make_cache(max_seq=80)
    captured = {}
    active = {"layer": None, "position": None}

    def layer_key(name):
        return f"layer{active['layer']:02d}.{name}"

    original_full = Qwen4DecoderLayerMLX._run_full_attn_common
    original_forward = Qwen4DecoderLayerMLX.forward_pass1
    original_qsa = qwen4._qsa_attention
    original_norm = qwen4.qwen4_rms_norm_mx
    original_rope = qwen4._apply_partial_rope_mx
    original_gate = qwen4._fa_gate_c

    def full_wrapper(self, x, cos, sin, cos_table, sin_table, *, cache, start_pos, record_hist=False):
        if self.layer_idx % 4 == 3 and start_pos == 63:
            active["layer"], active["position"] = self.layer_idx, start_pos
            captured[layer_key("input")] = x
            q_raw, k_raw, v_raw = self.qkv_fused(x)
            captured[layer_key("q_gate")] = q_raw
            captured[layer_key("k")] = k_raw
            captured[layer_key("v")] = v_raw
        try:
            return original_full(self, x, cos, sin, cos_table, sin_table,
                                 cache=cache, start_pos=start_pos, record_hist=record_hist)
        finally:
            if self.layer_idx % 4 == 3 and start_pos == 63:
                active["layer"], active["position"] = None, None

    def forward_wrapper(self, hidden_states, input_ids_np, cos, sin, cos_table, sin_table,
                        cache, *, start_pos, record_hist=False):
        if self.has_ple:
            hidden_states = hidden_states + self._run_ple(
                hidden_states, input_ids_np, cache, record_hist=record_hist,
            )
        h_in, hyper_in, inj = self.attn_hc(hidden_states)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=record_hist)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table, cache=cache,
                start_pos=start_pos, record_hist=record_hist,
            )
        attn_hidden = qwen4._hc_combine_c(hyper_in, a_out, inj)
        h_in, hyper_in, inj = self.mlp_hc(attn_hidden)
        if start_pos == 63:
            mlp = self.mlp
            x_router = h_in.reshape(-1, h_in.shape[-1])
            logits = x_router.astype(mx.float32) @ mlp.router_w.T
            probs = mx.softmax(logits, axis=-1)
            top_k = mlp.cfg.num_experts_per_tok
            kth = min(top_k, mlp.E - 1)
            route_ids = mx.argpartition(-probs, kth, axis=-1)[:, :top_k]
            route_weights = mx.take_along_axis(probs, route_ids, axis=-1)
            if mlp.cfg.norm_topk_prob:
                route_weights = route_weights / mx.sum(route_weights, axis=-1, keepdims=True)
            captured[f"layer{self.layer_idx:02d}.route_ids"] = route_ids
            captured[f"layer{self.layer_idx:02d}.route_weights"] = route_weights
            captured[f"layer{self.layer_idx:02d}.route_logits"] = logits
            captured[f"layer{self.layer_idx:02d}.route_probs"] = probs
        m_out = self.mlp(h_in)
        if start_pos == 63:
            prefix = f"layer{self.layer_idx:02d}."
            captured[prefix + "attn_hidden"] = attn_hidden
            captured[prefix + "mlp_input"] = h_in
            captured[prefix + "mlp_hyper"] = hyper_in
            captured[prefix + "mlp_inj"] = inj
            captured[prefix + "mlp_output"] = m_out
        return qwen4._hc_combine_c(hyper_in, m_out, inj)

    def qsa_wrapper(q, iq, groups, k_parts, v_parts, *, start, gs, budget, bits):
        result = original_qsa(q, iq, groups, k_parts, v_parts,
                              start=start, gs=gs, budget=budget, bits=bits)
        if active["layer"] is not None and start == 63:
            captured[layer_key("query")] = q
            captured[layer_key("attention")] = result
        return result

    def norm_wrapper(x, weight, eps=1e-6, group_size=None):
        result = original_norm(x, weight, eps=eps, group_size=group_size)
        if active["layer"] is not None and weight is model.layers[active["layer"]].q_norm:
            captured[layer_key("q_norm")] = result
        if active["layer"] is not None and weight is model.layers[active["layer"]].k_norm:
            captured[layer_key("k_norm")] = result
        return result

    def rope_wrapper(q, k, cos, sin, axis=1):
        result = original_rope(q, k, cos, sin, axis=axis)
        if active["layer"] is not None and k is not None:
            captured[layer_key("q_rope")], captured[layer_key("k_rope")] = result
        return result

    def gate_wrapper(attn_out, gate):
        result = original_gate(attn_out, gate)
        if active["layer"] is not None:
            captured[layer_key("core")] = result
        return result

    Qwen4DecoderLayerMLX._run_full_attn_common = full_wrapper
    Qwen4DecoderLayerMLX.forward_pass1 = forward_wrapper
    qwen4._qsa_attention = qsa_wrapper
    qwen4.qwen4_rms_norm_mx = norm_wrapper
    qwen4._apply_partial_rope_mx = rope_wrapper
    qwen4._fa_gate_c = gate_wrapper
    try:
        for position, token in enumerate(prompt):
            step = np.asarray([[token]], dtype=np.int64)
            logits = model(mx.array(step, dtype=mx.int32), cache=cache,
                           ids_np=step, logits_mode="last")
            mx.eval(logits)
        required = {f"layer{layer:02d}.{name}"
                    for layer in range(3, 40, 4)
                    for name in ("input", "q_gate", "k", "v", "q_norm", "k_norm",
                                 "q_rope", "k_rope", "query", "attention", "core")}
        required.update(f"layer{layer:02d}.{name}"
                        for layer in range(40)
                        for name in ("attn_hidden", "mlp_input", "mlp_hyper", "mlp_inj",
                                     "mlp_output", "route_ids", "route_weights",
                                     "route_logits", "route_probs"))
        if not required.issubset(captured):
            raise RuntimeError(f"Missing MLX capture tensors: {sorted(required-captured.keys())}")
        arrays = {name: capture_to_float(value, mx) for name, value in captured.items()}
        with arrays_path.open("xb") as file:
            np.savez(file, **arrays)
        shapes = {
            "input": (2048,), "q_gate": (16, 512), "k": (2, 256),
            "v": (2, 256), "query": (16, 256), "core": (16, 256),
        }
        comparisons = {}
        all_shapes = dict(shapes)
        all_shapes.update({
            "attn_hidden": (8192,), "mlp_input": (2048,), "mlp_hyper": (8192,),
            "mlp_inj": (4,), "mlp_output": (2048,),
        })
        for layer in range(40):
            layer_comparisons = {}
            for name, shape in all_shapes.items():
                if name in shapes and layer % 4 != 3:
                    continue
                if name in ("route_ids", "route_weights", "route_logits", "route_probs"):
                    continue
                key = f"layer{layer:02d}.{name}"
                native_file = native_dir / f"step0063-layer{layer:02d}-{name}.bin"
                value = arrays[key].reshape(shape)
                layer_comparisons[name] = compare(native_file, {key: value}, key, shape)
            native_ids = np.fromfile(native_dir / f"step0063-layer{layer:02d}-route_ids.bin",
                                     dtype=np.uint32)
            mlx_ids = np.rint(arrays[f"layer{layer:02d}.route_ids"].reshape(-1)).astype(np.uint32)
            native_weights = np.fromfile(native_dir / f"step0063-layer{layer:02d}-route_weights.bin",
                                         dtype=np.float32)
            mlx_weights = arrays[f"layer{layer:02d}.route_weights"].reshape(-1).astype(np.float32)
            native_order = np.argsort(native_ids)
            mlx_order = np.argsort(mlx_ids)
            layer_comparisons["routing"] = {
                "native_ids": native_ids.tolist(),
                "mlx_ids": mlx_ids.tolist(),
                "same_expert_set": bool(np.array_equal(native_ids[native_order], mlx_ids[mlx_order])),
                "native_weights_by_expert": native_weights[native_order].tolist(),
                "mlx_weights_by_expert": mlx_weights[mlx_order].tolist(),
                "max_abs_weight_error": float(np.max(np.abs(
                    native_weights[native_order] - mlx_weights[mlx_order]
                ))),
            }
            routing_numeric = {}
            for name in ("route_logits", "route_probs"):
                native_values = np.fromfile(
                    native_dir / f"step0063-layer{layer:02d}-{name}.bin", dtype=np.float32,
                )
                mlx_values = arrays[f"layer{layer:02d}.{name}"].reshape(-1).astype(np.float32)
                delta = native_values.astype(np.float64) - mlx_values.astype(np.float64)
                denom = np.linalg.norm(native_values.astype(np.float64)) * np.linalg.norm(mlx_values.astype(np.float64))
                routing_numeric[name] = {
                    "cosine": float(np.dot(native_values, mlx_values) / denom) if denom else None,
                    "rmse": float(np.sqrt(np.mean(delta * delta))),
                    "max_abs_error": float(np.max(np.abs(delta))),
                }
            layer_comparisons["routing_numeric"] = routing_numeric
            comparisons[f"layer{layer:02d}"] = layer_comparisons
        report = {
            "diagnostic_only": True,
            "checkpoint": str(MODEL),
            "prompt_tokens": len(prompt),
            "position": 63,
            "layers": list(range(3, 40, 4)),
            "native_capture": str(native_dir),
            "mlx_arrays": str(arrays_path.resolve()),
            "comparisons": comparisons,
            "mlp_hidden_capture": "not included",
        }
        with report_path.open("x") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    finally:
        Qwen4DecoderLayerMLX._run_full_attn_common = original_full
        Qwen4DecoderLayerMLX.forward_pass1 = original_forward
        qwen4._qsa_attention = original_qsa
        qwen4.qwen4_rms_norm_mx = original_norm
        qwen4._apply_partial_rope_mx = original_rope
        qwen4._fa_gate_c = original_gate
        mx.synchronize()
        model.close()


if __name__ == "__main__":
    main()
