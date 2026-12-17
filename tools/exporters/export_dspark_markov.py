"""Build-time public Core ML Markov graph; runtime is native_dspark_markov.h.

Shortlist NPZ contains the upstream _ensure_draft_head(5, 4) packed weights,
scales, biases and order in keys weights, scales, biases, order respectively.
"""
import argparse
from pathlib import Path

import numpy as np


def graph(embedding, rnn, bias, out, out_bias, shortlist, order, block=8,
          fp16=False, packed=None):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    vocab, rank = embedding.shape
    hidden = out.shape[0]
    if (rnn.shape != (3 * rank, 2 * rank + 2 * hidden)
            or bias.shape != (3 * rank,) or out.shape != (hidden, rank)
            or out_bias.shape != (hidden,) or shortlist.shape != (len(order), hidden)
            or not 2 <= block <= 8 or not len(order)
            or np.any(order < 0) or np.any(order >= vocab)
            or len(np.unique(order)) != len(order)):
        raise ValueError("invalid DSpark Markov geometry")
    dtype = np.float16 if fp16 else np.float32
    embedding, rnn, bias, out, out_bias = (
        np.ascontiguousarray(w, dtype=dtype) for w in (embedding, rnn, bias, out, out_bias))
    if packed is None:
        shortlist = np.ascontiguousarray(shortlist, dtype=np.float16)
    else:
        codes, lut = palette(*packed)
        codes = codes.astype(types.nptype_from_builtin(types.uint4))
    order = np.ascontiguousarray(order, dtype=np.int32)
    cast = "fp16" if fp16 else "fp32"

    @mb.program(input_specs=[
        mb.TensorSpec(shape=(1,), dtype=types.int32),
        mb.TensorSpec(shape=(block, hidden), dtype=types.fp32),
        mb.TensorSpec(shape=(hidden,), dtype=types.fp32)],
        opset_version=ct.target.iOS18 if packed is not None else ct.target.iOS16)
    def program(anchor, hidden, context):
        table = mb.const(val=embedding)
        if packed is None:
            head = mb.const(val=shortlist)
        else:
            head = mb.constexpr_lut_to_dense(indices=codes, lut=lut)
        mapping = mb.const(val=order)
        dynamic = mb.const(val=rnn[:, :2 * rank])
        position = mb.const(val=rnn[:, 2 * rank:2 * rank + hidden.shape[1]])
        ctx = mb.const(val=rnn[:, 2 * rank + hidden.shape[1]:])
        output = mb.const(val=out)
        context_bias = mb.linear(x=mb.expand_dims(x=mb.cast(x=context, dtype=cast), axes=[0]),
                                 weight=ctx, bias=bias)
        rows = mb.cast(x=hidden, dtype=cast)
        static = mb.add(x=mb.linear(x=rows, weight=position), y=context_bias)
        state = mb.const(val=np.zeros((1, rank), dtype=dtype))
        previous = anchor
        tokens = [anchor]
        for s in range(1, block):
            row = mb.slice_by_index(x=rows, begin=[s, 0], end=[s+1, -1], end_mask=[False, True])
            fixed = mb.slice_by_index(x=static, begin=[s, 0], end=[s+1, -1], end_mask=[False, True])
            prev = mb.gather(x=table, indices=previous, axis=0)
            proj = mb.add(x=mb.linear(x=mb.concat(values=[state, prev], axis=1),
                                     weight=dynamic), y=fixed)
            gate, candidate, latent = mb.split(x=proj, num_splits=3, axis=1)
            gate = mb.sigmoid(x=gate)
            state = mb.add(x=mb.mul(x=gate, y=state),
                           y=mb.mul(x=mb.sub(x=dtype(1), y=gate), y=mb.tanh(x=candidate)))
            prediction = mb.add(x=row, y=mb.linear(x=mb.tanh(x=latent),
                                                   weight=output, bias=out_bias))
            scores = mb.linear(x=mb.cast(x=prediction, dtype="fp16"), weight=head)
            best = mb.reduce_argmax(x=scores, axis=1)
            previous = mb.gather(x=mapping, indices=best, axis=0)
            tokens.append(previous)
        return mb.concat(values=tokens, axis=0, name="ids")

    return program


def convert(weights, order, output, block=8, fp16=False, packed=None):
    import coremltools as ct

    program = graph(*weights, order, block=block, fp16=fp16, packed=packed)
    model = ct.convert(program, convert_to="mlprogram",
                       minimum_deployment_target=ct.target.iOS18 if packed is not None else ct.target.iOS16,
                       compute_precision=ct.precision.FLOAT32,
                       compute_units=ct.ComputeUnit.CPU_ONLY,
                       skip_model_load=True)
    model.save(str(output))


def dequantize(weights, scales, biases):
    """Decode MLX affine 4-bit group-64 weights without executing MLX."""
    if (weights.dtype != np.uint32 or weights.ndim != 2 or
            weights.shape[1] % 8 or scales.shape != biases.shape or
            scales.shape != (weights.shape[0], weights.shape[1] // 8)):
        raise ValueError("expected upstream affine 4-bit group-64 shortlist")
    result = np.empty((weights.shape[0], weights.shape[1] * 8), dtype=np.float16)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    for start in range(0, len(weights), 256):
        end = min(start + 256, len(weights))
        codes = ((weights[start:end, :, None] >> shifts) & 15).reshape(-1, scales.shape[1], 64)
        dense = codes.astype(np.float32) * scales[start:end, :, None] + biases[start:end, :, None]
        result[start:end] = dense.reshape(end-start, -1)
    return result


def palette(weights, scales, biases):
    """Preserve each group's 16 affine levels exactly as FP16 LUT values.

    This stores 4-bit indices plus 16 FP16 values per 64 coefficients, rather
    than requantizing the upstream shortlist or approximating its zero point.
    """
    if (weights.dtype != np.uint32 or weights.ndim != 2 or
            weights.shape[1] % 8 or scales.shape != biases.shape or
            scales.shape != (weights.shape[0], weights.shape[1] // 8)):
        raise ValueError("expected upstream affine 4-bit group-64 shortlist")
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    codes = np.empty((weights.shape[0], weights.shape[1]*8), dtype=np.uint8)
    for start in range(0, len(weights), 256):
        end = min(start + 256, len(weights))
        codes[start:end] = ((weights[start:end, :, None] >> shifts) & 15).reshape(end-start, -1)
    levels = np.arange(16, dtype=np.float32)
    lut = (scales.astype(np.float32)[..., None] * levels + biases.astype(np.float32)[..., None])
    return codes, lut.astype(np.float16)[..., None]


def original_weights(checkpoint):
    # MLX loads BF16 safetensors faithfully. Force CPU before any array operation.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    raw = mx.load(str(checkpoint / "mtp.safetensors"))
    keys = ("markov_w1.weight", "rnn_proj.weight", "rnn_proj.bias",
            "hidden_out.weight", "hidden_out.bias")
    weights = [np.asarray(raw["markov_head." + key].astype(mx.float32)) for key in keys]
    if [w.shape for w in weights] != [(201024, 256), (768, 5120), (768,), (2304, 256), (2304,)]:
        raise ValueError("expected original Intuit DSpark Markov weights")
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--packed", action="store_true", help="iOS18/macOS15 grouped 4-bit LUT")
    args = parser.parse_args()
    with np.load(args.shortlist) as source:
        weights = original_weights(args.checkpoint)
        packed = (source["weights"], source["scales"], source["biases"])
        weights.append(dequantize(*packed))
        convert(weights, source["order"], args.output, args.block, args.fp16,
                packed=packed if args.packed else None)


if __name__ == "__main__":
    main()
