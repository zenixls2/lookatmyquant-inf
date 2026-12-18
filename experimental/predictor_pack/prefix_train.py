"""Train, pack and evaluate a Qwen4 MTP-conditioned diffusion extension on MLX."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import prefix_data as data
import prefix_model as net
import prefix_pack as pack


def windows(root, doc, slots):
    near = doc.get("near", 1)
    if near not in (1, 2) or slots < 1 or slots + near > 8:
        raise ValueError("Invalid prefix or total width")
    width = near + slots
    splits = {"train": [], "valid": []}
    seen = set()
    for name, sha in sorted(doc["files"].items()):
        path = root / name
        if path.parent != root or data.digest(path) != sha:
            raise ValueError("Trace hash mismatch")
        split = name.split("-")[0]
        with np.load(path, allow_pickle=False) as z:
            ids, start, first, context, h = [
                z[k] for k in ("ids", "start", "first", "context", "hidden")
            ]
        start = int(start)
        prompt = tuple(ids[:start])
        n = len(ids) - start - 1
        if (
            prompt in seen
            or start < 2
            or n < width
            or context.shape != (n, 8192)
            or h.shape != (n, 2048)
            or first.shape != ((n,) if near == 1 else (n, near))
        ):
            raise ValueError("Duplicate or malformed trajectory")
        seen.add(prompt)
        for i in range(n - width + 1):
            tokens = ids[start + i + 1 : start + i + 1 + width]
            if split == "train" and not np.all(first[i] == tokens[:near]):
                continue
            splits[split].append(
                (context[i], h[i + near : i + width], tokens, first[i])
            )
    if not all(splits.values()):
        raise ValueError("Need both validation and MTP-correct training windows")
    return [tuple(np.stack(col) for col in zip(*rows)) for rows in splits.values()]


def prefix_counts(truth, pred):
    if pred.shape != truth.shape or truth.ndim != 2:
        raise ValueError("Misaligned proposals")
    return np.cumprod(pred == truth, axis=1).sum(0)


def score(p, head, valid, steps, seed, batch, residual=None):
    import mlx.core as mx

    context, _, truth, first = valid
    rng = np.random.default_rng(seed)
    near = 1 if first.ndim == 1 else first.shape[1]
    guesses = []
    loss = 0.0
    for j in range(0, len(first), batch):
        c = mx.array(context[j : j + batch])
        eps = mx.array(
            rng.standard_normal((len(c), truth.shape[1] - near, 2048), dtype=np.float32)
        )
        y = net.sample(p, c, eps, steps, residual)
        logits = head(y.astype(mx.bfloat16)).astype(mx.float32)
        target = mx.array(truth[j : j + batch, near:])
        nll = (
            mx.logsumexp(logits, axis=-1)
            - mx.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
        )
        loss += float(mx.sum(nll).item())
        guesses.append(np.asarray(mx.argmax(logits, axis=-1)))
    predicted = np.column_stack([first, np.concatenate(guesses)])
    hits = prefix_counts(truth, predicted)
    return dict(
        windows=len(first),
        prefix=hits.tolist(),
        mean_prefix=float(hits.sum() / len(first)),
        extra=int(hits[near:].sum()),
        suffix_ce=loss / (len(first) * (truth.shape[1] - near)),
    )


def run(a):
    import mlx.core as mx
    from mlx.optimizers import AdamW

    if not (
        1 <= a.batch <= 8
        and 0 < a.lr <= 0.1
        and 0 < a.steps
        and a.every >= 1
        and 1 <= a.denoise <= 16
    ):
        raise ValueError("Invalid schedule")
    q = data.runtime(a.runtime)
    doc = json.loads((a.traces / "traces.json").read_text())
    identity = doc["identity"]
    if identity != data.identity(a.target, a.mtp):
        raise ValueError("Teacher or MTP changed")
    train, valid = windows(a.traces, doc, a.slots)
    tables = a.target / "luts.safetensors"
    luts = mx.load(str(tables))
    fast = q.build_fast_luts(
        {k: v.astype(mx.float16) for k, v in luts.items() if q.is_rtr_fmt(k)}
    )
    head = q.PackedQwen4LMHeadMLX(a.target, luts, fast)
    head._training_mode = True
    config = dict(
        width=a.width, depth=a.depth, slots=a.slots, seed=a.seed, denoise=a.denoise
    )
    near = doc.get("near", 1)
    if near != 1:
        config["near"] = near
    residual = net.fit_prior(*train[:2]) if a.residual else None
    if residual is not None:
        config["residual"] = residual
    p = net.initialize(a.width, a.depth, a.slots, a.seed)
    a.out.mkdir()
    meta = dict(
        config=config,
        trace_sha=data.digest(a.traces / "traces.json"),
        mlx=mx.__version__,
        numpy=np.__version__,
        sources={f.name: data.digest(f) for f in sorted(data.HERE.glob("prefix_*.py"))},
        batch=a.batch,
        lr=a.lr,
        every=a.every,
        steps=a.steps,
        bits=a.bits,
        train_windows=len(train[0]),
        parameters=sum(v.size for v in p.values()),
        scores=[],
    )
    rng = np.random.default_rng(a.seed)
    opt = AdamW(learning_rate=a.lr, weight_decay=0.01)
    grad = mx.value_and_grad(
        lambda params, *args: net.objective(params, head, *args, residual=residual)
    )
    best = None
    for step in range(a.steps + 1):
        if step:
            idx = rng.integers(len(train[0]), size=a.batch)
            ctx, h, labels = [mx.array(t[idx]) for t in train[:3]]
            eps = mx.array(rng.standard_normal(h.shape, dtype=np.float32))
            alpha = rng.random((a.batch, 1), dtype=np.float32)
            alpha[::2] = 0
            if a.batch == 1 and step % 2 == 0:
                alpha[:] = rng.uniform(0.05, 0.95)
            loss, grads = grad(p, ctx, h, labels[:, near:], eps, mx.array(alpha))
            if not math.isfinite(loss.item()):
                raise ValueError("Nonfinite training loss")
            p = opt.apply_gradients(grads, p)
            mx.eval(p, opt.state)
        if step % a.every == 0 or step == a.steps:
            metrics = score(p, head, valid, a.denoise, a.seed + 1, a.batch, residual)
            if not math.isfinite(metrics["suffix_ce"]):
                raise ValueError("Nonfinite validation loss")
            print(step, metrics, flush=True)
            meta["scores"].append(dict(step=step, **metrics))
            key = (metrics["extra"], -metrics["suffix_ce"])
            if best is None or key > best:
                best = key
                meta["best_step"] = step
                mx.save_safetensors(str(a.out / "best.safetensors"), p)
    selected = mx.load(str(a.out / "best.safetensors"))
    pack.export(a.out / "packed", selected, config, identity, tables, a.bits)
    decoded, restored = pack.load(a.out / "packed", tables, identity)
    if restored != config or decoded.keys() != selected.keys():
        raise ValueError("Export mismatch")
    errors = {}
    for k, t in decoded.items():
        rel = (
            mx.sum((t - selected[k]) ** 2) / mx.maximum(1e-12, mx.sum(selected[k] ** 2))
        ).item()
        if not 0 <= rel < 0.15:
            raise ValueError((k, rel))
        errors[k] = rel
    meta.update(
        relative_squared_errors=errors,
        packed=score(decoded, head, valid, a.denoise, a.seed + 1, a.batch, residual),
    )
    print("packed", meta["packed"], flush=True)
    (a.out / "training.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "target", "mtp", "traces", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name, v in dict(
        width=256, depth=3, slots=3, denoise=2, steps=100, every=20, batch=2, seed=1234
    ).items():
        p.add_argument("--" + name, type=int, default=v)
    p.add_argument("--bits", type=int, default=6, choices=[4, 5, 6, 8])
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--residual", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not data.guarded(args):
        run(args)
