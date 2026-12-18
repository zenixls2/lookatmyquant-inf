"""Distill native predictors from frozen target traces with BF16 SGD."""

import argparse
import json
import math
from pathlib import Path
import sys
from pack import digest


def window_start(count, stride, step):
    """Sweep each possible start once per epoch, including partial tails."""
    stride = min(count, stride)
    offset = step % count
    for residue in range(stride):
        size = (count - 1 - residue) // stride + 1
        if offset < size:
            return residue + stride * offset
        offset -= size
    raise ValueError("Invalid trace window")


def check_split(training, validation):
    seen = {tuple(ids) for ids in training}
    for ids in validation:
        if tuple(ids) in seen:
            raise ValueError("Repeated validation tokens after truncation")
        seen.add(tuple(ids))


def train(args):
    import mlx.core as mx
    import numpy as np
    import students

    mx.set_cache_limit(256 << 20)
    mx.set_memory_limit(8 << 30)
    mx.set_wired_limit(0)
    paths = args.trace + args.validation
    pins = [digest(f) for f in paths]
    traces = []
    teacher = None
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if str(z["family"]) != ("qwen4" if args.kind == "mtp" else "inkling"):
                raise ValueError("Trace came from a different target family")
            identity = str(z["target_manifest"])
            if teacher is not None and teacher != identity:
                raise ValueError("Cannot mix teachers")
            teacher = identity
            traces.append(
                {
                    k: mx.stop_gradient(mx.array(z[k]))
                    for k in z.files
                    if k
                    not in ("family", "target_config", "target_manifest", "text_sha")
                }
            )
    holdout = traces[len(args.trace) :]
    traces = traces[: len(args.trace)]
    check_split(
        [np.asarray(t["ids"]) for t in traces], [np.asarray(t["ids"]) for t in holdout]
    )
    p = students.initialize(args.kind, args.seed)
    print(args.kind, len(p), sum(x.size for x in p.values()), flush=True)
    log = []
    banks = {}
    if args.kind == "mtp":
        for name in ("gate_up_proj", "down_proj"):
            key = "mtp.layers.0.mlp.experts." + name
            banks[key] = [p.pop(key + f".{i}") for i in range(256)]

    def validate():
        # Keep the evaluation windows fixed across all checkpoints.
        total = count = 0
        for data in holdout:
            n = len(data["ids"])
            width = min(args.width, n - 1) if banks else 7
            for pos in range(0 if banks else 1, n - width if banks else n - 7, width):
                if banks:
                    selected = students.mtp(p, data, pos, width)
                    unique, indices = np.unique(
                        np.asarray(selected), return_inverse=True
                    )
                    selection = (
                        selected,
                        mx.array(indices.reshape(selected.shape), mx.uint32),
                    )
                    active = p.copy()
                    for key, bank in banks.items():
                        active[key] = mx.stack([bank[i] for i in unique])
                    value = students.mtp(active, data, pos, width, selection)
                else:
                    value = students.inkling(p, data, pos, args.kind == "dspark")
                total += float(value)
                count += 1
        if not count or not math.isfinite(total):
            raise ValueError("Invalid validation loss")
        return total / count

    history = []
    if holdout:
        history.append(dict(step=0, loss=validate()))
    best = None
    for step in range(args.steps):
        data = traces[step % len(traces)]
        n = len(data["ids"])
        iteration = step // len(traces)
        if args.kind == "mtp":
            width = min(args.width, n - 1)
            pos = window_start(n - width, width, iteration)
            selected = students.mtp(p, data, pos, width)
            unique, indices = np.unique(np.asarray(selected), return_inverse=True)
            selection = selected, mx.array(indices.reshape(selected.shape), mx.uint32)
            for key, bank in banks.items():
                p[key] = mx.stack([bank[i] for i in unique])

            def loss(weights):
                return students.mtp(weights, data, pos, width, selection)
        else:
            pos = 1 + window_start(n - 8, 7, iteration)

            def loss(weights):
                return students.inkling(weights, data, pos, args.kind == "dspark")

        value, grads = mx.value_and_grad(loss)(p)
        mx.eval(value, grads)
        before = float(value)
        if not math.isfinite(before):
            raise ValueError("Nonfinite loss")
        rate = args.lr
        for attempt in range(10):
            candidate = {
                k: (v - rate * grads[k]).astype(mx.bfloat16) for k, v in p.items()
            }
            mx.eval(candidate)
            if banks:
                # An SGD update may change the top eight. Validate with a
                # fresh route and untouched bank entries for newly active IDs.
                new_ids = students.mtp(candidate, data, pos, width)
                new_set, loc = np.unique(np.asarray(new_ids), return_inverse=True)
                lookup = {int(e): i for i, e in enumerate(unique)}
                active_weights = candidate.copy()
                for key, bank in banks.items():
                    active_weights[key] = mx.stack(
                        [
                            candidate[key][lookup[j]] if j in lookup else bank[j]
                            for j in new_set
                        ]
                    )
                after = float(
                    students.mtp(
                        active_weights,
                        data,
                        pos,
                        width,
                        (new_ids, mx.array(loc.reshape(new_ids.shape), mx.uint32)),
                    )
                )
                del active_weights
            else:
                after = float(loss(candidate))
            if math.isfinite(after) and after < before:
                break
            candidate = None
            rate *= 0.5
        else:
            raise RuntimeError("No descending BF16 update. Try another --lr.")
        p = candidate
        del grads, candidate
        for key, bank in banks.items():
            active = p.pop(key)
            for i, expert in enumerate(unique):
                bank[expert] = mx.array(active[i])
            mx.eval([bank[j] for j in unique])
        row = dict(
            step=step,
            pos=pos,
            trace=step % len(traces),
            before=before,
            after=after,
            lr=rate,
        )
        print(row, flush=True)
        log.append(row)
        if holdout and (
            (step + 1) % args.validate_every == 0 or step + 1 == args.steps
        ):
            score = validate()
            history.append(dict(step=step + 1, loss=score))
            print("validation", history[-1], flush=True)
            if best is None or score < best[0]:
                # MLX updates replace arrays. Keep the previous parameter references.
                best = (
                    score,
                    step + 1,
                    p.copy(),
                    {k: v.copy() for k, v in banks.items()},
                )
    selected_step = args.steps
    if holdout:
        _, selected_step, p, banks = best
        if best[0] >= history[0]["loss"]:
            raise RuntimeError(
                "No trained checkpoint improved on initialization on held-out data"
            )
    if pins != [digest(f) for f in paths]:
        raise ValueError("Changed teacher trace")
    name = "model.safetensors" if args.kind == "dflash2" else "mtp.safetensors"
    for key in list(banks):
        p[key] = mx.stack(banks.pop(key))
        mx.eval(p[key])
    mx.save_safetensors(str(args.out / name), p)
    if args.kind != "mtp":
        from repack_originals import REPOS

        config = args.config
        if digest(config) != REPOS[args.kind][2]["config.json"]:
            raise ValueError("Wrong predictor config")
        (args.out / "config.json").write_bytes(config.read_bytes())
    report = dict(
        kind=args.kind,
        seed=args.seed,
        traces=pins[: len(args.trace)],
        validation_traces=pins[len(args.trace) :],
        validation=history,
        selected_step=selected_step,
        target_manifest=teacher,
        steps=log,
        peak=mx.get_peak_memory(),
        checkpoint_sha256=digest(args.out / name),
    )
    (args.out / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["mtp", "dspark", "dflash2"])
    ap.add_argument("out", type=Path)
    ap.add_argument("trace", type=Path, nargs="+")
    ap.add_argument("--validation", type=Path, action="append", default=[])
    ap.add_argument("--validate-every", type=int, default=10)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if (
        args.validate_every < 1
        or args.steps < 1
        or not 1 <= args.width <= 32
        or not 0 < args.lr <= 1
    ):
        ap.error("Require positive steps, width 1..32 and learning rate (0,1]")
    if args.kind != "mtp" and not args.config:
        ap.error("Provide the architecture config with --config")
    if args.worker:
        train(args)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import qwen4_lm5_guard as guard

        args.out.mkdir(parents=True)
        guard.supervise(
            [sys.executable, "-B", *sys.argv, "--worker"], args.out / "guard.json"
        )
