"""Produce on-policy greedy Qwen4 trajectories and causal one-step MTP features."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from pack import digest

HERE = Path(__file__).resolve().parent
PIN = "064fb7f3f8c4b692e6174ed8834ba1cc666852b9"
MTP_FILES = (
    "layer_00_meta.json",
    "layer_00_packed.safetensors",
    "luts.safetensors",
    "steering.safetensors",
    "manifest.json",
)


def guarded(args):
    if args.worker:
        return False
    sys.path.insert(0, str(HERE.parents[1]))
    import qwen4_lm5_guard

    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    qwen4_lm5_guard.supervise(
        [sys.executable, "-B", *sys.argv, "--worker"],
        Path(str(args.out) + ".guard.json"),
    )
    return True


def runtime(path):
    root = path.resolve()
    if subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip() != PIN or subprocess.check_output(
        [
            "git",
            "-C",
            root,
            "status",
            "--porcelain",
            "--",
            "runtime_mlx",
            "runtime_cuda",
        ]
    ):
        raise ValueError("Expected clean MLX runtime at " + PIN)
    sys.path.insert(0, str(root))
    import mlx.core as mx
    from runtime_mlx.qwen4 import model

    if (
        Path(model.__file__).resolve() != root / "runtime_mlx/qwen4/model.py"
        or mx.default_device() != mx.gpu
    ):
        raise RuntimeError("Expected pinned runtime and Apple GPU")
    mx.set_cache_limit(256 << 20)
    return model


def identity(target, mtp):
    return dict(
        runtime=PIN,
        router="stock",
        kv="bf16",
        target={
            p.name: digest(p)
            for p in sorted(target.iterdir())
            if p.suffix in (".json", ".safetensors", ".bin")
        },
        mtp={n: digest(mtp / n) for n in MTP_FILES},
    )


def prompts(train, valid, tokenizer, limit):
    used = set()
    for split, path in [("train", train), ("valid", valid)]:
        count = 0
        for line in path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            text = json.loads(line)["prompt"]
            ids = tokenizer.encode(text, add_special_tokens=False).ids[:limit]
            if len(ids) < 2 or tuple(ids) in used:
                raise ValueError("Short or duplicate tokenized prompt")
            used.add(tuple(ids))
            yield split, count, ids
            count += 1
        if not count:
            raise ValueError("Empty " + split)


def propose(teacher, draft, cache, prev, anchor, count):
    """Consume the real anchor, then chain only through MTP residuals."""
    import mlx.core as mx

    def embed(token):
        return teacher.embed.lookup_np(np.asarray([[token]], dtype=np.int64))

    x = embed(anchor)
    tokens = []
    state = prev
    inp = x
    for _ in range(count):
        mixed, state = draft.step(inp, state, cache, logits=None)
        tokens.append(int(mx.argmax(teacher.lm_head(mixed)[0, 0]).item()))
        inp = embed(tokens[-1])
    ctx = mx.concatenate([teacher.final_mixer(prev), x, mixed, inp], axis=-1)
    return tokens, ctx[:, 0].astype(mx.float32), state


def rollout(teacher, draft, prompt, length, near=1):
    import mlx.core as mx

    cache = teacher.make_cache(len(prompt) + length)
    ids = list(prompt)
    states = []
    for step in range(length):
        tokens = np.array([ids if not step else ids[-1:]], np.int64)
        logits, wide = teacher(
            mx.array(tokens, mx.int32),
            cache,
            ids_np=tokens,
            return_wide_hidden=True,
            logits_mode="last",
        )
        token = int(mx.argmax(logits[0, -1]).item())
        states.append(wide)
        ids.append(token)
    # Position i sees the actual token i and only the target residual at i-1.
    wide = mx.concatenate(states, axis=1)
    emb = teacher.embed.lookup_np(np.array([ids[1:-1]], np.int64))
    start = len(prompt) - 1
    h = teacher.final_mixer(wide[:, start:])
    dc = draft.make_cache(len(ids) + near)
    if near == 1:
        mixed, _ = draft.step(emb, wide[:, :-1], dc, logits=None)
        mixed = mixed[:, start:]
        first = mx.argmax(teacher.lm_head(mixed), axis=-1)
        draft_embed = teacher.embed.lookup_np(np.asarray(first, dtype=np.int64))
        features = mx.concatenate(
            [h[:, :-1], emb[:, start:], mixed, draft_embed], axis=-1
        )
        mx.eval(features, h, first)
        picks = np.asarray(first[0], np.int32)
        context = np.asarray(features[0].astype(mx.float32))
    else:
        draft.step(emb[:, :start], wide[:, :start], dc, logits=False)
        picks = []
        context = []
        for j in range(start, len(ids) - 2):
            mark = dc.seen
            chain, ctx, _ = propose(
                teacher, draft, dc, wide[:, j : j + 1], ids[j + 1], near
            )
            picks.append(chain)
            context.append(np.asarray(ctx[0]))
            dc.truncate(mark + 1)
        picks = np.asarray(picks, np.int32)
        context = np.stack(context)
    return dict(
        ids=np.asarray(ids, np.int32),
        start=np.int32(len(prompt)),
        first=picks,
        context=context,
        hidden=np.asarray(h[0, 1:].astype(mx.float32)),
    )


def capture(a):
    from tokenizers import Tokenizer

    model = runtime(a.runtime)
    from runtime_mlx.qwen4.mtp import Qwen4NativeMTPMLX

    if not 2 <= a.limit <= 192 or not 6 <= a.tokens <= 128:
        raise ValueError("Check prompt limit and token count")
    a.out.mkdir()
    tokenizer = Tokenizer.from_file(str(a.target / "tokenizer.json"))
    batches = list(prompts(a.train, a.valid, tokenizer, a.limit))
    doc = dict(
        identity=identity(a.target, a.mtp),
        tokens=a.tokens,
        near=a.near,
        limit=a.limit,
        train=digest(a.train),
        valid=digest(a.valid),
        source=digest(Path(__file__)),
        files={},
    )
    teacher, _ = model.load_qwen4(
        a.target, router_mode="stock", kv_mode="bf16", ple_ram_mb=0
    )
    try:
        draft = Qwen4NativeMTPMLX(a.mtp, teacher)
        for split, index, prompt in batches:
            data = rollout(teacher, draft, prompt, a.tokens, a.near)
            if not all(np.isfinite(x).all() for x in data.values()):
                raise ValueError("Nonfinite trace")
            file = a.out / f"{split}-{index:06d}.npz"
            np.savez(file, **data)
            doc["files"][file.name] = digest(file)
            print(
                file.name,
                "MTP hits",
                sum(
                    data["first"].reshape(a.tokens - 1, a.near)[:, 0]
                    == data["ids"][len(prompt) + 1 :]
                ),
                "of",
                a.tokens - 1,
                flush=True,
            )
    finally:
        teacher.close()
    (a.out / "traces.json").write_text(json.dumps(doc, indent=2, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("runtime", "target", "mtp", "train", "valid", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--near", type=int, choices=[1, 2], default=1)
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not guarded(args):
        capture(args)
