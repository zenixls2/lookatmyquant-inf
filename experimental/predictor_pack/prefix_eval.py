"""Compare equal-width MLX drafts at the same anchors. Qwen4 alone generates the reference."""

import argparse
import json
from pathlib import Path
import numpy as np

import prefix_data as data
import prefix_model as net
import prefix_pack as pack
from prefix_train import prefix_counts


def commit(proposals, verified):
    """Return only the verified prefix and the target's next correction or bonus."""
    if len(verified) != len(proposals) + 1:
        raise ValueError("Require one bonus token")
    for j, token in enumerate(proposals):
        if token != verified[j]:
            return verified[: j + 1]
    return verified


def measure(teacher, draft, weights, cfg, prompt, length, seed):
    import mlx.core as mx

    rng = np.random.default_rng(seed)
    width = 1 + cfg["slots"]
    tc = teacher.make_cache(len(prompt) + length)
    dc = draft.make_cache(len(prompt) + length + width)

    def forward(tokens):
        ids = np.asarray([tokens], dtype=np.int64)
        logits, h = teacher(
            mx.array(ids, mx.int32),
            tc,
            ids_np=ids,
            return_wide_hidden=True,
            logits_mode="last",
        )
        return int(mx.argmax(logits[0, -1]).item()), h

    def emb(ids):
        return teacher.embed.lookup_np(np.array([ids], np.int64))

    anchor, h = forward(prompt)
    draft.step(emb(prompt[1:]), h[:, :-1], dc, logits=False)
    generated = [anchor]
    arms = {"mtp": [], "hybrid": []}
    for pos in range(length - 1):
        if pos <= length - width - 2:
            # Neither proposal sees the current anchor's target output.
            prev = h[:, -1:]
            x = emb([anchor])
            mixed, res = draft.step(x, prev, dc, logits=None)
            first = int(mx.argmax(teacher.lm_head(mixed)[0, 0]).item())
            context = mx.concatenate(
                [teacher.final_mixer(prev), x, mixed, emb([first])], axis=-1
            )[:, 0].astype(mx.float32)
            noise = mx.array(
                rng.standard_normal((1, width - 1, 2048), dtype=np.float32)
            )
            y = net.sample(weights, context, noise, cfg["denoise"])
            ext = mx.argmax(teacher.lm_head(y.astype(mx.bfloat16)), axis=-1)
            arms["hybrid"].append([first, *np.asarray(ext[0]).tolist()])
            chain = [first]
            mark = dc.seen
            for _ in range(width - 1):
                logits, res = draft.step(emb([chain[-1]]), res, dc)
                chain.append(int(mx.argmax(logits[0, 0]).item()))
            dc.truncate(mark)
            arms["mtp"].append(chain)
        anchor, h = forward([anchor])
        generated.append(anchor)
    truth = np.array(
        [generated[j + 1 : j + 1 + width] for j in range(len(arms["mtp"]))]
    )
    result = {}
    for name, picks in arms.items():
        prefix = prefix_counts(truth, np.array(picks))
        output = generated[:1]
        while len(output) - 1 < len(picks):
            start = len(output)
            output.extend(
                commit(picks[start - 1], generated[start : start + width + 1])
            )
        output.extend(generated[len(output) :])
        if output != generated:
            raise ValueError("Verifier divergence")
        result[name] = dict(
            prefix=prefix.tolist(),
            windows=len(picks),
            mean_prefix=float(prefix.sum() / len(picks)),
        )
    return result


def run(a):
    q = data.runtime(a.runtime)
    from runtime_mlx.qwen4.mtp import Qwen4NativeMTPMLX
    from tokenizers import Tokenizer

    identity = data.identity(a.target, a.mtp)
    weights, cfg = pack.load(a.packed, a.target / "luts.safetensors", identity)
    if not cfg["slots"] + 3 <= a.tokens <= 128:
        raise ValueError("Invalid evaluation length")
    doc = json.loads((a.traces / "traces.json").read_text())
    if doc["identity"] != identity:
        raise ValueError("Different teacher")
    seen = set()
    for name, sha in doc["files"].items():
        path = a.traces / name
        if path.parent != a.traces or data.digest(path) != sha:
            raise ValueError("Trace mismatch")
        with np.load(path) as z:
            seen.add(tuple(z["ids"][: int(z["start"])]))
    tok = Tokenizer.from_file(str(a.target / "tokenizer.json"))
    teacher, _ = q.load_qwen4(
        a.target, router_mode="stock", kv_mode="bf16", ple_ram_mb=0
    )
    results = []
    try:
        draft = Qwen4NativeMTPMLX(a.mtp, teacher)
        for line in a.test.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            ids = tok.encode(json.loads(line)["prompt"], add_special_tokens=False).ids[
                : doc["limit"]
            ]
            if len(ids) < 2 or tuple(ids) in seen:
                raise ValueError("Repeated or short evaluation prompt")
            seen.add(tuple(ids))
            stats = measure(
                teacher,
                draft,
                weights,
                cfg,
                ids,
                a.tokens,
                cfg["seed"] + 2 + len(results),
            )
            print(stats, flush=True)
            results.append(stats)
    finally:
        teacher.close()
    if not results:
        raise ValueError("No test prompts")
    with a.out.open("x") as f:
        json.dump(
            dict(
                test=data.digest(a.test),
                model=data.digest(a.packed / "manifest.json"),
                tokens=a.tokens,
                results=results,
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("runtime", "target", "mtp", "test", "traces", "packed", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not data.guarded(args):
        run(args)
