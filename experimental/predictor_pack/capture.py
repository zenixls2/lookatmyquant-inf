"""Cache frozen LAMQ teacher features. No predictor files are opened."""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
from pack import digest


def capture(args):
    sys.path.insert(0, str(args.runtime.resolve()))
    import mlx.core as mx
    from tokenizers import Tokenizer

    root = args.target
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tokenizer.encode(args.text.read_text(), add_special_tokens=False).ids[
        : args.length
    ]
    if len(ids) < 10:
        raise ValueError("Need at least 10 teacher tokens")
    data = np.array(ids, dtype=np.int64)[None]
    if args.family == "qwen4":
        from runtime_mlx.qwen4.model import load_qwen4

        teacher, _ = load_qwen4(root, router_mode="stock", kv_mode="bf16", ple_ram_mb=0)
        try:
            emb = teacher.embed.lookup_np(data)
            _, wide = teacher(
                mx.array(data, mx.int32),
                teacher.make_cache(len(ids)),
                ids_np=data,
                inputs_embeds=emb,
                return_wide_hidden=True,
                logits_mode="none",
            )
            final = teacher.final_mixer(wide)
            arrays = dict(embed=emb[0], hidden=final[0], wide=wide[0])
            mx.eval(arrays)
        finally:
            teacher.close()
    else:
        from runtime_mlx.inkling.model import Inkling2LoopPackedMLX

        teacher = Inkling2LoopPackedMLX(root)
        logits, _, taps = teacher.forward_all_logits(ids, tap_visits=(5, 23, 41, 48))
        top = mx.argpartition(-logits[0, :, :200058], kth=15, axis=-1)[:, :16]
        arrays = dict(
            embed=teacher.embed(ids)[0],
            mask=teacher.embed([200056])[0],
            taps=taps,
            hidden=taps[:, -1],
            candidates=top,
            scores=mx.take_along_axis(logits[0], top, axis=-1),
        )
        mx.eval(arrays)
    result = {
        k: np.asarray(x.astype(mx.float32) if k != "candidates" else x.astype(mx.int32))
        for k, x in arrays.items()
    }
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite teacher features")
    print({k: v.shape for k, v in result.items()}, flush=True)
    with args.out.open("xb") as f:
        np.savez(
            f,
            **result,
            ids=data[0].astype(np.int32),
            family=args.family,
            target_manifest=digest(root / "manifest.json"),
            target_config=digest(root / "config.json"),
            text_sha=digest(args.text),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=["qwen4", "inkling"])
    for arg in ("runtime", "target", "text", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument(
        "--length", type=int, default=64, choices=range(10, 257), metavar="10..256"
    )
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.worker:
        capture(args)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import qwen4_lm5_guard as guard

        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", LAMQ_SHARED_LOOP_KV="1"
        )
        guard.supervise(
            [sys.executable, "-B", *sys.argv, "--worker"],
            Path(str(args.out) + ".guard.json"),
        )
