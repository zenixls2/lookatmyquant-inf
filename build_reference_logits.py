"""Generate witnessed serial reference logits using the pinned upstream MLX runtime."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

from tools.evaluation.eval_native_kv_accuracy import corpus_tokens
from verification_reference import ReferenceLogits, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=1088)
    args = parser.parse_args()
    if args.positions < 1:
        parser.error("--positions must be positive")
    upstream = args.upstream.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    ids, _ = corpus_tokens(args.corpus, checkpoint, args.positions)
    for name in list(os.environ):
        if name.startswith(("LAMQ_", "NATIVE_")):
            del os.environ[name]
    os.environ.update(LAMQ_GLOBAL_KV="fp16", LAMQ_GLOBAL_KV_PLAN="",
                      LAMQ_SHARED_LOOP_KV="1", LAMQ_FUSED_SDPA="1")
    sys.path.insert(0, str(upstream))
    import mlx.core as mx
    from runtime_mlx.inkling import model as module

    if not Path(module.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError("wrong upstream model module")
    reference = ReferenceLogits(args.output, fingerprint(upstream, checkpoint, ids))
    if reference.hit:
        print(f"Existing matching reference: {args.output}")
        return
    model = module.Inkling2LoopPackedMLX(checkpoint)
    if (not model.cfg.use_fast_metal or model.cfg.global_kv_mode != "fp16"
            or not model.cfg.shared_loop_kv):
        raise RuntimeError("expected upstream FP16 fast shared-loop model")
    cache = model.make_cache()
    for position, token in enumerate(ids[:-1], 1):
        logits, cache = model.forward([token], cache)
        mx.eval(logits, *cache.state)
        if cache.seq_len != position:
            raise RuntimeError(f"upstream position mismatch at {position}")
        reference.record(position - 1, np.asarray(logits, dtype=np.float32).reshape(-1))
    reference.finish()
    print(f"Wrote {reference.count} witnessed rows to {args.output}")


if __name__ == "__main__":
    main()
