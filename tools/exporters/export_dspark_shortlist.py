"""Build-time extraction of upstream's exact shortlist codes and token order.

This preparation step uses upstream Metal kernels. Run it separately from
inference (and serialize it with any other accelerator benchmarks).
"""
import argparse
from pathlib import Path
import sys

import numpy as np


def export(upstream, checkpoint, output):
    sys.path.insert(0, str(upstream.resolve(strict=True)))
    import mlx.core as mx
    from runtime_mlx.inkling.model import Inkling2Config, PackedLMHead, build_fast_luts

    cfg = Inkling2Config.from_json(checkpoint / "config.json")
    if not cfg.use_fast_metal or cfg.hidden_size != 2304:
        raise ValueError("expected fast Inkling-2-Mini target")
    with np.load(checkpoint / "luts.npz") as source:
        luts = {key: mx.array(source[key]) for key in source.files}
    head = PackedLMHead(checkpoint, luts, build_fast_luts(luts),
                        cfg.final_logit_softcapping, cfg.hidden_size)
    w, s, b, order, bits = head._ensure_draft_head(5, 4)
    if bits != 4 or w.shape != (32768, 288) or order.shape != (32768,):
        raise ValueError("unexpected upstream shortlist geometry")
    mx.eval(w, s, b, order)
    np.savez(output, weights=np.asarray(w), scales=np.asarray(s),
             biases=np.asarray(b), order=np.asarray(order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.upstream, args.checkpoint, args.output)
