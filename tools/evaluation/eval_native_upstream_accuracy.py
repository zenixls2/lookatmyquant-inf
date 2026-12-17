"""Compare continuous native and original Python MLX logits on local text."""

import argparse
import ctypes as C
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.evaluation.eval_native_kv_accuracy import (
    compare_logits, corpus_tokens, mode_env, replay_rows, score_positions, summarize,
)
from native_python_backend import load_abi


def quality_gates(summary, *, max_perplexity_increase=1.5,
                  max_accuracy_drop=1.5, min_top1_agreement=95.0,
                  max_mean_kl=0.02):
    """Apply independent quality limits to one matched corpus."""
    accuracy_drop = 100 * (summary["reference_next_token_accuracy"] -
                           summary["candidate_next_token_accuracy"])
    checks = {
        "perplexity_increase_percent": ((summary["perplexity_ratio"] - 1) * 100,
                                        max_perplexity_increase, "max"),
        "next_token_accuracy_drop_pp": (accuracy_drop, max_accuracy_drop, "max"),
        "top1_agreement_percent": (100 * summary["top1_agreement"],
                                   min_top1_agreement, "min"),
        "mean_kl_nats": (summary["kl_reference_candidate"], max_mean_kl, "max"),
    }
    results = {}
    for name, (value, limit, direction) in checks.items():
        passed = np.isfinite(value) and (
            value <= limit + 1e-12 if direction == "max" else value >= limit - 1e-12)
        results[name] = {"value": value, "limit": limit, "direction": direction,
                         "passed": bool(passed)}
    return results


def regression_gate(result, accepted):
    """Prevent cumulative perplexity drift against a matched accepted report."""
    for key in ("checkpoint", "corpus_sha256", "token_ids", "upstream_commit",
                "upstream_environment"):
        if result[key] != accepted[key]:
            raise ValueError(f"accepted report mismatch: {key}")
    if [r["position"] for r in result["positions"]] != [
            r["position"] for r in accepted["positions"]]:
        raise ValueError("accepted report mismatch: scored positions")
    current = result["summary"]
    previous = accepted["summary"]
    ratio = current["perplexity_ratio"] / previous["perplexity_ratio"]
    return {
        "perplexity_change_percent": (ratio - 1) * 100,
        "accuracy_change_pp": 100 * (current["candidate_next_token_accuracy"] -
                                     previous["candidate_next_token_accuracy"]),
        "top1_agreement_change_pp": 100 * (current["top1_agreement"] -
                                           previous["top1_agreement"]),
        "mean_kl_change": current["kl_reference_candidate"] -
                          previous["kl_reference_candidate"],
        "passed": bool(np.isfinite(ratio) and ratio <= 1.0 + 1e-12),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--end", type=int, default=1024)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-revision", help="source revision used to build the supplied library")
    parser.add_argument("--max-perplexity-increase", type=float, default=1.5,
                        help="maximum allowed relative perplexity increase in percent")
    parser.add_argument("--max-accuracy-drop", type=float, default=1.5,
                        help="maximum next-token accuracy drop in percentage points")
    parser.add_argument("--min-top1-agreement", type=float, default=95.0,
                        help="minimum top-1 agreement with upstream in percent")
    parser.add_argument("--max-mean-kl", type=float, default=0.02,
                        help="maximum mean upstream-to-native KL divergence in nats")
    parser.add_argument("--accepted-report", type=Path, action="append", default=[],
                        help="matched accepted quality report; reject perplexity regression")
    parser.add_argument("--reference-cache", type=Path,
                        help="Reuse fingerprinted serial reference logits")
    args = parser.parse_args()
    if not np.isfinite(args.max_perplexity_increase) or args.max_perplexity_increase < 0:
        parser.error("--max-perplexity-increase must be finite and nonnegative")
    for name in ("max_accuracy_drop", "min_top1_agreement", "max_mean_kl"):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0 or (name != "max_mean_kl" and value > 100):
            parser.error(f"invalid --{name.replace('_', '-')}")
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    upstream = args.upstream.expanduser().resolve(strict=True)
    positions = score_positions(args.start, args.end, args.stride)
    ids, corpus_hash = corpus_tokens(args.corpus, checkpoint, args.end)
    selected = set(positions)
    reference = {}
    upstream_env = {
        "LAMQ_GLOBAL_KV": "fp16", "LAMQ_GLOBAL_KV_PLAN": "",
        "LAMQ_SHARED_LOOP_KV": "1", "LAMQ_FUSED_SDPA": "1",
    }
    sys.path.insert(0, str(upstream))
    with patch.dict(os.environ, {**{k: v for k, v in os.environ.items()
                                    if not k.startswith("NATIVE_")}, **upstream_env}, clear=True):
        import mlx.core as mx
        from runtime_mlx.inkling import model as module

        if not Path(module.__file__).resolve().is_relative_to(upstream):
            raise RuntimeError("wrong upstream module imported")
        cached = None
        if args.reference_cache:
            from verification_reference import ReferenceLogits, fingerprint
            cached = ReferenceLogits(args.reference_cache, fingerprint(upstream, checkpoint, ids))
            if not cached.hit:
                raise ValueError("Build the serial reference using tools/evaluation/eval_block_verification_quality.py first")
            reference = {position: cached.array[position - 1] for position in positions}
        else:
            model = module.Inkling2LoopPackedMLX(checkpoint)
            if not model.cfg.use_fast_metal or model.cfg.global_kv_mode != "fp16" or not model.cfg.shared_loop_kv:
                raise RuntimeError("expected upstream FP16 fast shared-loop model")
            cache = model.make_cache()
            for position, token in enumerate(ids[:-1], 1):
                logits, cache = model.forward([token], cache)
                mx.eval(logits, *cache.state)
                if cache.seq_len != position:
                    raise RuntimeError(f"upstream position mismatch at {position}")
                if position in selected:
                    reference[position] = np.asarray(logits, dtype=np.float32).reshape(-1).copy()
            del logits, cache, model
            gc.collect()
            mx.clear_cache()
    config = {**{k: v for k, v in os.environ.items()
                 if k.startswith(("NATIVE_", "LAMQ_", "MLX_"))}, **mode_env("fp16")}
    # Preserve the benchmark's append fusion while requesting full logits.
    config["NATIVE_GRAPH_FUSED_KV_APPEND"] = os.environ.get("NATIVE_GRAPH_FUSED_KV_APPEND", "0")
    rows = []
    with patch.dict(os.environ, config):
        abi = load_abi(args.library)
        abi.native_api_session_replay_serial.argtypes = [
            C.c_void_p, C.POINTER(C.c_size_t), C.c_size_t,
            C.POINTER(C.c_float), C.c_size_t]
        abi.native_api_session_replay_serial.restype = C.c_int
        abi.native_api_session_position.argtypes = [C.c_void_p, C.POINTER(C.c_size_t)]
        abi.native_api_session_position.restype = C.c_int
        model = abi.native_api_model_open(os.fsencode(checkpoint), None)
        if not model:
            raise RuntimeError("native model open failed")
        try:
            def record(position, logits, target):
                rows.append({"position": position,
                             **compare_logits(reference.pop(position), logits, target)})

            replay_rows(abi, model, abi.native_api_model_vocabulary(model),
                        ids, positions, "fp16", True, record, overrides=config)
        finally:
            abi.native_api_model_close(model)
    summary = summarize(rows)
    summary.update(
        reference_next_token_accuracy=sum(r["reference_top1"] == r["target"] for r in rows) / len(rows),
        candidate_next_token_accuracy=sum(r["candidate_top1"] == r["target"] for r in rows) / len(rows),
        bit_identical_positions=sum(r["logit_max_abs"] == 0 for r in rows),
    )
    summary["perplexity_change_percent"] = (summary["perplexity_ratio"] - 1) * 100
    summary["max_perplexity_increase_percent"] = args.max_perplexity_increase
    summary["quality_gates"] = quality_gates(
        summary, max_perplexity_increase=args.max_perplexity_increase,
        max_accuracy_drop=args.max_accuracy_drop,
        min_top1_agreement=args.min_top1_agreement, max_mean_kl=args.max_mean_kl)
    summary["quality_gate_passed"] = all(
        gate["passed"] for gate in summary["quality_gates"].values())
    result = {
        "checkpoint": str(checkpoint), "corpus": str(args.corpus.resolve()),
        "corpus_sha256": corpus_hash, "input_tokens": args.end,
        "token_ids": ids, "upstream_environment": upstream_env,
        "native_environment": config, "library": str(args.library.resolve()),
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip(),
        "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
        "native_library_revision": args.native_revision,
        "reference_cache_hit": bool(cached and cached.hit),
        "evaluator_checkout_commit": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True).strip(),
        "summary": summary, "positions": rows,
    }
    summary["regression_gates"] = []
    for path in args.accepted_report:
        accepted = json.loads(path.read_text())
        gate = regression_gate(result, accepted)
        summary["regression_gates"].append({"report": str(path.resolve()), **gate})
    summary["quality_gate_passed"] &= all(
        gate["passed"] for gate in summary["regression_gates"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["quality_gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
