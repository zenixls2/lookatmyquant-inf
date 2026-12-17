"""Opt-in teacher-forced native graph KV accuracy evaluation on local text."""

import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from native_python_backend import load_abi


ROOT = Path(__file__).resolve().parents[2]
COMMON_ENV = {
    "NATIVE_MODEL_GRAPH": "1",
    "NATIVE_LINEAR_RESIDENT": "1",
    "NATIVE_LINEAR_FUSED": "0",
    "NATIVE_KV_INT8": "0",
    "NATIVE_GRAPH_CAPACITY_KV": "0",
    "NATIVE_GRAPH_FUSED_KV_APPEND": "0",
    "NATIVE_GRAPH_DECODE_OVERLAP": "0",
    "NATIVE_HEAD_GPU_GREEDY": "0",
    "NATIVE_GRAPH_FP16_KV": "1",
    "NATIVE_GRAPH_SPLIT_KV": "0",
    "NATIVE_GRAPH_PERSISTENT_KV": "1",
    "NATIVE_GRAPH_STREAM_GQA_SIMD": "1",
    "NATIVE_GRAPH_STREAM_GQA_SPLIT_K": "0",
    "NATIVE_GRAPH_SHORT_GQA_MAX_KEYS": "64",
    "NATIVE_GRAPH_LM4_RAW_TAIL": "0",
}
MODES = {
    "fp16": (0, 0, 0, 0),
    "fp8_expanded": (1, 0, 0, 0),
    "fp8_direct": (1, 1, 0, 0),
    "lm4_expanded": (0, 0, 1, 0),
    "lm4_direct": (0, 0, 1, 1),
}
MODE_KEYS = ("NATIVE_GRAPH_FP8_KV", "NATIVE_GRAPH_FP8_DIRECT_GQA",
             "NATIVE_GRAPH_LM4_KV", "NATIVE_GRAPH_LM4_DIRECT")


def mode_env(mode):
    return {**COMMON_ENV, **dict(zip(MODE_KEYS, map(str, MODES[mode])))}


def score_positions(start, end, stride):
    if not 1 <= start <= end or stride < 1:
        raise ValueError("require 1 <= start <= end and stride >= 1")
    return sorted(set(range(start, end + 1, stride)) | {end})


def corpus_tokens(corpus, checkpoint, end):
    from tokenizers import Tokenizer

    raw = corpus.read_bytes()
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    ids = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids
    if len(ids) < end + 1:
        raise ValueError(f"corpus has {len(ids)} tokens; need {end + 1} without repetition")
    return ids[:end + 1], hashlib.sha256(raw).hexdigest()


def log_probs(logits):
    shifted = np.asarray(logits, dtype=np.float64)
    shifted = shifted - np.max(shifted)
    return shifted - np.log(np.exp(shifted).sum())


def compare_logits(reference, candidate, target):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if (reference.ndim != 1 or candidate.shape != reference.shape
            or not 0 <= target < reference.size
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise ValueError("invalid logits or target")
    p, q = log_probs(reference), log_probs(candidate)
    error = candidate - reference
    ref_top, cand_top = int(reference.argmax()), int(candidate.argmax())
    return {
        "target": target,
        "reference_top1": ref_top,
        "candidate_top1": cand_top,
        "top1_agreement": ref_top == cand_top,
        "reference_nll": float(-p[target]),
        "candidate_nll": float(-q[target]),
        "nll_delta": float(p[target] - q[target]),
        "kl_reference_candidate": max(0.0, float(np.sum(np.exp(p) * (p - q)))),
        "logit_max_abs": float(np.max(np.abs(error))),
        "logit_mean_abs": float(np.mean(np.abs(error))),
        "logit_rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def summarize(rows):
    def mean(key):
        return math.fsum(row[key] for row in rows) / len(rows)

    ref_nll = mean("reference_nll")
    cand_nll = mean("candidate_nll")
    return {
        "scored_tokens": len(rows),
        "reference_nll": ref_nll,
        "candidate_nll": cand_nll,
        "nll_delta": mean("nll_delta"),
        "reference_perplexity": math.exp(ref_nll),
        "candidate_perplexity": math.exp(cand_nll),
        "perplexity_delta": math.exp(cand_nll) - math.exp(ref_nll),
        "perplexity_ratio": math.exp(mean("nll_delta")),
        "kl_reference_candidate": mean("kl_reference_candidate"),
        "top1_agreement": mean("top1_agreement"),
        "logit_max_abs": max(row["logit_max_abs"] for row in rows),
        "logit_mean_abs": mean("logit_mean_abs"),
        "logit_rmse": math.sqrt(math.fsum(row["logit_rmse"] ** 2 for row in rows) / len(rows)),
    }


def replay_rows(abi, model, vocab, ids, positions, mode, shared, visit, overrides=None):
    """Consume actual corpus tokens; position p predicts ids[p], never its own input."""
    with patch.dict(os.environ, {**mode_env(mode), **(overrides or {})}):
        session = abi.native_api_session_open(model, len(ids) - 1, int(shared))
        if not session:
            raise RuntimeError(f"{mode}: native graph session open failed")
        try:
            logits = np.empty(vocab, dtype=np.float32)
            out = logits.ctypes.data_as(C.POINTER(C.c_float))
            committed = C.c_size_t()
            selected = set(positions)
            for position, token in enumerate(ids[:-1], 1):
                if abi.native_api_session_replay_serial(
                        session, (C.c_size_t * 1)(token), 1, out, vocab) != 1:
                    raise RuntimeError(f"{mode}: replay failed at position {position}")
                if (abi.native_api_session_position(session, C.byref(committed)) != 1
                        or committed.value != position):
                    raise RuntimeError(f"{mode}: wrong committed position {position}")
                if not np.isfinite(logits).all():
                    raise RuntimeError(f"{mode}: nonfinite logits at position {position}")
                if position in selected:
                    visit(position, logits, ids[position])
        finally:
            abi.native_api_session_close(session)


def evaluate(abi, model, vocab, ids, positions, shared):
    if any(not 0 <= token < vocab for token in ids):
        raise ValueError("corpus token outside checkpoint vocabulary")
    fp16 = {}
    replay_rows(abi, model, vocab, ids, positions, "fp16", shared,
                lambda position, logits, target: fp16.update({position: logits.copy()}))
    comparisons = []
    for family in ("fp8", "lm4"):
        expanded, direct = family + "_expanded", family + "_direct"
        expanded_rows = {}
        quality_expanded, quality_direct, parity = [], [], []

        def record_expanded(position, logits, target):
            expanded_rows[position] = logits.copy()
            quality_expanded.append({"position": position,
                                     **compare_logits(fp16[position], logits, target)})

        def record_direct(position, logits, target):
            quality_direct.append({"position": position,
                                   **compare_logits(fp16[position], logits, target)})
            parity.append({"position": position,
                           **compare_logits(expanded_rows.pop(position), logits, target)})

        replay_rows(abi, model, vocab, ids, positions, expanded, shared, record_expanded)
        replay_rows(abi, model, vocab, ids, positions, direct, shared, record_direct)
        for kind, reference, candidate, rows in (
            ("quantization_quality", "fp16", expanded, quality_expanded),
            ("quantization_quality", "fp16", direct, quality_direct),
            ("same_format_kernel_parity", expanded, direct, parity),
        ):
            comparisons.append({"kind": kind, "reference": reference, "candidate": candidate,
                                "summary": summarize(rows), "positions": rows})
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true", help="explicitly enable checkpoint GPU replay")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=ROOT / "README.md")
    parser.add_argument("--start", type=int, default=256)
    parser.add_argument("--end", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--unshared", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("explicit --run-gpu is required")
    positions = score_positions(args.start, args.end, args.stride)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    corpus = args.corpus.expanduser().resolve(strict=True)
    ids, corpus_hash = corpus_tokens(corpus, checkpoint, args.end)
    config = json.loads((checkpoint / "config.json").read_text())
    config = config.get("text_config", config)
    if not set(range(config["num_hidden_layers"])) - set(config["local_layer_ids"]):
        raise ValueError("checkpoint has no global attention layers")
    with patch.dict(os.environ, mode_env("fp16")):
        abi = load_abi(args.library)
        abi.native_api_session_replay_serial.argtypes = [
            C.c_void_p, C.POINTER(C.c_size_t), C.c_size_t,
            C.POINTER(C.c_float), C.c_size_t]
        abi.native_api_session_replay_serial.restype = C.c_int
        abi.native_api_session_position.argtypes = [C.c_void_p, C.POINTER(C.c_size_t)]
        abi.native_api_session_position.restype = C.c_int
        model = abi.native_api_model_open(os.fsencode(checkpoint), None)
        if not model:
            raise RuntimeError("Native graph model open failed")
        try:
            comparisons = evaluate(abi, model, abi.native_api_model_vocabulary(model),
                                   ids, positions, not args.unshared)
        finally:
            abi.native_api_model_close(model)
    result = {
        "checkpoint": str(checkpoint), "corpus": str(corpus), "corpus_sha256": corpus_hash,
        "library": str(args.library.resolve()), "shared_loop": not args.unshared,
        "input_tokens": args.end, "score_positions": positions,
        "environment": {mode: mode_env(mode) for mode in MODES},
        "comparisons": comparisons,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for comparison in comparisons:
        print(comparison["kind"], comparison["reference"], "->", comparison["candidate"],
              json.dumps(comparison["summary"]), file=sys.stderr)


if __name__ == "__main__":
    main()
