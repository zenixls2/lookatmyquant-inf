"""Measure continuous MLX block-verification quality against serial execution."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.evaluation.eval_native_kv_accuracy import compare_logits, corpus_tokens, summarize
from tools.evaluation.eval_native_upstream_accuracy import quality_gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end", type=int, default=1088)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--partial-commit", action="store_true",
                        help="Cycle accepted prefix lengths from 1 to width, discarding the remaining verified rows")
    parser.add_argument("--serial-exact", action="store_true",
                        help="Verify each row with decode arithmetic and retain the accepted prefix snapshot")
    parser.add_argument("--shared-schedule", action="store_true",
                        help="Batch independent pre-loop layers and execute recurrent layers in token order")
    parser.add_argument("--accepted-report", type=Path,
                        help="Matched accepted native quality report for cumulative perplexity gate")
    parser.add_argument("--trace-first-divergence", action="store_true",
                        help="Record first divergent visit on the shared schedule")
    parser.add_argument("--profile-verification", action="store_true",
                        help="Record synchronized verification phase timings")
    parser.add_argument("--prefix-only", action="store_true",
                        help="Measure known-prefix recurrent execution (oracle acceptance)")
    parser.add_argument("--post-loop-oracle", action="store_true",
                        help="Batch post-loop suffix of known accepted rows")
    parser.add_argument("--greedy-stop", action="store_true",
                        help="Determine the accepted prefix by target greedy predictions")
    parser.add_argument("--reference-cache", type=Path,
                        help="Create or reuse lossless serial reference logits")
    parser.add_argument("--hierarchical-recent", type=int, default=0,
                        help="Keep recent global KV in FP16; age older slabs to FP8")
    parser.add_argument("--hierarchical-direct", action="store_true",
                        help="Consume both KV formats directly in Metal decode")
    parser.add_argument("--hierarchical-persistent", action="store_true",
                        help="Allocate reusable capacity for hierarchical KV slabs")
    parser.add_argument("--hierarchical-ring", action="store_true",
                        help="Rotate persistent hot slabs instead of compacting at each age")
    parser.add_argument("--hierarchical-register-load", action="store_true",
                        help="Load each direct T1 SIMD group's KV rows into registers")
    parser.add_argument("--hierarchical-lossless", action="store_true",
                        help="Retain FP16 history for exact-quality direct attention")
    args = parser.parse_args()
    if args.end < 1 or args.width < 1 or (args.shared_schedule and args.width > 8):
        parser.error("positive end and width required")
    if args.serial_exact and args.shared_schedule:
        parser.error("choose one verification schedule")
    if args.prefix_only and not args.shared_schedule:
        parser.error("prefix-only requires the shared schedule")
    if args.post_loop_oracle and (not args.shared_schedule or not args.prefix_only or args.trace_first_divergence):
        parser.error("post-loop oracle requires shared prefix-only schedule without visit tracing")
    if args.greedy_stop and (not args.shared_schedule or args.partial_commit or args.prefix_only):
        parser.error("greedy-stop requires shared schedule without oracle acceptance")
    if args.trace_first_divergence and not args.shared_schedule:
        parser.error("visit tracing requires the shared schedule")
    if args.reference_cache and args.trace_first_divergence:
        parser.error("visit tracing requires live reference execution")
    if args.hierarchical_recent and (args.width != 1 or args.shared_schedule or args.serial_exact):
        parser.error("hierarchical evaluation requires width 1 and ordinary decoding")
    if args.hierarchical_direct and not args.hierarchical_recent:
        parser.error("direct attention requires hierarchical storage")
    if args.hierarchical_persistent and not args.hierarchical_recent:
        parser.error("persistent allocation requires hierarchical storage")
    if args.hierarchical_ring and not args.hierarchical_persistent:
        parser.error("ring requires persistent hierarchical storage")
    if args.hierarchical_register_load and not args.hierarchical_direct:
        parser.error("register loading requires direct attention")
    if args.hierarchical_lossless and not args.hierarchical_register_load:
        parser.error("lossless history requires register loading")
    ids, digest = corpus_tokens(args.corpus, args.checkpoint, args.end)
    os.environ.update(LAMQ_GLOBAL_KV="fp16", LAMQ_GLOBAL_KV_PLAN="",
                      LAMQ_SHARED_LOOP_KV="1", LAMQ_FUSED_SDPA="1")
    sys.path.insert(0, str(args.upstream.resolve()))
    import mlx.core as mx
    from runtime_mlx.inkling import model as model_module, fast_kernels as fk
    reference = None
    if args.reference_cache:
        from verification_reference import ReferenceLogits, fingerprint
        reference = ReferenceLogits(args.reference_cache,
                                    fingerprint(args.upstream, args.checkpoint, ids))
        print("Serial reference cache: " + ("hit" if reference.hit else "building"),
              file=sys.stderr, flush=True)

    model = model_module.Inkling2LoopPackedMLX(args.checkpoint)
    serial_cache = None if reference and reference.hit else model.make_cache()
    block_cache = model.make_cache()
    rows = []
    start = 0
    round_index = 0
    candidate_seconds = reference_seconds = 0.0
    first_divergence = None
    exact_hash_hits = 0
    phase_seconds = {} if args.profile_verification else None
    cfg = model.cfg
    visits = cfg.num_hidden_layers + (cfg.loop_passes - 1) * (cfg.loop_end - cfg.loop_start)
    while start < args.end:
        tokens = ids[start:min(start + args.width, args.end)]
        accepted = min(len(tokens), 1 + round_index % args.width) if args.partial_commit else len(tokens)
        started = time.perf_counter()
        taps = tuple(range(visits + 1)) if args.trace_first_divergence and first_divergence is None else ()
        if args.width == 1 and not args.shared_schedule and not args.serial_exact:
            from hierarchical_kv import hierarchical_kv
            context = (hierarchical_kv(model_module, fk, args.hierarchical_recent,
                                       direct=args.hierarchical_direct,
                                        persistent=args.hierarchical_persistent,
                                        ring=args.hierarchical_ring,
                                        register_load=args.hierarchical_register_load,
                                        lossless=args.hierarchical_lossless)
                       if args.hierarchical_recent else nullcontext())
            with context:
                logits, block_cache = model.forward(tokens, block_cache)
                mx.eval(logits, *block_cache.state)
            block = np.asarray(logits, dtype=np.float32).reshape(1, -1)
        elif args.post_loop_oracle:
            from post_loop_verification import verify
            logits, block_cache = verify(model_module, model, fk, block_cache,
                                         tokens[:accepted])
            block = np.asarray(logits, dtype=np.float32).reshape(accepted, -1)
        elif args.shared_schedule:
            from shared_loop_verification import verify
            result = verify(model_module, model, fk, block_cache,
                            tokens, None if args.greedy_stop else accepted, taps, profile=phase_seconds,
                            prefix_only=args.prefix_only)
            logits, block_cache = result[:2]
            if args.greedy_stop:
                accepted = block_cache.seq_len - start
            if taps:
                block_taps = np.asarray(result[2], dtype=np.float32)
            mx.eval(logits, *block_cache.state)
            block = np.asarray(logits, dtype=np.float32).reshape(
                accepted if args.prefix_only or args.greedy_stop else len(tokens), -1)
        elif args.serial_exact:
            # Shared-loop KV requires preceding tokens' final-pass state.
            # Do not use block rollback bookkeeping for repeated T=1 calls.
            trial = block_cache.clone()
            verified = []
            for index, token in enumerate(tokens):
                logits, trial = model.forward([token], trial)
                mx.eval(logits, *trial.state)
                verified.append(np.asarray(logits, dtype=np.float32).reshape(-1))
                if index + 1 == accepted:
                    block_cache = trial.clone() if accepted < len(tokens) else trial
            block = np.stack(verified)
        else:
            block_cache.begin_spec_verify()
            logits, block_cache = model.forward_all_logits(tokens, block_cache)
            mx.eval(logits, *block_cache.state)
            block = np.asarray(logits, dtype=np.float32).reshape(len(tokens), -1)
            block_cache.commit_spec_verify(accepted, len(tokens))
        mx.eval(*block_cache.state)
        candidate_seconds += time.perf_counter() - started
        for index, token in enumerate(tokens[:accepted]):
            position = start + index + 1
            started = time.perf_counter()
            if serial_cache is None:
                serial = reference.array[position - 1]
            else:
                result = model.forward([token], serial_cache, tap_visits=taps)
                logits, serial_cache = result[:2]
                mx.eval(logits, *serial_cache.state)
                serial = np.asarray(logits, dtype=np.float32).reshape(-1)
            reference_seconds += time.perf_counter() - started
            if args.greedy_stop and index + 1 < len(tokens):
                matches = int(serial.argmax()) == tokens[index + 1]
                if matches != (index + 1 < accepted):
                    raise RuntimeError("greedy acceptance differs from serial reference")
            metrics = None
            if reference and reference.hit:
                witness = reference.witnesses[position - 1]
                if witness["sha256"] == reference.logit_hash(block[index]):
                    metrics = witness["metrics"]
                    exact_hash_hits += 1
            if metrics is None:
                metrics = compare_logits(serial, block[index], ids[position])
            if reference and not reference.hit:
                reference.record(position - 1, serial,
                                 compare_logits(serial, serial, ids[position]))
            rows.append({"position": position, **metrics})
            if taps and first_divergence is None:
                delta = np.abs(np.asarray(result[2], dtype=np.float32)[0] - block_taps[index])
                maximums = delta.max(axis=-1)
                if np.any(maximums) or rows[-1]["logit_max_abs"]:
                    first_divergence = {
                        "position": position,
                        "first_nonzero_visit": next((i for i, v in enumerate(maximums) if v != 0), None),
                        "visit_max_abs": maximums.tolist(),
                        "logit_max_abs": rows[-1]["logit_max_abs"],
                    }
        if (block_cache.seq_len != start + accepted or
                (serial_cache is not None and serial_cache.seq_len != start + accepted)):
            raise RuntimeError("cache position mismatch")
        start += accepted
        round_index += 1
        if round_index % 16 == 0 or start == args.end:
            print(f"Verified {start}/{args.end} positions", file=sys.stderr, flush=True)
    summary = summarize(rows)
    for name in ("reference", "candidate"):
        summary[f"{name}_next_token_accuracy"] = sum(
            row[f"{name}_top1"] == row["target"] for row in rows) / len(rows)
    gates = quality_gates(summary)
    report = {"corpus_sha256": digest, "width": args.width,
              "serial_exact": args.serial_exact,
              "shared_schedule": args.shared_schedule,
              "prefix_only": args.prefix_only,
              "post_loop_oracle": args.post_loop_oracle,
              "greedy_stop": args.greedy_stop,
              "verification_environment": {
                  name: os.environ.get(name, "0")
                  for name in ("LAMQ_SERIAL_BATCH_ATTENTION", "LAMQ_SERIAL_BATCH_ROUTER",
                               "LAMQ_VERIFY_SELECTIVE_CLONE")
              },
              "candidate_seconds": candidate_seconds,
              "hierarchical_recent": args.hierarchical_recent,
              "hierarchical_direct": args.hierarchical_direct,
        "hierarchical_persistent": args.hierarchical_persistent,
        "hierarchical_ring": args.hierarchical_ring,
              "hierarchical_register_load": args.hierarchical_register_load,
              "hierarchical_lossless": args.hierarchical_lossless,
              "allocated_kv_bytes": block_cache.kv_bytes(),
              "reference_seconds": reference_seconds,
              "reference_cache_hit": bool(reference and reference.hit),
              "exact_hash_hits": exact_hash_hits,
              "partial_commit": args.partial_commit, "rounds": round_index,
              "summary": summary, "quality_gates": gates, "positions": rows}
    if args.trace_first_divergence:
        report["first_divergence"] = first_divergence
    if phase_seconds is not None:
        report["verification_phase_seconds"] = phase_seconds
    if args.accepted_report:
        accepted_report = json.loads(args.accepted_report.read_text())
        anchor = accepted_report["summary"]
        if (accepted_report["corpus_sha256"] != digest
                or [r["position"] for r in accepted_report["positions"]] != [r["position"] for r in rows]
                or not np.isclose(anchor["reference_perplexity"], summary["reference_perplexity"], rtol=1e-8)):
            raise ValueError("Accepted report does not match serial reference")
        ratio = summary["perplexity_ratio"] / anchor["perplexity_ratio"]
        gates["cumulative_perplexity"] = {"value": (ratio - 1) * 100,
                                          "limit": 0, "direction": "max",
                                          "passed": bool(ratio <= 1 + 1e-12)}
    if reference:
        reference.finish()
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summary": summary, "quality_gates": gates}, indent=2))
    if not all(gate["passed"] for gate in gates.values()):
        raise SystemExit("block verification quality gate failed")


if __name__ == "__main__":
    main()
