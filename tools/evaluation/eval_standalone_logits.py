"""Score exported standalone logits against a cached upstream corpus reference."""
import argparse
import sys
import json
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.evaluation.eval_native_kv_accuracy import compare_logits, summarize
from tools.evaluation.eval_native_upstream_accuracy import quality_gates
from verification_reference import ReferenceLogits


def evaluate(report, logits, reference, accepted=None):
    tokens = reference.identity["tokens"]
    count = logits.shape[0]
    if (logits.ndim != 2 or logits.dtype != np.float32 or
            not 0 < count <= reference.count or logits.shape[1] != reference.array.shape[1] or
            report["mode"] != "teacher" or not report["shared_loop_kv"] or
            report["full_logits_input_ids"] != tokens[:count]):
        raise ValueError("mismatched standalone quality inputs")
    positions = None
    if accepted is not None:
        if (accepted["token_ids"] != tokens or
                accepted["upstream_environment"] != reference.identity["environment"]):
            raise ValueError("accepted report does not match the reference")
        positions = accepted["positions"][:count]
        if [row["position"] for row in positions] != list(range(1, count + 1)):
            raise ValueError("accepted report does not cover the scored prefix")
    elif count != reference.count:
        raise ValueError("initial baseline requires a complete corpus")
    picks = report["prefill_picks"] + report["output_ids"][1:]
    if len(picks) != count:
        raise ValueError("missing device greedy picks")
    rows = []
    for index, candidate in enumerate(logits):
        original = reference.array[index]
        if reference.logit_hash(original) != reference.witnesses[index]["sha256"]:
            raise ValueError(f"reference witness mismatch at row {index}")
        row = compare_logits(original, candidate, tokens[index + 1])
        if (row["candidate_top1"] != picks[index] or
                (positions is not None and
                 (row["target"] != positions[index]["target"] or
                  row["reference_nll"] != positions[index]["reference_nll"]))):
            raise ValueError(f"reference or greedy pick mismatch at row {index}")
        rows.append({"position": index + 1, **row})
    summary = summarize(rows)
    summary.update(
        reference_next_token_accuracy=sum(r["reference_top1"] == r["target"] for r in rows) / count,
        candidate_next_token_accuracy=sum(r["candidate_top1"] == r["target"] for r in rows) / count,
        bit_identical_positions=sum(r["logit_max_abs"] == 0 for r in rows),
        perplexity_change_percent=100 * (summary["perplexity_ratio"] - 1),
    )
    summary["quality_gates"] = quality_gates(summary)
    if positions is not None:
        cumulative = summary["perplexity_ratio"] / summarize(positions)["perplexity_ratio"]
        summary["cumulative_perplexity_change_percent"] = 100 * (cumulative - 1)
        summary["cumulative_gate_passed"] = bool(cumulative <= 1 + 1e-12)
    else:
        summary["cumulative_perplexity_change_percent"] = None
        summary["cumulative_gate_passed"] = None
    summary["quality_gate_passed"] = (
        summary["cumulative_gate_passed"] is not False and
        all(gate["passed"] for gate in summary["quality_gates"].values()))
    return {"full_corpus": count == reference.count, "summary": summary, "positions": rows,
            "token_ids": tokens, "upstream_environment": reference.identity["environment"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--accepted-report", type=Path)
    baseline.add_argument("--initialize-accepted", action="store_true",
                          help="qualify an initial baseline, with no cumulative comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identity = json.loads((args.reference_cache / "identity.json").read_text())
    reference = ReferenceLogits(args.reference_cache, identity)
    result = evaluate(json.loads(args.report.read_text()),
                      np.load(args.logits, mmap_mode="r", allow_pickle=False),
                      reference, json.loads(args.accepted_report.read_text())
                      if args.accepted_report else None)
    print(json.dumps(result["summary"], indent=2))
    if args.initialize_accepted:
        if not result["summary"]["quality_gate_passed"]:
            raise SystemExit("Initial baseline failed quality gates")
        with args.output.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
    else:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
