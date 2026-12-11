"""Compare matched native speculative SSD runs; never mixes selection policies."""
import argparse
import json
import statistics
from pathlib import Path


def compare(control, candidate):
    if not control or len(control) != len(candidate):
        raise ValueError("supply equal nonempty control and candidate groups")
    anchor = control[0]
    keys = ("prompt_ids", "context", "width", "prefill_width", "mode",
            "shared_loop_kv", "loop_passes", "kv_ssd_slots",
            "kv_ssd_sink_tokens", "kv_ssd_recent_pages", "kv_ssd_resident_recent",
            "dflash2_backend", "dspark_backend", "kernel_environment")
    for report in control + candidate:
        if (report.get("ssd_feature_replay") or
                report.get("benchmark_kind") == "frozen-query-replay" or
                report.get("production_throughput_valid", True) == False):
            raise ValueError("diagnostic replay cannot be compared as production throughput")
        for key in keys:
            if report.get(key) != anchor.get(key):
                raise ValueError(f"unmatched configuration: {key}")
        if report["output_ids"] != anchor["output_ids"]:
            raise ValueError("generated token mismatch")
        if report["windows"] != anchor["windows"]:
            raise ValueError("verification schedule or acceptance mismatch")
    feature = any(r.get("ssd_feature_prefetch", False) for r in candidate)
    flag = "ssd_feature_prefetch" if feature else "ssd_speculative_prefetch"
    if any(r.get(flag, False) for r in control):
        raise ValueError("control has prefetch enabled")
    if not all(r.get(flag, False) for r in candidate):
        raise ValueError("candidate lacks prefetch")
    if feature:
        if any(r.get("ssd_speculative_prefetch", False) for r in control + candidate):
            raise ValueError("feature comparison mixes window prefetch")
        if not all(r.get("ssd_feature_observe", False) for r in control + candidate):
            raise ValueError("feature control must use identical capture/bank/cache resources")
    def mean(group, key):
        return statistics.mean(r[key] for r in group)
    a = mean(control, "decode_tokens_per_second")
    b = mean(candidate, "decode_tokens_per_second")
    result = {
        "runs_per_group": len(control),
        "prefetch_kind": "feature" if feature else "window",
        "tokens_compared": sum(len(r["output_ids"]) for r in control + candidate),
        "exact_outputs_and_windows": True,
        "active_ssd_slots": anchor["kv_ssd_slots"],
        "control_tokens_per_second": a,
        "candidate_tokens_per_second": b,
        "throughput_change_percent": 100 * (b / a - 1),
        "control_read_bytes": mean(control, "kv_ssd_read_bytes"),
        "candidate_read_bytes": mean(candidate, "kv_ssd_read_bytes"),
    }
    profiles = [r.get("ssd_prefetch_profile") for r in candidate]
    if all(p is not None for p in profiles):
        for key in ("submitted", "consumed", "failures", "ready_before_wait",
                    "worker_seconds", "wait_seconds"):
            result["candidate_prefetch_" + key] = statistics.mean(p[key] for p in profiles)
        if result["candidate_prefetch_failures"]:
            raise ValueError("candidate prefetch failures")
    if feature:
        result["control_feature_profiles"] = [r.get("ssd_feature_profile") for r in control]
        result["candidate_feature_profiles"] = [r.get("ssd_feature_profile") for r in candidate]
        for r in control + candidate:
            p = r.get("ssd_feature_profile")
            if not p or not p.get("enabled"):
                raise ValueError("feature capture/prefetch was not exercised")
            if p.get("failures") or p.get("diagnostic_read_bytes"):
                raise ValueError("feature failure or diagnostic cache warming")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(
        [json.loads(p.read_text()) for p in args.control],
        [json.loads(p.read_text()) for p in args.candidate]), indent=2))


if __name__ == "__main__":
    main()
