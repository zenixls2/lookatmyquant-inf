"""Matched actual-Q attention comparison; diagnostic split overhead is included."""
import argparse
import json
import math
import statistics
from pathlib import Path


def compare(control, candidate, memory_fit=False):
    if not control or len(control) != len(candidate):
        raise ValueError("equal nonempty groups required")
    anchor = control[0]
    matched = (
        "prompt_ids", "context", "width", "prefill_width", "mode", "shared_loop_kv",
        "loop_passes", "kernel_environment", "output_ids", "windows", "prefill_picks",
        "kv_ssd_slots", "kv_ssd_sink_tokens", "kv_ssd_recent_pages",
        "kv_ssd_resident_recent", "kv_global_allocated_bytes",
        "kv_sliding_allocated_bytes", "kv_cold_allocated_bytes",
        "kv_ssd_ring_allocated_bytes", "kv_ssd_staging_allocated_bytes",
        "kv_ssd_cpu_staging_allocated_bytes", "kv_ssd_index_allocated_bytes",
        "kv_ssd_archive_bytes", "kv_ssd_write_bytes",
    )
    for group, enabled in ((control, False), (candidate, True)):
        for r in group:
            if r.get("ssd_feature_prefetch") is not enabled:
                raise ValueError("expected index-only control and feature-preload candidate")
            if r.get("benchmark_kind") != "actual-query-ranked-split" or r.get(
                    "production_throughput_valid") is not False or r.get(
                    "ssd_actual_q_ranked") is not True:
                raise ValueError("not an actual-query-ranked split diagnostic")
            for key in matched:
                if key not in anchor or anchor[key] != r.get(key):
                    raise ValueError(f"unmatched configuration, resources or outputs: {key}")
            for key in ("dflash2_backend", "dspark_backend"):
                if (key in anchor) != (key in r) or anchor.get(key) != r.get(key):
                    raise ValueError(f"unmatched backend: {key}")
            if r.get("teacher_draft_features", False) != anchor.get("teacher_draft_features", False):
                raise ValueError("unmatched teacher draft-feature qualification")
            p, f = r["ssd_ranked_profile"], r["ssd_feature_profile"]
            streaming = anchor.get("ssd_adaptive_stream", False)
            if r.get("ssd_adaptive_stream", False) != streaming:
                raise ValueError("unmatched streaming consumer")
            if streaming:
                if r.get("ssd_omission_tolerance") != 0:
                    raise ValueError("streaming comparison requires zero omission tolerance")
                for key in ("streaming_enabled", "stream_chunks", "stream_pages", "stream_allocated_bytes"):
                    if key not in p or p[key] != anchor["ssd_ranked_profile"].get(key):
                        raise ValueError(f"unmatched streaming coverage/resources: {key}")
                if not memory_fit and not (p["streaming_enabled"] and p["stream_chunks"] and p["stream_pages"]):
                    raise ValueError("streaming consumer was not exercised")
            for key in ("visits", "selection_hash", "payload_hash"):
                if key not in p or p[key] != anchor["ssd_ranked_profile"].get(key):
                    raise ValueError(f"final attention mismatch: {key}")
            for key in ("allocated_bytes", "capture_bytes", "hot_cache_bytes", "top_pages"):
                if f[key] != anchor["ssd_feature_profile"][key]:
                    raise ValueError(f"unmatched feature budget: {key}")
            if p["failures"] or f["failures"] or f["diagnostic_read_bytes"]:
                raise ValueError("failed or contaminated read accounting")
            if p["demand_read_bytes"] + p["archive_read_bytes"] + f["extra_read_bytes"] != r["kv_ssd_read_bytes"]:
                raise ValueError("preload plus demand plus archive does not account for all reads")
            if not enabled and (f["extra_read_bytes"] or f["submitted"]):
                raise ValueError("control performed speculative reads")
            if memory_fit:
                if any(p.values()) or any(f.values()) or r["split_contract_commands"]:
                    raise ValueError("memory-fit allocated resources or replaced commands")
                if any(r[k] for k in matched if k.startswith("kv_ssd_") and
                       k not in ("kv_ssd_sink_tokens", "kv_ssd_recent_pages")):
                    raise ValueError("memory-fit SSD resources/activity")
            elif not (p["enabled"] and p["visits"] and r["kv_ssd_slots"]):
                raise ValueError("actual-Q SSD consumer was not exercised")
            elif enabled and not (f["submitted"] and f["completed"] and f["predicted_rows"]):
                raise ValueError("asynchronous prediction was not exercised")
            elif enabled and not p["preload_joins_at_q"]:
                raise ValueError("advisory reads did not reach the completed-Q boundary")
            for key in ("decode_seconds", "wall_seconds", "decode_tokens_per_second"):
                if not math.isfinite(r[key]) or r[key] <= 0:
                    raise ValueError(f"invalid timing: {key}")

    def summarize(group):
        def avg(key):
            return statistics.mean(r[key] for r in group)
        hits = sum(r["ssd_ranked_profile"]["demand_hits"] for r in group)
        misses = sum(r["ssd_ranked_profile"]["demand_misses"] for r in group)
        return dict(
            decode_seconds=avg("decode_seconds"), wall_seconds=avg("wall_seconds"),
            tokens_per_second=avg("decode_tokens_per_second"),
            total_read_bytes=avg("kv_ssd_read_bytes"),
            preload_read_bytes=statistics.mean(r["ssd_feature_profile"]["extra_read_bytes"] for r in group),
            demand_read_bytes=statistics.mean(r["ssd_ranked_profile"]["demand_read_bytes"] for r in group),
            archive_read_bytes=statistics.mean(r["ssd_ranked_profile"]["archive_read_bytes"] for r in group),
            preload_inflight_at_q=sum(r["ssd_ranked_profile"]["preload_inflight_at_q"] for r in group),
            preload_wait_at_q_seconds=statistics.mean(
                r["ssd_ranked_profile"]["preload_wait_at_q_seconds"] for r in group),
            demand_hit_rate=hits / (hits + misses) if hits + misses else 0,
        )
    a, b = summarize(control), summarize(candidate)
    return dict(actual_query_ranked_attention=not memory_fit,
                adaptive_streaming=anchor.get("ssd_adaptive_stream", False),
                exact_outputs_and_selection=True,
                tokens_compared=len(anchor["output_ids"]) * len(control) * 2,
                memory_fit_noop=memory_fit, split_synchronization_included=True,
                production_qualified=False, physical_ssd_latency_measured=False,
                control=a, candidate=b,
                throughput_change_percent=100 * (b["tokens_per_second"] / a["tokens_per_second"] - 1),
                total_read_ratio=b["total_read_bytes"] / a["total_read_bytes"] if a["total_read_bytes"] else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, nargs="+", required=True)
    p.add_argument("--candidate", type=Path, nargs="+", required=True)
    p.add_argument("--memory-fit", action="store_true")
    a = p.parse_args()
    print(json.dumps(compare([json.loads(x.read_text()) for x in a.control],
                             [json.loads(x.read_text()) for x in a.candidate],
                             a.memory_fit), indent=2))
