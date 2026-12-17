"""Assert that a requested feature preload is a no-op when KV fits memory."""
import argparse
import json
from pathlib import Path


def check(control, candidate):
    for key in ("prompt_ids", "context", "width", "prefill_width", "mode",
                "shared_loop_kv", "loop_passes", "kernel_environment",
                "kv_global_allocated_bytes", "kv_sliding_allocated_bytes",
                "dflash2_backend", "dspark_backend"):
        if control.get(key) != candidate.get(key):
            raise ValueError(f"unmatched configuration: {key}")
    if control.get("ssd_feature_prefetch") or not candidate.get("ssd_feature_prefetch"):
        raise ValueError("expected feature-disabled control and feature-requested candidate")
    for report in (control, candidate):
        for key in ("kv_ssd_slots", "kv_ssd_read_bytes", "kv_ssd_write_bytes",
                    "kv_ssd_ring_allocated_bytes", "kv_ssd_staging_allocated_bytes",
                    "kv_ssd_cpu_staging_allocated_bytes", "kv_ssd_index_allocated_bytes",
                    "ssd_feature_active", "ssd_feature_observe"):
            if key not in report or report[key] != 0:
                raise ValueError(f"memory-fit path is not a no-op: {key}")
        profile = report.get("ssd_feature_profile")
        if not profile or any(value != 0 for value in profile.values()):
            raise ValueError("memory-fit feature resources or activity are nonzero/missing")
        for key in ("allocated_bytes", "capture_bytes", "hot_cache_bytes",
                    "submitted", "extra_read_bytes"):
            if key not in profile:
                raise ValueError(f"missing feature counter: {key}")
    for key in ("output_ids", "windows", "prefill_picks"):
        if key not in control or control[key] != candidate.get(key):
            raise ValueError(f"numerical/schedule mismatch: {key}")
    return {"memory_fit_noop": True, "feature_allocated_bytes": 0,
            "ssd_read_bytes": 0, "exact_outputs_and_windows": True,
            "tokens_compared": len(candidate["output_ids"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(json.loads(args.control.read_text()),
                           json.loads(args.candidate.read_text())), indent=2))
