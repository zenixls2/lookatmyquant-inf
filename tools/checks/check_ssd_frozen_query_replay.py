"""Validate matched native frozen-query replay; never reports model throughput."""
import argparse
import json
import math
from pathlib import Path


def check(report):
    if (report.get("benchmark_kind") != "frozen-query-replay" or
            report.get("production_throughput_valid") not in (False, 0) or
            report.get("ssd_feature_replay") is not True):
        raise ValueError("expected explicitly labeled diagnostic replay")
    p = report["ssd_feature_replay_profile"]
    for key in ("visits", "failures", "parity_failures"):
        if type(p.get(key)) is not int or p[key] < 0:
            raise ValueError(f"invalid/missing replay counter: {key}")
    for arm in ("baseline", "preload", "demand"):
        for suffix in ("read_bytes", "cache_hits", "cache_misses", "seconds"):
            key = f"{arm}_{suffix}"
            value = p.get(key)
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or (suffix != "seconds" and type(value) is not int)):
                raise ValueError(f"invalid/missing replay counter: {key}")
    if p["failures"] or p["parity_failures"]:
        raise ValueError("replay failure or descriptor/order/payload mismatch")
    if not report.get("kv_ssd_slots") or not p["visits"] or not p["baseline_read_bytes"]:
        raise ValueError("nonresident ranked demand was not exercised")
    feature = report["ssd_feature_profile"]
    if feature.get("failures") or not feature.get("predicted_rows"):
        raise ValueError("successful draft-feature prediction was not exercised")
    total = p["preload_read_bytes"] + p["demand_read_bytes"]
    requests = p["demand_cache_hits"] + p["demand_cache_misses"]
    return dict(
        benchmark_kind="frozen-query-replay",
        actual_query_end_to_end=False, asynchronous_overlap_measured=False,
        exact_descriptors_order_payload=True, visits=p["visits"],
        baseline_read_bytes=p["baseline_read_bytes"],
        preload_read_bytes=p["preload_read_bytes"], demand_read_bytes=p["demand_read_bytes"],
        preload_plus_demand_read_bytes=total,
        total_to_baseline_read_ratio=total / p["baseline_read_bytes"],
        demand_cache_hits=p["demand_cache_hits"], demand_cache_misses=p["demand_cache_misses"],
        demand_hit_rate=p["demand_cache_hits"] / requests if requests else None,
        baseline_seconds=p["baseline_seconds"],
        preload_plus_demand_seconds=p["preload_seconds"] + p["demand_seconds"],
        feature_source=report.get("ssd_feature_source"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(json.loads(args.report.read_text())), indent=2))
