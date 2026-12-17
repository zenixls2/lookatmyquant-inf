"""Check full-model command replacement, not ranked-SSD or throughput claims."""
import argparse
import json
from pathlib import Path


def check(control, split, memory_fit=False):
    if control.get("ssd_split_contract_test") is not False or split.get("ssd_split_contract_test") is not True:
        raise ValueError("expected ordinary control and split-contract candidate")
    if split.get("benchmark_kind") != "split-readiness-contract":
        raise ValueError("not a split-readiness diagnostic")
    if split.get("production_throughput_valid") is not False:
        raise ValueError("diagnostic throughput must be invalid")
    if control.get("split_contract_visits") != 0 or control.get("split_contract_commands") != 0:
        raise ValueError("control unexpectedly replaced commands")
    for key in ("prompt_ids", "context", "width", "prefill_width", "mode",
                "shared_loop_kv", "loop_passes", "kernel_environment",
                "output_ids", "windows", "prefill_picks",
                "kv_ssd_slots", "kv_ssd_sink_tokens", "kv_ssd_recent_pages",
                "kv_ssd_resident_recent", "kv_ssd_read_bytes", "kv_ssd_write_bytes",
                "kv_global_allocated_bytes", "kv_sliding_allocated_bytes"):
        if key not in control or control[key] != split.get(key):
            raise ValueError(f"missing or unmatched field: {key}")
    for key in ("dflash2_backend", "dspark_backend"):
        if (key in control) != (key in split) or control.get(key) != split.get(key):
            raise ValueError(f"unmatched backend: {key}")
    visits = split.get("split_contract_visits")
    commands = split.get("split_contract_commands")
    if type(visits) is not int or type(commands) is not int:
        raise ValueError("missing split counters")
    if memory_fit:
        for report in (control, split):
            for key in ("kv_ssd_slots", "kv_ssd_read_bytes", "kv_ssd_write_bytes",
                        "kv_ssd_ring_allocated_bytes", "kv_ssd_staging_allocated_bytes",
                        "kv_ssd_cpu_staging_allocated_bytes", "kv_ssd_index_allocated_bytes"):
                if report.get(key) != 0:
                    raise ValueError(f"memory-fit SSD activity/resources: {key}")
            profile = report.get("ssd_feature_profile")
            if not profile or any(v != 0 for v in profile.values()):
                raise ValueError("memory-fit feature activity/resources")
        if visits or commands:
            raise ValueError("memory-fit path replaced commands")
    elif not (split["kv_ssd_slots"] > 0 and visits > 0 and commands > 0):
        raise ValueError("nonresident split path was not exercised")
    return dict(exact_outputs_prefill_windows=True,
                tokens_per_arm=len(split["output_ids"]),
                completed_q_visits=visits, replaced_commands=commands,
                memory_fit_noop=memory_fit,
                actual_query_ranked_attention=False,
                asynchronous_overlap_measured=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--memory-fit", action="store_true")
    a = p.parse_args()
    print(json.dumps(check(json.loads(a.control.read_text()),
                           json.loads(a.split.read_text()), a.memory_fit), indent=2))
