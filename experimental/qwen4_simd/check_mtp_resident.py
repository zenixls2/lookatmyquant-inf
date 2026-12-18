"""Compare a streamed control against an expert policy or eight-position request."""
import argparse
import json
from pathlib import Path
from build_port import digest
from run_mtp_adaptive import verify


def preload_wait(lines, resident):
    """Return the exposed join time in ms, or None for a synchronous load."""
    joins = [i for i,line in enumerate(lines) if line.startswith("resident_preload ")]
    loads = [i for i,line in enumerate(lines) if line.startswith("q4resident_init ")]
    first = next((i for i,line in enumerate(lines) if line.startswith("q4warm ")), None)
    if len(loads) != resident:
        raise ValueError("Wrong resident setup count")
    if not joins:
        if loads and first is not None and loads[0] < first:
            raise ValueError("Missing resident preload join")
        return None
    if len(joins) != 1 or not loads or first is None or not loads[-1] < joins[0] < first:
        raise ValueError("Misplaced resident preload join")
    _, count, success, ns = lines[joins[0]].split()
    if int(count) != resident or success != "1" or int(ns) < 0:
        raise ValueError("Incomplete resident preload")
    return int(ns) / 1e6


def stage_wait(lines, resident, eight):
    """Check publication before the first warm hash and report the join in ms."""
    joins = [i for i, line in enumerate(lines) if line.split()[:1] == ["stage_prepared"]]
    if not joins:
        return None
    warm = next((i for i, line in enumerate(lines) if line.startswith("q4warm ")), None)
    if resident or eight or len(joins) != 1 or warm is None or joins[0] >= warm:
        raise ValueError("Unexpected verifier stage preparation")
    _, success, ns = lines[joins[0]].split()
    if success != "1" or not ns.isdecimal():
        raise ValueError("Failed verifier stage preparation")
    return int(ns) / 1e6


def prompt_windows(lines, wide=False):
    """Validate one ordered publication per eligible layer before the stage join."""
    records = [(i, line.split()) for i, line in enumerate(lines) if line.startswith("q4window")]
    if not records:
        return False
    expected = [["q4window", str(layer), "1"] for layer in range(4, 40 if wide else 38)]
    join = next((i for i, line in enumerate(lines) if line.startswith("stage_prepared ")), -1)
    if [row for _, row in records] != expected or records[-1][0] >= join:
        raise ValueError("Incomplete or misplaced prompt expert windows")
    return True


def read(folder):
    result = json.loads((folder / "result.json").read_text())
    guard = json.loads((folder / "guard.json").read_text())
    if (not guard["completed"] or guard["minimum_free_percent"] < guard["free_floor_percent"]
            or not 0 < guard["peak_sampled_footprint_bytes"] < guard["stop_bytes"]):
        raise ValueError("Invalid guard record")
    resident = result.setdefault("resident_layers", int(result.get("resident_layer0", False)))
    policy = result.setdefault("expert_policy", "standard")
    eight = result.setdefault("eight", False)
    if (result.get("resident_layer0", False) != bool(resident) or result["timed_decode_forwards"] != 127
            or result["engine_timings"]["cache_n"] != 0 or len(result["prompt_ids"]) != 64):
        raise ValueError("Unexpected request configuration")
    lines = (folder / "worker.log").read_text().splitlines()
    counts = verify(lines, result["output_ids"], result["split_prefill"], resident, policy, eight, result.get("bank_geometry"))
    if counts != tuple(result[key] for key in ("rounds", "accepted", "offered")):
        raise ValueError("Inconsistent draft counters")
    result["peak_mib"] = guard["peak_sampled_footprint_bytes"] / 2**20
    result["staged_bytes"] = sum(int(line.split()[5]) for line in lines if line.startswith("q4parts "))
    result["stage_wait_ms"] = stage_wait(lines, resident, eight)
    result["prompt_windows"] = prompt_windows(lines, policy == "wide")
    if result["prompt_windows"] and (policy not in ("standard", "wide") or result["stage_wait_ms"] is None):
        raise ValueError("Prompt expert windows require a prepared standard or wide stage")
    wait = preload_wait(lines, resident)
    if wait is not None:
        result["preload_wait_ms"] = wait
    if resident:
        init = [line.split() for line in lines if line.startswith("q4resident_init ")]
        result["staged_bytes"] += sum(int(row[2]) for row in init)
        result["setup_ms"] = sum(int(row[3]) for row in init) / 1e6
    return result, lines


def compare(control, candidate, require_stage=False, require_windows=False):
    a, x = read(control)
    b, y = read(candidate)
    if require_windows:
        if a["prompt_windows"] or not b["prompt_windows"] or a["stage_wait_ms"] is None:
            raise ValueError("Expected two prepared stages with reuse only in the candidate")
        if a["expert_policy"] != b["expert_policy"] or a.get("bank_geometry") != b.get("bank_geometry"):
            raise ValueError("Different expert bank geometry")
    if require_stage and (a["stage_wait_ms"] is not None or b["stage_wait_ms"] is None):
        raise ValueError("Expected preparation only in the candidate")
    wide = require_windows and a["expert_policy"] == "wide"
    if a["resident_layers"] or a["eight"] or (not wide and a["expert_policy"] != "standard"):
        raise ValueError("Expected a standard streamed control")
    for name in ("prompt.bin", "first_logits.bin"):
        if digest(control / name) != digest(candidate / name):
            raise ValueError("Different " + name)
    for key in ("output_ids", "prompt_ids", "router_mode", "split_prefill"):
        if a[key] != b[key]:
            raise ValueError("Different " + key)
    # Eight positions intentionally propose a different number of drafts.
    tags = ("q4warm ",) if b["eight"] else ("q4warm ", "q4stop ", "q4extra ", "q4share ", "q4grid ")
    if require_windows:
        tags += ("q4bulk ", "q4retry ", "prompt_kv ", "repair_kv ")
    for tag in tags:
        if [s for s in x if s.startswith(tag)] != [s for s in y if s.startswith(tag)]:
            raise ValueError("Divergence in " + tag)
    def streamed(lines):
        rows = [s.split()[1:6] for s in lines if s.startswith("q4parts ") and int(s.split()[2]) >= b["resident_layers"]]
        # Warm entries may change miss counts and bytes only inside these banks.
        return [r[:3] if require_windows and 4 <= int(r[1]) < (40 if wide else 38) else r for r in rows]
    if (wide or b["expert_policy"] == "standard") and streamed(x) != streamed(y):
        raise ValueError("Unexpected change to other layers' expert reads")
    fields = ("client_decode_tps", "client_ttft_seconds", "client_request_seconds",
              "staged_bytes", "peak_mib", "setup_ms")
    metrics = {key: [a.get(key, 0), b.get(key, 0)] for key in fields}
    metrics["preload_wait_ms"] = [a.get("preload_wait_ms"), b.get("preload_wait_ms")]
    metrics["stage_wait_ms"] = [a["stage_wait_ms"], b["stage_wait_ms"]]
    metrics["prompt_windows"] = [a["prompt_windows"], b["prompt_windows"]]
    metrics["same_build"] = a["build_sha256"] == b["build_sha256"]
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--require-windows", action="store_true", help="Compare prepared stages with and without prompt expert reuse")
    checks.add_argument("--require-stage", action="store_true", help="Require preparation only in the candidate")
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.candidate, args.require_stage, args.require_windows), indent=2))
