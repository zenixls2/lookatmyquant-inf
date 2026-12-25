"""Plan serial parity checks. Only --gpu runs the guarded component CLIs."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import parity_native_qwen4_cold_encode as cold
import parity_native_qwen4_gu_input as gu
import parity_native_qwen4_lm5 as lm5
import qwen4_lm5_guard as guard

ROOT = Path(__file__).resolve().parent


def plan(args):
    f = args.fixtures
    for name, module, extra in (
        ("gu_input", "gu_input", []),
        ("project_layer0", "project", [f/"gu", f/"dn"]),
        ("project_layer3_39", "project", [f/"layer3-gu", f/"layer39-dn"]),
        ("cold_encode", "cold_encode", ["--fixtures", f]),
        ("scatter_reduce", "scatter_reduce", []),
        ("lm5", "lm5", [args.model, "--config", args.config]),
        ("mixed_moe", "moe", [args.model]),
        ("stock_router", "router", [args.model]),
        ("routed_moe", "moe", [args.model, "--routed"]),
        ("mixed_moe_tail", "moe", [args.model, "--reduce-tail"]),
        ("routed_moe_tail", "moe", [args.model, "--routed", "--reduce-tail"]),
        ("gdn", "gdn", []),
    ):
        cmd = [sys.executable, ROOT/f"parity_native_qwen4_{module}.py", "--gpu",
               args.upstream, *extra, args.output/name]
        yield name, list(map(str, cmd))


def load(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate key in {path}")
        return obj

    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError(f"Missing or invalid report: {path}")
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def expect(actual, expected, field):
    # JSON equality distinguishes booleans, floats and integer counts.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Incorrect {field}: {actual!r}, expected {expected!r}")


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Malformed SHA-256")
    return value


def validate_guard(report):
    peak = report["peak_sampled_footprint_bytes"]
    free = report["minimum_free_percent"]
    if (type(peak) is not int or type(free) is not int or peak <= 0 or
            not guard.safe(peak, report["required_pressure"], free)):
        raise ValueError("Unsafe or unsampled watchdog report")
    expect(report, dict(completed=True, limit_bytes=16 << 30, stop_bytes=guard.STOP_BYTES,
                        peak_sampled_footprint_bytes=peak, minimum_free_percent=free,
                        free_floor_percent=guard.FREE_FLOOR, required_pressure=1), "watchdog")


def validate(name, report, *, mlx=cold.MLX):
    from qwen4_parity_environment import SUPPORTED
    if mlx not in SUPPORTED:
        raise ValueError("Unknown parity MLX version")
    identity = dict(upstream_revision=cold.REVISION, mlx=mlx)
    if name == "gu_input":
        cases = [dict(rows=r, slots=list(s), fp16_values=len(s)*2048,
                      untouched_tail_values=(9-len(s))*2048, bit_differences=0)
                 for r, s in gu.CASES]
        expected = dict(**identity, cases=cases, fixture_sha256=digest(report["fixture_sha256"]))
    elif name in ("project_layer0", "project_layer3_39"):
        expected = dict(upstream_revision=cold.REVISION)
        for side, width in (("gu", 1024), ("dn", 2048)):
            stats = dict(fp32_by_route=[n*width for n in range(1, 9)],
                         fp32_values=36*width, bit_differences=0)
            expected[side] = dict(direct=stats, route_project=stats,
                                  fixture_sha256=digest(report[side]["fixture_sha256"]))
    elif name == "cold_encode":
        stages = {key: dict(checked=8*stride//struct.calcsize(code), bit_mismatched_values=0)
                  for key, stride, code in cold.STAGES}
        expected = dict(**identity, passed=True, layer=0, model_revision=cold.MODEL,
                        archive_sha256=cold.ARCHIVE, metadata_sha256=cold.META,
                        fixtures=cold.FIXTURES, cases={"1": stages, "8": stages})
    elif name == "scatter_reduce":
        cases = [dict(rows=r, fp32_values=r*8*2048, bf16_values=r*2048,
                      fp32_bit_differences=0, bf16_bit_differences=0) for r in range(1, 5)]
        expected = dict(**identity, cases=cases, fixture_sha256=digest(report["fixture_sha256"]))
    elif name == "lm5":
        layers = report["layer_indices"]
        if (not isinstance(layers, list) or len(layers) != 17 or
                any(type(i) is not int or not 0 <= i < 40 for i in layers) or
                layers != sorted(set(layers))):
            raise ValueError("Invalid LM5 layer indices")
        expected = dict(layer_indices=layers, fp32_values=17*3*8192, bit_differences=0,
                        reference_revision=cold.REVISION, mlx=mlx, full_model=False,
                        packed_inputs_sha256=digest(report["packed_inputs_sha256"]),
                        config={lm5.KEY: "1"})
    elif name in ("mixed_moe", "routed_moe", "mixed_moe_tail", "routed_moe_tail"):
        if report.get("reduce_tail") is not name.endswith("_tail"):
            raise ValueError("Unexpected reduction scheduling policy")
        hot, end = report["hot_setup"], report["cold_end"]
        for stats, fields in ((hot, "slab_bytes sign_bytes payload_bytes payload_preads"),
                              (end, "slots slot_bytes slab_bytes")):
            if any(type(stats.get(k)) is not int or stats[k] <= 0 for k in fields.split()):
                raise ValueError("Invalid MoE store counters")
        expect([hot["layers"], hot["experts"], hot["sign_bytes"]], [1, 34, 2048], "hot plan")
        if (hot["slab_bytes"] + hot["sign_bytes"] > 128 << 20 or end["slab_bytes"] > 16 << 20
                or end["slots"] < 8 or end["slots"] * end["slot_bytes"] != end["slab_bytes"]
                or hot["payload_bytes"] <= hot["sign_bytes"]):
            raise ValueError("Invalid layer-0 storage")
        if name.startswith("routed_moe"):
            runs = report["runs"]
            if not isinstance(runs, list) or len(runs) != 4:
                raise ValueError("Expected two pairs of routed calls")
            totals = dict(hits=0, misses=0, read_bytes=0)
            for i, row in enumerate(runs):
                ids, delta = row["ids"], row["cold_delta"]
                if (not isinstance(ids, list) or len(ids) != 8 or
                        any(type(e) is not int or not 0 <= e < 256 for e in ids) or len(set(ids)) != 8):
                    raise ValueError("Invalid routed IDs")
                expect(row, dict(ids=ids, weights_mismatches=0, ids_mismatches=0,
                                 routes_mismatches=0, final_mismatches=0, cold_delta=delta), name)
                if set(delta) != set(totals) or any(type(v) is not int or v < 0 for v in delta.values()):
                    raise ValueError("Invalid routed cold counters")
                hits, misses, size = (delta[k] for k in totals)
                if (hits+misses > 8 or not misses <= size <= misses*end["slot_bytes"]
                        or (not i and hits)):
                    raise ValueError("Invalid routed reads")
                if i % 2:
                    prior = runs[i-1]["cold_delta"]
                    if ids != runs[i-1]["ids"] or misses or hits != prior["hits"]+prior["misses"]:
                        raise ValueError("Warm replay changed routing or reloaded experts")
                for key in totals:
                    totals[key] += delta[key]
            return expect(report, dict(**identity, layer=0, metadata_sha256=cold.META, ok=True,
                                       errors=[], hot_setup=hot, cold_end=dict(end, **totals),
                                       runs=runs, reduce_tail=name.endswith("_tail")), name)
        # Pinned META: first eight ascending cold IDs. All following cold
        # jobs reuse the first four; deduplication occurs before staging.
        runs = {}
        for case, rows, hits, misses in (("all_hot", 1, 0, 0), ("all_cold", 1, 0, 8),
                                        ("mixed", 1, 4, 0), ("repeated", 4, 4, 0),
                                        ("repeated_warm", 4, 4, 0)):
            delta = dict(hits=hits, misses=misses, read_bytes=6868480 if misses else 0)
            runs[case] = dict(route_mismatches=[[0]*8]*rows, final_mismatches=[0]*rows,
                              cold_delta=delta, hot=hot)
        expected = dict(**identity, layer=0, metadata_sha256=cold.META, ok=True, errors=[],
                        hot_setup=hot, runs=runs,
                        cold_end=dict(end, hits=12, misses=8, read_bytes=6868480))
    elif name == "gdn":
        fields = ("conv_in", "rec_in", "normalized", "y", "core", "conv_out", "rec_out", "core_bf16")
        zeros = {field + "_mismatches": 0 for field in fields}
        steps = [dict(position=pos, accepted=i != 2, **zeros)
                 for i, pos in enumerate((0, 1, 2, 2, 3))]
        expected = dict(**identity, seed=42, zero_start=True, ok=True, steps=steps)
    elif name == "stock_router":
        stock = report["cases"]["stock"]["reference_ids"]
        if (not isinstance(stock, list) or len(stock) != 8 or
                any(type(i) is not int or not 0 <= i < 256 for i in stock) or len(set(stock)) != 8):
            raise ValueError("Invalid stock router IDs")
        boundary = [251, 183, 147, 111, 87, 55, 8, 3]
        ordered = dict(stock=stock, equal=list(range(8)), tied_eighth=boundary,
                       rounded_tie=boundary, stable_witness=list(range(8)))
        cases = {key: dict(logits_mismatches=0, probs_mismatches=0, ids_mismatches=0,
                           weights_mismatches=0, reference_ids=ids, actual_ids=ids)
                 for key, ids in ordered.items()}
        expected = dict(**identity, layer=0, ok=True, cases=cases)
    else:
        raise ValueError(f"Unknown component {name}")
    if name.startswith("mixed_moe"):
        expected["reduce_tail"] = name.endswith("_tail")
    expect(report, expected, name)


def run(output, steps):
    output.mkdir(mode=0o700)
    summary = dict(completed=False, validated=[], commands=dict(steps))
    first = {}
    stock_ids = None
    try:
        for name, cmd in steps:
            summary["current"] = name
            directory = output/name
            if directory.exists() or directory.is_symlink():
                raise FileExistsError(directory)
            print(f"Running {name}; diagnostics: {output/name}.log", flush=True)
            with (output/f"{name}.log").open("xb") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            if directory.is_symlink():
                raise ValueError(f"Unexpected linked output: {directory}")
            validate_guard(load(directory/"guard.json"))
            report = load(directory/"parity.json")
            validate(name, report)
            if name == "stock_router":
                stock_ids = report["cases"]["stock"]["reference_ids"]
            elif name.startswith("routed_moe"):
                # Same layer-zero gate and first seeded T1 input in both oracles.
                expect(report["runs"][0]["ids"], stock_ids, "router/dispatch selection")
            if name.endswith("_tail"):
                baseline = load(output/name[:-5]/"parity.json")
                for key in ("runs", "cold_end"):
                    expect(report[key], baseline[key], "tail vs separate " + key)
            if name == "project_layer0":
                first = report
            elif name == "project_layer3_39":
                for side in ("gu", "dn"):
                    if report[side]["fixture_sha256"] == first[side]["fixture_sha256"]:
                        raise ValueError(f"Repeated {side} projection fixture")
            summary["validated"].append(name)
        summary.pop("current")
        summary["completed"] = True
    except BaseException as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        with (output/"summary.json").open("x") as out:
            json.dump(summary, out, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--upstream", type=Path, default=Path.home()/"qwen4-upstream-review")
    parser.add_argument("--fixtures", type=Path, default=Path.home()/"kv-cache-validation/qwen4-project")
    parser.add_argument("--config", type=Path, default=ROOT/"qwen4_lm5_parity_config.json")
    parser.add_argument("--model", type=Path,
                        default=ROOT/"models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args(argv)
    if args.gpu and args.output is None:
        parser.error("--gpu requires a fresh output directory")
    args.output = (args.output or Path("NEW_OUTPUT")).absolute()
    if not args.gpu:
        print(json.dumps(dict(dry_run=True, commands=dict(plan(args))), indent=2))
        return
    run(args.output, list(plan(args)))


if __name__ == "__main__":
    main()
