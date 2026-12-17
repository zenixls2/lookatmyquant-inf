"""Serialized matched ABBA runner for native speculative SSD prefetch.

Uses identical page budgets and drafter for control/candidate. The experiment
does not assert that the sparse policy itself is equivalent to dense attention.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from compare_ssd_speculative_prefetch import compare


def require_ac():
    result = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    if "Now drawing from 'AC Power'" not in result:
        raise RuntimeError("AC power required; no measurements accepted")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--kernel-config", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ssd-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    drafter = parser.add_mutually_exclusive_group(required=True)
    drafter.add_argument("--dspark-checkpoint", type=Path)
    drafter.add_argument("--dflash2-checkpoint", type=Path)
    parser.add_argument("--preset", type=int, choices=(128, 1088), default=128)
    parser.add_argument("--ssd-recent-pages", type=int, default=128)
    parser.add_argument("--ssd-sink-tokens", type=int, default=32)
    parser.add_argument("--ssd-read-workers", type=int, default=4)
    parser.add_argument("--ssd-resident-recent", action="store_true")
    parser.add_argument("--ssd-retain-sink", action="store_true")
    parser.add_argument("--prefetch-kind", choices=("window", "feature"), default="window")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(Path(__file__).with_name("bench_native_target_checkpoint.py")),
               "--skip-build", "--width", "8", "--preset", str(args.preset)]
    for name in ("build_dir", "kernel_config", "reference", "ssd_dir",
                 "ssd_recent_pages", "ssd_sink_tokens", "ssd_read_workers"):
        command += ["--" + name.replace("_", "-"), str(getattr(args, name))]
    if args.dspark_checkpoint:
        command += ["--dspark-checkpoint", str(args.dspark_checkpoint)]
    else:
        command += ["--dflash2-checkpoint", str(args.dflash2_checkpoint),
                    "--dflash2-backend", "metal-q4"]
    for name in ("ssd_resident_recent", "ssd_retain_sink"):
        if getattr(args, name):
            command += ["--" + name.replace("_", "-")]
    reports = {}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for name in ("control0", "prefetch0", "prefetch1", "control1"):
        output = Path(str(args.output_prefix) + "-" + name + ".json")
        if output.exists():
            raise FileExistsError(output)
        before = require_ac()
        run = command + ["--output", str(output)]
        if args.prefetch_kind == "feature":
            run += ["--ssd-feature-prefetch" if name.startswith("prefetch") else "--ssd-feature-observe"]
        elif name.startswith("prefetch"):
            run += ["--ssd-speculative-prefetch"]
        subprocess.run(run, cwd=root, check=True)
        after = require_ac()
        output.with_suffix(".power.txt").write_text(before + after)
        reports[name] = json.loads(output.read_text())
    result = compare([reports["control0"], reports["control1"]],
                     [reports["prefetch0"], reports["prefetch1"]])
    if not result["active_ssd_slots"]:
        raise RuntimeError("resident budget fits this context; no SSD prefetch was exercised")
    path = Path(str(args.output_prefix) + "-summary.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
