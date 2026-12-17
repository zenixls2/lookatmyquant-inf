"""Serialize AC-gated ABBA native actual-Q attention experiments (no Python inference)."""
import argparse
import sys
import json
from pathlib import Path
import subprocess

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.benchmarks.bench_native_target_checkpoint import benchmark_environment
from build_native_target_checkpoint import DEFAULT_CHECKPOINT
from compare_ssd_actual_query_ranked import compare


def run(build, output, drafters, memory_fit=False, streaming=False):
    env, flags = benchmark_environment("optimized", output / "ssd-prefetch-ordered-spec-config.json")
    env.update(NATIVE_SSD_DIR=str(output), NATIVE_SSD_SINK_TOKENS="32",
               NATIVE_SSD_READ_WORKERS="4", NATIVE_SSD_RESIDENT_RECENT="0",
               NATIVE_SSD_RETAIN_SINK="0", NATIVE_SSD_RECENT_PAGES="128" if memory_fit else "8",
               NATIVE_SSD_ACTUAL_Q_RANKED="1")
    flags.update({k: v for k, v in env.items() if k.startswith("NATIVE_SSD_")})
    for drafter in drafters:
        policy = "adaptive-stream" if streaming else "actual-query-ranked"
        prefix = output / f"{policy}-{drafter}{'-fit' if memory_fit else ''}"
        reports = {"control": [], "candidate": []}
        source = json.loads((output / f"model-split-contract-{drafter}-split.fixture.json").read_text())
        source.update(ssd_actual_q_ranked=True, ssd_split_contract_test=False,
                      ssd_adaptive_stream=streaming,
                      ssd_feature_replay=False, ssd_feature_observe=True,
                      ssd_speculative_prefetch=False, ssd_prefetch_validation=False)
        for arm in ("control0", "candidate0", "candidate1", "control1"):
            power = subprocess.check_output(["pmset", "-g", "batt"], text=True)
            if "AC Power" not in power:
                raise RuntimeError(f"AC power required: {power}")
            group = "candidate" if arm.startswith("candidate") else "control"
            fixture = Path(f"{prefix}-{arm}.fixture.json")
            spec = dict(source, ssd_feature_prefetch=(group == "candidate"))
            fixture.write_text(json.dumps(spec, indent=2) + "\n")
            report = Path(f"{prefix}-{arm}.json")
            if report.exists():
                raise FileExistsError(report)
            with report.open("w") as stdout, Path(f"{prefix}-{arm}.log").open("w") as stderr:
                subprocess.run([str(build / "bench-native-target-checkpoint"),
                                str(DEFAULT_CHECKPOINT), str(build), str(fixture)],
                               env=env, check=True, stdout=stdout, stderr=stderr)
            r = json.loads(report.read_text())
            r.update(kernel_environment=flags, ac_power_check=power)
            report.write_text(json.dumps(r, indent=2) + "\n")
            reports[group].append(r)
            print(drafter, arm, r["decode_tokens_per_second"], r["ssd_ranked_profile"], flush=True)
        summary = compare(reports["control"], reports["candidate"], memory_fit)
        Path(f"{prefix}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path.home() / "kv-cache-validation")
    p.add_argument("--drafters", choices=("dflash2", "dspark"), nargs="+", default=["dflash2", "dspark"])
    p.add_argument("--memory-fit", action="store_true")
    p.add_argument("--adaptive-stream", action="store_true")
    a = p.parse_args()
    run(a.build_dir, a.output_dir, a.drafters, a.memory_fit, a.adaptive_stream)
