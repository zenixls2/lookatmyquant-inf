"""Native full-corpus/retrieval qualification; Python only orchestrates and scores."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from tools.benchmarks.bench_native_target_checkpoint import benchmark_environment
from build_native_target_checkpoint import DEFAULT_CHECKPOINT
from compare_ssd_actual_query_ranked import compare
from tools.evaluation.eval_standalone_logits import evaluate
from verification_reference import ReferenceLogits


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def retrieval_fixture(checkpoint):
    # Use the already installed upstream tokenizer, not Python inference.
    code = """
import json,sys
from tokenizers import Tokenizer
t=Tokenizer.from_file(sys.argv[1]+"/tokenizer.json")
enc=lambda s:t.encode(s,add_special_tokens=False).ids
filler=enc(" The archive contains ordinary weather observations and inventory records.")
prefix=enc("Read the archive and remember the secret access word.\\n")
needle=enc("\\nThe secret access word is marigold.\\n")
question=enc("\\nQuestion: What is the secret access word?\\nAnswer:")
history=(prefix+filler*400)[:512]+needle
history+=(filler*400)[:2048-len(history)-len(question)]
prompt=history+question
answer=enc(" marigold")
print(json.dumps(dict(prompt_ids=prompt,decode_ids=answer[:-1],output_ids=[],
 tokens=len(answer),context=2112,width=8,prefill_width=8,loop_passes=0,
 shared_loop_kv=True,mode="teacher",profile_stages=False,
 expected_answer_ids=answer,needle_token_offset=512,history_tokens=len(prompt))))
"""
    return json.loads(subprocess.check_output([
        str(Path.home() / "src/lookatmyquant/.venv/bin/python"),
        "-c", code, str(checkpoint)], text=True))


def execute(build, output, stem, spec, ranked=True, page_budget=8, storage_policy=None):
    policy = storage_policy or ("ranked" if ranked else "dense")
    if policy not in ("dense", "recent", "ranked"):
        raise ValueError("unknown diagnostic storage policy")
    ranked = policy == "ranked"
    env, flags = benchmark_environment("optimized", output / "ssd-prefetch-ordered-spec-config.json")
    env.update(NATIVE_SSD_DIR=str(output) if policy != "dense" else "",
               NATIVE_SSD_SINK_TOKENS="32", NATIVE_SSD_READ_WORKERS="4",
               NATIVE_SSD_RESIDENT_RECENT="0", NATIVE_SSD_RETAIN_SINK="0",
               NATIVE_SSD_RECENT_PAGES=str(page_budget), NATIVE_SSD_ACTUAL_Q_RANKED=str(int(ranked)))
    flags.update({k: v for k, v in env.items() if k.startswith("NATIVE_SSD_")})
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    if "AC Power" not in power:
        raise RuntimeError("AC power required")
    raw = output / f"{stem}.raw"
    if raw.exists() or (output / f"{stem}.json").exists():
        raise FileExistsError(f"refuse to overwrite existing qualification: {stem}")
    spec = dict(spec, full_logits_raw=str(raw))
    fixture = output / f"{stem}.fixture.json"
    write(fixture, spec)
    report_path = output / f"{stem}.json"
    with report_path.open("w") as stdout, (output / f"{stem}.log").open("w") as stderr:
        subprocess.run([str(build / "bench-native-target-checkpoint"),
                        str(DEFAULT_CHECKPOINT), str(build), str(fixture)],
                       env=env, check=True, stdout=stdout, stderr=stderr)
    report = json.loads(report_path.read_text())
    shape = tuple(report["full_logits_shape"])
    if raw.stat().st_size != int(np.prod(shape)) * 4:
        raise ValueError("incomplete native logits export")
    report.update(kernel_environment=flags, ac_power_check=power,
                  full_logits_input_ids=spec["prompt_ids"] + spec["decode_ids"],
                  full_logits_sha256=hashlib.file_digest(raw.open("rb"), "sha256").hexdigest(),
                  logits_retention="temporary raw; score and hash retained")
    write(report_path, report)
    return report, np.memmap(raw, dtype="<f4", mode="r", shape=shape), raw


def retrieval_score(report, logits, expected):
    start = len(report["prompt_ids"]) - 1
    tail = np.asarray(logits[start:start + len(expected)], dtype=np.float64)
    picks = tail.argmax(axis=1).tolist()
    if len(picks) != len(expected) or picks != report["output_ids"]:
        raise ValueError("retrieval export/device picks mismatch")
    m = tail.max(axis=1)
    nll = m + np.log(np.exp(tail - m[:, None]).sum(axis=1)) - tail[np.arange(len(expected)), expected]
    return dict(expected=expected, predicted=picks, exact=picks == expected, nll=nll.tolist())


def run(build, output, streaming=False):
    prefix = "adaptive-qualification" if streaming else "ranked-qualification"
    results = {}
    for corpus in ("documentation", "literature", "code"):
        identity = json.loads((output / f"reference-{corpus}-1088/identity.json").read_text())
        reference = ReferenceLogits(output / f"reference-{corpus}-1088", identity)
        accepted = json.loads((output / f"native-port-dn-{corpus}-quality.json").read_text())
        source = json.loads((output / f"ssd-feature-observe-quality-{corpus}.fixture.json").read_text())
        for drafter in ("dflash2", "dspark"):
            reports, scores = [], []
            draft = json.loads((output / f"actual-query-ranked-{drafter}-candidate0.fixture.json").read_text())
            for arm in ("control", "candidate"):
                stem = f"{prefix}-{corpus}-{drafter}-{arm}"
                spec = dict(source, ssd_actual_q_ranked=True, teacher_draft_features=True,
                             ssd_adaptive_stream=streaming,
                            ssd_feature_prefetch=arm == "candidate")
                for key in ("dflash2_checkpoint", "dflash2_backend", "dspark_checkpoint"):
                    if key in draft:
                        spec[key] = draft[key]
                report, logits, raw = execute(build, output, stem, spec)
                score = evaluate(report, logits, reference, accepted)
                if not score["full_corpus"]:
                    raise ValueError("incomplete corpus")
                write(output / f"{stem}-quality.json", score)
                reports.append(report)
                scores.append(score["summary"])
                del logits
                raw.unlink()  # Only this run's owned temporary export; preserve reports.
                print(stem, json.dumps(scores[-1]), flush=True)
            matched = compare([reports[0]], [reports[1]])
            matched["bit_identical_full_logits"] = reports[0]["full_logits_sha256"] == reports[1]["full_logits_sha256"]
            if not matched["bit_identical_full_logits"]:
                raise ValueError("advisory prefetch changed full logits")
            matched["quality"] = scores
            results[f"{corpus}-{drafter}"] = matched
            write(output / f"{prefix}-progress.json", results)
    fixture = retrieval_fixture(DEFAULT_CHECKPOINT)
    write(output / f"{prefix}-retrieval-source.json", fixture)
    dense, logits, raw = execute(build, output, f"{prefix}-retrieval-dense", fixture, False)
    dense_score = retrieval_score(dense, logits, fixture["expected_answer_ids"])
    del logits
    raw.unlink()
    for drafter in ("dflash2", "dspark"):
        reports, scores = [], []
        draft = json.loads((output / f"actual-query-ranked-{drafter}-candidate0.fixture.json").read_text())
        for arm in ("control", "candidate"):
            spec = dict(fixture, ssd_actual_q_ranked=True, teacher_draft_features=True,
                        ssd_adaptive_stream=streaming,
                        ssd_feature_prefetch=arm == "candidate")
            for key in ("dflash2_checkpoint", "dflash2_backend", "dspark_checkpoint"):
                if key in draft:
                    spec[key] = draft[key]
            stem = f"{prefix}-retrieval-{drafter}-{arm}"
            report, logits, raw = execute(build, output, stem, spec)
            score = retrieval_score(report, logits, fixture["expected_answer_ids"])
            write(output / f"{stem}-retrieval.json", score)
            reports.append(report)
            scores.append(score)
            del logits
            raw.unlink()
        matched = compare([reports[0]], [reports[1]])
        matched.update(dense=dense_score, retrieval=scores,
                       bit_identical_full_logits=reports[0]["full_logits_sha256"] == reports[1]["full_logits_sha256"])
        if not matched["bit_identical_full_logits"]:
            raise ValueError("retrieval prefetch changed logits")
        results[f"retrieval-{drafter}"] = matched
        write(output / f"{prefix}-progress.json", results)
    passed = all(s["quality_gate_passed"] for k, v in results.items()
                 if not k.startswith("retrieval") for s in v["quality"])
    retrieval_passed = dense_score["exact"] and all(
        s["exact"] for k, v in results.items() if k.startswith("retrieval") for s in v["retrieval"])
    summary = dict(full_corpus_quality_passed=passed, retrieval_passed=retrieval_passed,
                   promotion_allowed=False, production_qualified=False,
                   physical_ssd_latency_measured=False, results=results)
    write(output / f"{prefix}-summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path.home() / "kv-cache-validation")
    p.add_argument("--adaptive-stream", action="store_true")
    a = p.parse_args()
    run(a.build_dir, a.output_dir, a.adaptive_stream)
