"""Audit a completed prefix recipe without loading model weights onto the GPU."""

import argparse
import json
from pathlib import Path

from pack import digest
from prefix_pack import FORMAT


def read(path):
    return json.loads(path.read_bytes())


def check(root):
    checkpoint = root / "checkpoint"
    bundle = read(checkpoint / "bundle.json")
    if bundle["format"] != FORMAT:
        raise ValueError("Unexpected checkpoint format")
    files = {
        str(p.relative_to(checkpoint)): digest(p)
        for p in checkpoint.rglob("*")
        if p.is_file() and p != checkpoint / "bundle.json"
    }
    if files != bundle["files"]:
        raise ValueError("File inventory or payload hash mismatch")
    meta = read(checkpoint / "diffusion/manifest.json")
    training = read(checkpoint / "training.json")
    traces = root / "traces/traces.json"
    if (
        training["trace_sha"] != digest(traces)
        or read(traces)["identity"] != meta["identity"]
    ):
        raise ValueError("Trace identity mismatch")
    for name, expected in read(traces)["files"].items():
        path = traces.parent / name
        if path.parent != traces.parent or digest(path) != expected:
            raise ValueError("Changed trace")
    if any(files["mtp/" + k] != v for k, v in meta["identity"]["mtp"].items()):
        raise ValueError("Different near-term predictor")
    if (
        files["diffusion/extension.safetensors"] != meta["sha256"]
        or training["config"] != meta["config"]
    ):
        raise ValueError("Incorrect extension or training configuration")
    test = read(root / "test.json")
    if test["model"] != files["diffusion/manifest.json"]:
        raise ValueError("Different tested model")
    repeat = (root / "repeat").exists()
    for name in ("traces", "run", "test.json") + (("repeat",) if repeat else ()):
        if not read(root / (name + ".guard.json"))["completed"]:
            raise ValueError("Incomplete guarded run")
    for name in ["run"] + (["repeat"] if repeat else []):
        for src, dest in [
            ("training.json", "training.json"),
            ("packed/manifest.json", "diffusion/manifest.json"),
            ("packed/extension.safetensors", "diffusion/extension.safetensors"),
        ]:
            if digest(root / name / src) != files[dest]:
                raise ValueError("Run mismatch " + name + "/" + src)
    summary = {}
    near = meta["config"].get("near", 1)
    if (
        near not in (1, 2)
        or near != bundle["first_tokens"]
        or near != read(traces).get("near", 1)
        or bundle["suffix_tokens"] != meta["config"]["slots"]
    ):
        raise ValueError("MTP and diffusion widths disagree")
    width = near + meta["config"]["slots"]
    for arm in ("mtp", "hybrid"):
        total = 0
        hits = [0] * width
        for item in test["results"]:
            row = item[arm]
            n = row["windows"]
            values = row["prefix"]
            if (
                n != test["tokens"] - width - 1
                or len(values) != width
                or not all(
                    type(y) is int and 0 <= y <= x for x, y in zip([n] + values, values)
                )
            ):
                raise ValueError("Invalid prefix counts")
            if item["mtp"]["prefix"][:near] != item["hybrid"]["prefix"][:near]:
                raise ValueError("Unmatched MTP prefix")
            total += n
            hits = [x + y for x, y in zip(hits, values)]
        if not total:
            raise ValueError("No test windows")
        summary[arm] = dict(windows=total, hits=hits, mean=sum(hits) / total)
    return dict(
        repeated=repeat,
        sha256=meta["sha256"],
        best_step=training["best_step"],
        test=summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    print(json.dumps(check(parser.parse_args().work), indent=2))
