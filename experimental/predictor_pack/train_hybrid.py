"""Train the near-token MTP first, then freeze its packed weights for diffusion."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from prefix_data import PIN, MTP_FILES, digest

HERE = Path(__file__).resolve().parent


def stage(source, tokenizer_path, out, length):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    manifest = source / "splits.json"
    pin = json.loads(manifest.read_text()) if manifest.exists() else None
    if pin and pin["tokenizer"] != digest(tokenizer_path):
        raise ValueError("Split tokenizer changed")
    used = set()
    files = {}
    samples = {"train": [], "valid": []}
    for split in ("train", "valid", "test"):
        path = source / (split + ".jsonl")
        copy = out / path.name
        copy.write_bytes(path.read_bytes())
        files[path.name] = digest(copy)
        if pin is not None and files[path.name] != pin["files"][path.name]:
            raise ValueError("Split changed: " + split)
        rows = [
            json.loads(line) for line in copy.read_text().splitlines() if line.strip()
        ]
        if not rows:
            raise ValueError("Empty split: " + split)
        for i, row in enumerate(rows):
            text = row["prompt"]
            ids = tok.encode(text, add_special_tokens=False).ids
            if len(ids) < (2 if split == "test" else 10):
                raise ValueError(f"Short {split} prompt {i}")
            keys = {tuple(ids[:n]) for n in (length, 128)}
            if "document_sha256" in row:
                keys.add(row["document_sha256"])
            if keys & used:
                raise ValueError(f"Repeated document or token window at {split} {i}")
            used.update(keys)
            if split in samples:
                dest = out / f"{split}-{i:06d}.txt"
                dest.write_text(text, encoding="utf8")
                samples[split].append(dest)
    return files, samples


def run(a):
    work = a.work.resolve()
    target = a.target.resolve()
    runtime = a.runtime.resolve()
    work.mkdir()
    inputs = work / "inputs"
    inputs.mkdir()
    tokenizer = target / "tokenizer.json"
    files, samples = stage(a.splits, tokenizer, inputs, a.length)
    base = work / "base"
    pack = base / "mtp-lamq"
    hybrid = work / "hybrid"
    command = [
        sys.executable,
        "-B",
        HERE / "create.py",
        "mtp",
        base,
        *samples["train"],
        "--runtime",
        runtime,
        "--target",
        target,
        "--length",
        a.length,
        "--steps",
        a.mtp_steps,
        "--seed",
        a.seed,
        "--validate-every",
        a.every,
        "--lr",
        a.mtp_lr,
        "--width",
        4,
    ]
    for path in samples["valid"]:
        command.extend(["--validation", path])
    settings = dict(
        PYTHON=sys.executable,
        RUNTIME=runtime,
        QWEN=target,
        MTP=pack,
        WORK=hybrid,
        TRAIN=inputs / "train.jsonl",
        VALID=inputs / "valid.jsonl",
        TEST=inputs / "test.jsonl",
        NEAR=a.near,
        SLOTS=4 - a.near,
        SEED=a.seed,
        STEPS=a.steps,
        EVERY=a.every,
        TOKENS=a.tokens,
        BITS=6,
        DENOISE=2,
        WIDTH=128,
        DEPTH=2,
        LR=0.001,
        BATCH=2,
        REPEAT=1,
        CAPTURE_FROM="",
        RESIDUAL=0,
    )
    command = list(map(str, command))
    env = {k: str(v) for k, v in settings.items()}
    recipe = dict(
        runtime=PIN,
        tokenizer=digest(tokenizer),
        inputs=files,
        target_manifest=digest(target / "manifest.json"),
        mtp=command,
        diffusion=env,
        python=sys.version,
        sources={
            p.name: digest(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in (".py", ".sh", ".cpp", ".txt")
        },
    )
    (work / "recipe.json").write_text(json.dumps(recipe, indent=2, sort_keys=True))
    if a.prepare_only:
        print("Prepared inputs and recipe in", work)
        return
    from prefix_data import runtime as check_runtime

    check_runtime(runtime)
    subprocess.run(command, check=True)
    pins = {name: digest(pack / name) for name in MTP_FILES}
    subprocess.run(
        ["/bin/bash", HERE / "train_prefix.sh"], check=True, env={**os.environ, **env}
    )
    checkpoint = hybrid / "checkpoint"
    if any(digest(checkpoint / "mtp" / name) != sha for name, sha in pins.items()):
        raise ValueError("Hybrid does not contain the trained MTP")
    outputs = [
        "recipe.json",
        "base/mtp/training.json",
        "hybrid/checkpoint/bundle.json",
        "hybrid/test.json",
    ]
    (work / "results.json").write_text(
        json.dumps({name: digest(work / name) for name in outputs}, indent=2)
    )
    print("Verified hybrid", checkpoint)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "target", "work", "splits"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--near", type=int, choices=(1, 2), default=2)
    p.add_argument("--tokens", type=int, default=14)
    p.add_argument("--mtp-steps", type=int, default=100)
    p.add_argument("--mtp-lr", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--every", type=int, default=6)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if not (
        10 <= args.length <= 128
        and 6 <= args.tokens <= 128
        and min(args.steps, args.every, args.mtp_steps) > 0
        and 0 < args.mtp_lr <= 1
    ):
        p.error("Invalid window or schedule")
    run(args)
