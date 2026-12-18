"""Randomly initialize, train and pack one native predictor from a frozen target."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from repack_originals import obtain, HERE
from pack import digest
from verify import verify


def run(*cmd):
    subprocess.run(
        [sys.executable, "-B", HERE / cmd[0], *map(str, cmd[1:])], check=True
    )


def create(args):
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    kind = args.kind
    is_mtp = kind == "mtp"
    family = "qwen4" if is_mtp else "inkling"
    cache = work / "metadata"
    model = work / kind
    pack = work / (kind + "-lamq")
    if model.exists() or pack.exists():
        raise FileExistsError("Choose a fresh workspace for a new training run")
    tables = obtain(cache, "mtp" if is_mtp else "tables", args.offline)
    lut = tables / "luts.safetensors"
    options = []
    if not is_mtp:
        config = obtain(cache, kind, args.offline, config_only=True) / "config.json"
        options = ["--config", config]
    traces = []
    manifest = digest(args.target / "manifest.json")
    for text in [*args.text, *args.validation]:
        trace = work / f"{family}-{manifest}-{digest(text)}-{args.length}.npz"
        if not trace.exists():
            run(
                "capture.py",
                family,
                args.runtime,
                args.target,
                text,
                trace,
                "--length",
                args.length,
            )
        import numpy as np

        with np.load(trace, allow_pickle=False) as data:
            if (
                str(data["target_manifest"]) != manifest
                or str(data["text_sha"]) != digest(text)
                or str(data["target_config"]) != digest(args.target / "config.json")
            ):
                raise ValueError("Mismatched teacher cache")
        if not json.loads(Path(str(trace) + ".guard.json").read_text())["completed"]:
            raise ValueError("Incomplete teacher capture")
        traces.append(trace)
    if args.validation:
        traces = traces[: len(args.text)] + [
            item for path in traces[len(args.text) :] for item in ("--validation", path)
        ]
        options.extend(["--validate-every", args.validate_every])
    run(
        "train.py",
        kind,
        model,
        *traces,
        "--steps",
        args.steps,
        "--seed",
        args.seed,
        "--lr",
        args.lr,
        "--width",
        args.width,
        *options,
    )
    if not json.loads((model / "guard.json").read_text())["completed"]:
        raise ValueError("Incomplete training")
    original = model / ("model.safetensors" if kind == "dflash2" else "mtp.safetensors")
    if (
        digest(original)
        != json.loads((model / "training.json").read_text())["checkpoint_sha256"]
    ):
        raise ValueError("Training checksum mismatch")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / "pack"
        run(
            "pack.py",
            kind,
            original if is_mtp else model,
            stage,
            "--refine",
            "--tables",
            tables if is_mtp else lut,
            *([] if is_mtp else ["--bits", args.bits]),
        )
        verify(original, stage, lut)
        stage.rename(pack)
    print("Trained", model, "and verified", pack)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["mtp", "dspark", "dflash2"])
    ap.add_argument("work", type=Path)
    ap.add_argument(
        "text", type=Path, nargs="+", help="UTF-8 training windows, one per file"
    )
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="LookAtMyQuant repository containing runtime_mlx",
    )
    ap.add_argument("--length", type=int, default=64)
    ap.add_argument(
        "--validation",
        action="append",
        type=Path,
        default=[],
        help="Held-out text for checkpoint selection. Repeat for multiple files.",
    )
    ap.add_argument("--validate-every", type=int, default=10)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=4, help="MTP training chunk length")
    ap.add_argument(
        "--bits", type=int, choices=[4, 5, 6, 8], default=8, help="Inkling precision"
    )
    ap.add_argument(
        "--offline", action="store_true", help="Require cached configs and LUTs"
    )
    args = ap.parse_args()
    if (
        args.steps < 1
        or args.validate_every < 1
        or not 10 <= args.length <= 256
        or not 0 < args.lr <= 1
        or not 1 <= args.width <= 32
    ):
        ap.error("Invalid training settings")
    create(args)
