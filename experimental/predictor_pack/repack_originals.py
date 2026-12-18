"""Fetch pinned predictor inputs and build verified LAMQ packs in an empty workspace."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

from fetch_mtp import fetch
from pack import digest
from verify import verify

HERE = Path(__file__).resolve().parent
REPOS = {
    "dspark": (
        "intuit/Inkling-2-Mini-dspark",
        "35d4bae4291d95dda9170c02b970c7d999baea06",
        {
            "config.json": "13fec9b9ceb59d2e9f9429e1157b3760efe1045f5b681b2cc6d1ff0577431016",
            "mtp.safetensors": "fe7eefe52aff44f17af89ff9fd995f9e3973d997203a465e9b81d9f185618f6f",
        },
    ),
    "dflash2": (
        "incoai/Inkling-2-Mini-DFlash2",
        "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
        {
            "config.json": "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
            "model.safetensors": "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
        },
    ),
    "tables": (
        "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
        "ce78139216fcda3969520ac059ec0f1364ce27b1",
        {
            "luts.safetensors": "5b8d2e822e8591983aa987b8727449f2824f452ccec63f72b72d153bc77996e1",
        },
    ),
    "mtp": (
        "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp",
        "7cf7f0d15112f5cad4490372b5d62bc2093420af",
        {
            "layer_00_meta.json": "8a156a7717da3a8dca288a53b2fc741b4e4bd7f021108e11db6343cb611e6408",
            "luts.safetensors": "30cf7a89e1ac2c15c87ceae5cdc54e39fb43dfe1e3d65416805b5b78241e0772",
        },
    ),
}
EXTRACT = "d68dc36bee95d4bb85f003722d552f8b55fc4c3e1f5e675b657971f62b33d718"


def obtain(cache, key, offline, *, config_only=False):
    repo, revision, files = REPOS[key]
    folder = cache / key
    folder.mkdir(parents=True, exist_ok=True)
    for name, sha in files.items():
        if config_only and name != "config.json":
            continue
        target = folder / name
        if not target.exists() and not offline:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            print("Downloading", repo, name, flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                f = Path(tmp) / name
                with urlopen(url, timeout=120) as response, f.open("xb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                if digest(f) != sha:
                    raise ValueError(f"Download checksum mismatch for {target}")
                f.rename(target)
        if not target.is_file() or digest(target) != sha:
            raise ValueError(f"Missing or invalid cached file {target}")
    return folder


def create(work, kind, bits, offline):
    cache = work / "inputs"
    source = obtain(cache, kind, offline)
    if kind == "mtp":
        tables = source
        original = source / "mtp.safetensors"
        if not original.exists() and not offline:
            fetch(original)
        if digest(original) != EXTRACT:
            raise ValueError("Invalid original MTP")
        source = original
        lut = tables / "luts.safetensors"
    else:
        tables = lut = obtain(cache, "tables", offline) / "luts.safetensors"
        original = source / (
            "mtp.safetensors" if kind == "dspark" else "model.safetensors"
        )
    dest = work / (kind if kind == "mtp" else f"{kind}-lm{bits}")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp) / "pack"
            cmd = [
                sys.executable,
                "-B",
                HERE / "pack.py",
                kind,
                source,
                stage,
                "--tables",
                tables,
                "--refine",
            ]
            if kind != "mtp":
                cmd.extend(["--bits", str(bits)])
            subprocess.run(cmd, check=True)
            verify(original, stage, lut)
            stage.rename(dest)
    else:
        verify(original, dest, lut)
    print("Verified", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--kind", choices=["all", "mtp", "dspark", "dflash2"], default="all"
    )
    parser.add_argument(
        "--bits", type=int, choices=[4, 5, 6, 8], default=8, help="Inkling precision"
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for name in ["dspark", "dflash2", "mtp"] if args.kind == "all" else [args.kind]:
        create(args.work, name, args.bits, args.offline)
