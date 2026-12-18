"""Assemble a portable experimental checkpoint without modifying the source MTP."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from prefix_data import MTP_FILES, digest
from prefix_pack import FORMAT


def copy_weight(source, dest):
    """Copy into the fresh bundle, sharing disk blocks on APFS when possible."""
    if sys.platform == "darwin" and source.stat().st_size >= 1024 * 1024:
        # macOS cp falls back to an ordinary copy across volumes.
        subprocess.run(
            ["/bin/cp", "-c", source.resolve(strict=True), dest.absolute()], check=True
        )
    else:
        shutil.copyfile(source, dest)


def bundle(mtp, run, out, repeat=None):
    src = run / "packed"
    ext = json.loads((src / "manifest.json").read_text())
    if (
        ext["format"] != FORMAT
        or digest(src / "extension.safetensors") != ext["sha256"]
    ):
        raise ValueError("Incompatible or damaged extension")
    if json.loads((mtp / "manifest.json").read_text())["format"] != "qwen4-mtp-1":
        raise ValueError("Expected native Qwen4 MTP")
    if repeat:
        for file in (
            "packed/extension.safetensors",
            "packed/manifest.json",
            "training.json",
        ):
            if digest(run / file) != digest(repeat / file):
                raise ValueError("Reproducibility mismatch in " + file)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "checkpoint"
        (root / "mtp").mkdir(parents=True)
        (root / "diffusion").mkdir()
        for name in MTP_FILES:
            dest = root / "mtp" / name
            copy_weight(mtp / name, dest)
            if digest(dest) != ext["identity"]["mtp"][name]:
                raise ValueError("Wrong MTP " + name)
        for name in ("extension.safetensors", "manifest.json"):
            shutil.copyfile(src / name, root / "diffusion" / name)
        shutil.copyfile(run / "training.json", root / "training.json")
        files = {
            str(p.relative_to(root)): digest(p)
            for p in sorted(root.glob("**/*"))
            if p.is_file()
        }
        if files["diffusion/extension.safetensors"] != ext["sha256"]:
            raise ValueError("Copy mismatch")
        meta = dict(
            format=FORMAT,
            files=files,
            first_tokens=ext["config"].get("near", 1),
            suffix_tokens=ext["config"]["slots"],
            verifier="qwen4-greedy",
            base_trainable=False,
        )
        (root / "bundle.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
        root.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("mtp", "run", "out", "repeat"):
        p.add_argument("--" + n, type=Path, required=n != "repeat")
    args = p.parse_args()
    bundle(args.mtp, args.run, args.out, args.repeat)
