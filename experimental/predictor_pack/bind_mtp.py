"""Compile an isolated MTP worker pinned to a newly regenerated pack."""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

SIMD = Path(__file__).resolve().parents[1] / "qwen4_simd"
sys.path.insert(0, str(SIMD))
import build_mtp
from build_port import digest, inventory


def bind(src, weights, out, model):
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((weights / "manifest.json").read_bytes())
    if (manifest["format"], manifest["tier"], manifest["tensor_count"]) != ("qwen4-mtp-1", "rtr3", 31):
        raise ValueError("Expected a Qwen4 RTR3 companion")
    text = (src / "pack.hpp").read_text()
    pins = {}
    for file, size, count in [
        ("layer_00_packed.safetensors", 340378096, 39),
        ("luts.safetensors", 17544, 2),
        ("steering.safetensors", 33238744, 20),
    ]:
        path = weights / file
        checksum = digest(path)
        if (
            path.is_symlink()
            or path.stat().st_size != size
            or manifest["files"][file] != {"bytes": size, "sha256": checksum}
        ):
            raise ValueError("Wrong artifact " + file)
        pattern = re.escape(f'root+"/{file}",{size},"') + "[0-9a-f]{64}" + re.escape(f'",{count})')
        text, n = re.subn(pattern, f'root+"/{file}",{size},"{checksum}",{count})', text)
        if n != 1:
            raise ValueError("Unexpected C++ reader ABI")
        pins[file] = checksum
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        source = stage / "src"
        shutil.copytree(src, source)
        (source / "pack.hpp").write_text(text)
        before = build_mtp.MTP
        try:
            build_mtp.MTP = source
            with (stage / "build.log").open("w") as log:
                build_mtp.compile_worker(stage, model, log)
        except Exception:
            print((stage / "build.log").read_text()[-2000:], file=sys.stderr)
            raise
        finally:
            build_mtp.MTP = before
        meta = dict(weights=pins, stream=digest(stage / "stream"), sources=inventory(source))
        (stage / "worker.json").write_text(json.dumps(meta, sort_keys=True, indent=2))
        out.mkdir()
        for name in ("stream", "worker.json", "build.log", "src"):
            (stage / name).rename(out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SIMD / "mtp")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bind(a.source, a.weights, a.out, a.model)
