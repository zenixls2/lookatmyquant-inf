"""Opt-in offline Qwen4 standalone projection compiler."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experimental.qwen4_aot.plan import plan, FORMATS
import build_qwen4_native as native


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_plan(doc, shaders, upstream, stage):
    header = [
        "#include <Metal/Metal.h>",
        "id<MTLLibrary> q4_precompiled(id<MTLDevice>,const char *,unsigned,NSError **);",
    ]
    entries = [
        (src, 0, src.with_suffix(".metallib"))
        for src in sorted(shaders.glob("*.metal"))
        if src.stem.startswith(("attn_", "shared_"))
    ]
    for side, data in doc["projections"].items():
        columns, union = data["shape"][1], data["union"]
        prefix = "#define Q4_" + side.upper()
        header.extend(
            [
                f'{prefix}_HEADER @"// qwen4_project_v1 {columns} {union}\\n"',
                f"{prefix}_MASK {union}",
                f'{prefix}_KEYS {sum(1<<(m>>4) for m in data["masks"])}',
            ]
        )
        src = shaders / f"project_{side}.metal"
        for mask in data["masks"]:
            lib = src.with_suffix(".metallib")
            if mask != union:
                variant = shaders / f"route_{side}_{mask}.metal"
                fids = sorted(f for f in FORMATS.values() if mask & (1 << f))
                variant.write_text(native.project_source(upstream, columns, fids))
                air, lib = stage / "route.air", variant.with_suffix(".metallib")
                subprocess.run(
                    ["xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-c", variant, "-o", air],
                    check=True,
                )
                subprocess.run(["xcrun", "metallib", air, "-o", lib], check=True)
            entries.append((src, mask, lib))
    (stage / "aot.h").write_text("\n".join(header) + "\n")
    doc["kernels"] = []
    with (stage / "embedded.inc").open("w") as out:
        for i, (src, mask, lib) in enumerate(entries):
            out.write(
                f"static const unsigned char data{i}[]={{0x"
                + lib.read_bytes().hex(",", 1).replace(",", ",0x")
                + "};\n"
            )
            doc["kernels"].append(
                dict(
                    source=src.name,
                    source_sha256=digest(src),
                    mask=mask,
                    library=lib.name,
                    library_sha256=digest(lib),
                )
            )
        out.write("static const Entry entries[]={\n")
        for i, (src, mask, lib) in enumerate(entries):
            out.write(
                "{{0x"
                + bytes.fromhex(digest(src)).hex(",", 1).replace(",", ",0x")
                + "},"
                + f"{mask},data{i},sizeof(data{i})"
                + "},\n"
            )
        out.write("};\n")


def build(model, upstream, out):
    revision = native.pinned_revision(upstream)
    doc = plan(model)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        bundle = stage / "bundle"
        native.build(bundle, model, upstream, True)
        if plan(model) != doc:
            raise ValueError("Model metadata changed during compilation")
        compile_plan(doc, bundle / "shaders", upstream, stage)
        if native.pinned_revision(upstream) != revision:
            raise ValueError("Upstream changed during AOT export")
        doc["upstream_revision"] = revision
        units = []
        for path in sorted(ROOT.glob("native_qwen4_*.[mc]")):
            if path.name == "native_qwen4_main.m":
                continue
            if path.name in (
                "native_qwen4_shared_dense.m",
                "native_qwen4_moe_init.m",
                "native_qwen4_project.m",
            ):
                path = Path(shutil.copy(path, stage))
            units.append(path)
        subprocess.run(["git", "apply", "--no-index", HERE / "runtime.patch"], cwd=stage, check=True)
        lib = bundle / "libqwen4_native.dylib"
        flags = [
            "xcrun",
            "clang",
            "-O3",
            "-fobjc-arc",
            "-fblocks",
            "-DNATIVE_QWEN4_LM5_T1=1",
            "-DNATIVE_QWEN4_T1_REDUCE_TAIL=1",
            "-DNATIVE_QWEN4_PROFILE=0",
            "-DNATIVE_QWEN4_DIAGNOSTIC_DUMP=0",
            "-DNATIVE_QWEN4_STANDALONE=1",
            "-I",
            stage,
            "-I",
            ROOT,
        ]
        subprocess.run(
            [
                *flags,
                "-dynamiclib",
                "-install_name",
                "@loader_path/" + lib.name,
                *units,
                HERE / "library.m",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-o",
                lib,
            ],
            check=True,
        )
        subprocess.run(
            [
                *flags,
                ROOT / "native_qwen4_main.m",
                lib,
                "-framework",
                "Foundation",
                "-o",
                bundle / "native_qwen4",
            ],
            check=True,
        )
        doc["binary_sha256"] = digest(lib)
        (bundle / "plan.json").write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
        bundle.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=native.DEFAULT_UPSTREAM)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.model.resolve(), args.upstream.resolve(), args.out.resolve())
