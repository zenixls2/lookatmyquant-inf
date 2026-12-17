"""Build owned checkpoint target and optional CPU validation (never submits GPU work)."""
import argparse
import os
from pathlib import Path
import subprocess
import shutil
import json
from native_build_config import compiler_flags, configuration

from build_native_layer_checkpoint import build as build_model, DEFAULT_CHECKPOINT, ROOT
from native_dspark_build import build as build_dspark


def build(directory, upstream, http=False):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "native_kernel_config.json", directory / "native_kernel_config.json")
    shutil.copyfile(ROOT / "native_runtime_config.json", directory / "native_runtime_config.json")
    (directory / "native_build_features.json").write_text(json.dumps(configuration(), indent=2) + "\n")
    model, _ = build_model(directory, upstream)
    prefix = Path(os.environ.get("LIBARCHIVE_PREFIX", "/opt/homebrew/opt/libarchive"))
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "json-c"], text=True).split()
    common = ["clang", "-I", str(ROOT), *compiler_flags(), "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DTENSOR_LIBRARY",
              "-I" + str(prefix / "include")]
    link = ["-L" + str(prefix / "lib"), "-Wl,-rpath," + str(prefix / "lib"), "-larchive", *flags]
    library = directory / "libnative_target_checkpoint.dylib"
    sources = ("native_target_checkpoint.m", "native_target_checkpoint_plan.c",
               "native_target_metal.m", "native_target_roots_metal.m", "native_acceptance.m")
    framework = ["-framework", "Foundation", "-framework", "Metal"]
    subprocess.run([*common, "-dynamiclib", "-fobjc-arc", "-fobjc-arc-exceptions",
                    *[str(ROOT / name) for name in sources], str(model), *link,
                    *framework, "-o", str(library)], check=True)
    cpu = directory / "target-checkpoint-cpu"
    host = ("native_target_checkpoint_plan.c", "tests/inkling/test_native_target_checkpoint.c",
            "embed_init.c", "head_init.c", "embed_forward.c", "head_forward.c",
            "tensor_init.c", "tensor_bytes.c", "tensor_numeric.c", "tensor_store.c",
            "extract_npy.c", "checkpoint_json.c")
    subprocess.run([*common, *[str(ROOT / name) for name in host], *link,
                    "-o", str(cpu)], check=True)
    fixture = directory / "target-checkpoint-metal"
    subprocess.run([*common, "-fobjc-arc", str(ROOT / "tests/inkling/test_native_target_checkpoint_metal.m"),
                    str(library), str(model), *framework, *flags, "-o", str(fixture)], check=True)
    dspark, _ = build_dspark(directory)
    subprocess.run([*common, "-DACCELERATE_NEW_LAPACK", "-DDFLASH2_METAL", "-fobjc-arc", str(ROOT / "tools/benchmarks/bench_native_target_checkpoint.m"),
                    str(ROOT / "native_dflash2.c"), str(ROOT / "native_dflash2_metal.m"), str(ROOT / "native_dflash2_quant.c"), str(ROOT / "native_norm_reference.c"), str(ROOT / "native_draft_worker.c"),
                    str(library), str(model), str(dspark), *framework, "-framework", "Accelerate", *flags,
                    "-o", str(directory / "bench-native-target-checkpoint")], check=True)
    if http:
        tokenizer = directory / "tokenizer"
        subprocess.run(["cargo", "build", "--release", "--locked",
                        "--manifest-path", str(ROOT / "native_tokenizer/Cargo.toml"),
                        "--target-dir", str(tokenizer)], check=True)
        subprocess.run([*common, "-fobjc-arc", "-DNATIVE_HTTP_OWNED_TARGET",
                        *[str(ROOT / name) for name in ("native_http_server.m", "native_owned_http_backend.m",
                                                       "native_generation.c", "sampling.c")],
                        str(library), str(model), str(tokenizer / "release/libkv_native_tokenizer.a"),
                        *framework, *flags,
                        "-o", str(directory / "native-owned-http")], check=True)
    subprocess.run([*common, "-DACCELERATE_NEW_LAPACK", "-DDFLASH2_METAL", "-fobjc-arc", "-dynamiclib",
                    *[str(ROOT / name) for name in ("native_dflash2.c", "native_dflash2_metal.m",
                       "native_dflash2_quant.c", "native_norm_reference.c", "tensor_store.c",
                       "tensor_numeric.c", "checkpoint_json.c", "extract_npy.c")],
                    *link, *framework, "-framework", "Accelerate",
                    "-o", str(directory / "libnative_dflash2.dylib")], check=True)
    for name in ("native_acceptance", "native_decoder_metal", "native_attention_prep_metal",
                 "native_ssd_attention_metal", "native_ssd_stream_metal", "native_kv_metal", "native_conv_metal", "native_dflash2_metal"):
        air = directory / (name + ".air")
        subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-fno-fast-math", "-c",
                        str(ROOT / (name + ".metal")), "-o", str(air)], check=True)
        extra = [str(directory / "native_ssd_attention_metal.air")] if name == "native_kv_metal" else []
        subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(air), *extra,
                        "-o", str(directory / (name + ".metallib"))], check=True)
    return library, cpu, fixture


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path.home() / "src/lookatmyquant")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--http", action="store_true", help="also build the no-MLX HTTP/chat server")
    parser.add_argument("--build-config", type=Path, help="compile-time features JSON (disable_debug defaults true)")
    args = parser.parse_args()
    if args.build_config:
        os.environ["NATIVE_BUILD_CONFIG"] = str(args.build_config.expanduser().resolve())
    _, cpu, _ = build(args.output.resolve(), args.upstream, http=args.http)
    if args.cpu:
        subprocess.run([str(cpu), str(args.checkpoint.expanduser())], check=True)
