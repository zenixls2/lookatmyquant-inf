"""Compare native tiled and scalar PLE projections on the same Apple GPU."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import build_mtp_adaptive as build
import run_mtp_adaptive as runner


def check(export, report):
    model, bundle = build.check(export)
    if json.loads((export/'build.json').read_bytes()).get('ple_tiles') is not True:
        raise ValueError('Expected an adaptive --tile-ple export')
    lib = bundle/build.packed.LIB
    shader = bundle/'shaders/qwen4_ple_project.metal'
    test = build.ADAPTIVE/'ple/test_projection.m'
    with TemporaryDirectory() as folder:
        work = Path(folder)
        (work/lib.name).symlink_to(lib)
        exe = work/'ple_exact'
        subprocess.run(['xcrun', 'clang', '-O3', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                        '-I', build.HERE.parent.parent, test, lib,
                        '-framework', 'Metal', '-framework', 'Foundation', '-o', exe],
                       check=True)
        runner.base.guard.supervise([exe, model, shader], report)
    build.check(export)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True, help='Fresh guard report path')
    args = parser.parse_args()
    check(args.build.resolve(strict=True), args.report.resolve())
