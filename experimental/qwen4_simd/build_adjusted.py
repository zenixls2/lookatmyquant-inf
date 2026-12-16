"""Build the optional probability-adjusted four-row decoder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory
import build_tiles as tiles

PATCHES = ('calibrate_host.patch', 'calibrate_metal.patch')


def inputs():
    return {**tiles.inputs(), **{p: digest(HERE/p) for p in ('build_adjusted.py', *PATCHES)}}


def apply(src, patch):
    subprocess.run(['git', 'apply', '--no-index', '--whitespace=error', HERE/patch],
                   cwd=src, check=True)


def sources(src):
    tiles.sources(src, 'tiles')
    for patch in PATCHES:
        apply(src, patch)
    return inventory(src)


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    recipe = inputs()
    rev = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    bundle = out/'adjusted'
    shaders = bundle/'shaders'
    with tempfile.TemporaryDirectory() as tmp, (out/'adjusted.log').open('x') as log:
        src = Path(tmp)/'src'
        src.mkdir()
        before = sources(src)
        def run(args):
            subprocess.run(args, cwd=src, stdout=log, stderr=subprocess.STDOUT, check=True)
        run([sys.executable, '-I', '-B', '-c',
             "import runpy,sys; sys.path.insert(0,'.'); "
             "runpy.run_path('build_qwen4_native.py',run_name='__main__')",
             '--model', model, '--upstream', upstream, '--out', bundle])
        # The routed projection sources only exist after export.
        tiles.bulk.staged.stage(shaders, Path(tmp), log)
        apply(shaders, 'tiles.patch')
        for kernel in tiles.KERNELS:
            shader = shaders/(kernel+'.metal')
            obj = Path(tmp)/(kernel+'.air')
            run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math', '-c', shader, '-o', obj])
            run(['xcrun', 'metallib', obj, '-o', shader.with_suffix('.metallib')])
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Build inputs changed')
    files = inventory(bundle)
    if (not {'native_qwen4', 'libqwen4_native.dylib', 'shaders/qwen4_vocab.metallib'} <= files.keys()
            or files.get('shaders/qwen4_vocab.metal') != before['qwen4_vocab.metal']):
        raise ValueError('Incomplete adjusted decoder')
    variant = dict(sources=before, files=files)
    report = dict(revision=rev, inputs=recipe, model=str(model), variants={'adjusted': variant})
    with (out/'build.json').open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print('Built', bundle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--upstream', type=Path, default=Path.home()/'qwen4-upstream-review')
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True))
