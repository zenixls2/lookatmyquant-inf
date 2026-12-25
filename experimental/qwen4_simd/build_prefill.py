"""Build the calibrated decoder with expert reads overlapped during prefill."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory
import build_adjusted as adjusted
from build_adjusted import tiles, apply


def inputs():
    return {**adjusted.inputs(), **{p: digest(HERE/p) for p in ('build_prefill.py','overlap.patch')}}


def sources(src):
    base = adjusted.sources(src)
    apply(src, 'overlap.patch')
    changed = inventory(src)
    if (base.keys() != changed.keys() or
            {p for p in base if base[p] != changed[p]} != {'native_qwen4_decode.m'}):
        raise ValueError('Expected a host-only prefill patch')
    return changed


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    recipe = inputs()
    rev = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    bundle = out/'overlap'
    shaders = bundle/'shaders'
    with tempfile.TemporaryDirectory() as tmp, (out/'overlap.log').open('x') as log:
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
        raise ValueError('Incomplete overlap decoder')
    variant = dict(sources=before, files=files)
    report = dict(revision=rev, inputs=recipe, model=str(model), variants={'overlap': variant})
    with (out/'build.json').open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print('Built', bundle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    from build_port import DEFAULT_UPSTREAM
    parser.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True))
