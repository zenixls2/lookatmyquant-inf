"""Build the optional per-layer C expert cache with an unmodified SIMD control."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from build_port import HERE, ROOT, DEFAULT_MODEL, digest, inventory, prepare

INPUTS = ('build_port.py', 'inputs.json', 'gather_record.patch', 'simd.patch',
          'build_cache.py', 'layer_cache.patch')


def sources(src, arm):
    prepare(src, True)
    if arm == 'layer_cache':
        subprocess.run(['git', 'apply', '--no-index', HERE/'layer_cache.patch'],
                       cwd=src, check=True)
    elif arm != 'control':
        raise ValueError('Unknown cache build')
    return inventory(src)


def build(out, model, upstream, pair):
    out.mkdir(mode=0o700, parents=True)
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'],
                                       text=True).strip()
    hashes = {name:digest(HERE/name) for name in INPUTS}
    result = dict(revision=revision, model=str(model), inputs=hashes, variants={})
    for arm in (['control', 'layer_cache'] if pair else ['layer_cache']):
        print('Building', arm, flush=True)
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)
            before = sources(src, arm)
            with (out/(arm+'.log')).open('x') as log:
                subprocess.run([sys.executable, '-I', '-B', '-c',
                                "import runpy,sys; sys.path.insert(0,'.'); "
                                "runpy.run_path('build_qwen4_native.py',run_name='__main__')",
                                '--model', model, '--upstream', upstream, '--out', out/arm],
                               cwd=src, stdout=log, stderr=subprocess.STDOUT, check=True)
            if before != inventory(src) or hashes != {k:digest(HERE/k) for k in INPUTS}:
                raise ValueError('Source changed during build')
            files = inventory(out/arm)
            if not {'native_qwen4','libqwen4_native.dylib'} <= files.keys():
                raise ValueError('Incomplete cache build')
            result['variants'][arm] = dict(sources=before, files=files)
    with (out/'build.json').open('x') as report:
        json.dump(result, report, indent=2, sort_keys=True)
    print('Built', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--upstream', type=Path, default=Path.home()/'qwen4-upstream-review')
    parser.add_argument('--pair', action='store_true', help='Also compile the SIMD control')
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True), args.pair)
