"""Export the calibrated decoder with streamed CPU-token embedding rows."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory
import build_prefill as prefill


def inputs():
    names = ('build_streamed_embed.py', 'row.patch', 'q4_embed_row.h')
    return {**prefill.inputs(), **{name: digest(HERE/name) for name in names}}


def sources(src):
    parent = prefill.sources(src)
    prefill.apply(src, 'row.patch')
    shutil.copyfile(HERE/'q4_embed_row.h', src/'q4_embed_row.h')
    result = inventory(src)
    changed = {'native_qwen4_embed.h', 'native_qwen4_embed.m', 'native_qwen4_model.m',
               'q4_embed_row.h', 'qwen4_embed.metal'}
    if parent.keys()-result.keys() or {k for k in result if result[k]!=parent.get(k)}!=changed:
        raise ValueError('Unexpected embedding sources')
    return result


def export(src, work, model, upstream, bundle, log):
    def run(*args):
        subprocess.run(args, cwd=src, stdout=log, stderr=subprocess.STDOUT, check=True)

    run(sys.executable, '-I', '-B', '-c',
        "import runpy,sys; sys.path.insert(0,'.'); "
        "runpy.run_path('build_qwen4_native.py',run_name='__main__')",
        '--model', model, '--upstream', upstream, '--out', bundle)
    shaders = bundle/'shaders'
    prefill.tiles.bulk.staged.stage(shaders, work, log)
    prefill.apply(shaders, 'tiles.patch')
    for kernel in prefill.tiles.KERNELS:
        shader = shaders/(kernel+'.metal')
        obj = work/(kernel+'.air')
        run('xcrun', 'metal', '-std=metal3.1', '-fno-fast-math', '-c', shader, '-o', obj)
        run('xcrun', 'metallib', obj, '-o', shader.with_suffix('.metallib'))


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    recipe = inputs()
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'], text=True).strip()
    bundle = out/'embed_row'
    with tempfile.TemporaryDirectory() as tmp, (out/'embed_row.log').open('x') as log:
        src = Path(tmp)/'src'
        src.mkdir()
        before = sources(src)
        export(src, Path(tmp), model, upstream, bundle, log)
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Build changed during compilation')
    files = inventory(bundle)
    if not {'native_qwen4','libqwen4_native.dylib'} <= files.keys():
        raise ValueError('Missing native decoder')
    for name in ('qwen4_vocab','qwen4_embed'):
        if ('shaders/'+name+'.metallib' not in files or
                files.get('shaders/'+name+'.metal') != before[name+'.metal']):
            raise ValueError('Missing or changed '+name)
    variant = dict(sources=before, files=files)
    meta = dict(revision=revision, inputs=recipe, model=str(model), variants={'embed_row': variant})
    with (out/'build.json').open('x') as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    print('Built', bundle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    from build_port import DEFAULT_UPSTREAM
    parser.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True))
