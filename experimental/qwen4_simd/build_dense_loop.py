"""Group LM6 and LM8 attention projections during M3 prefill."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import build_deferred as parent
import build_hc_fold as folded
from build_adjusted import apply
from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory

ARM = 'dense_loop'
PATCH = 'dense_loop.patch'
TEMPLATE = 'dense_loop.metal.in'
SHAPES = [(2048, 4096, 1024), (2048, 8192, 1024), (2048, 8192, 2048),
          (4096, 2048, 1024), (4096, 2048, 2048)]


def inputs():
    return {**parent.inputs(), TEMPLATE: digest(HERE/TEMPLATE), PATCH: digest(HERE/PATCH), Path(__file__).name: digest(Path(__file__))}


def sources(src):
    before = parent.sources(src)
    apply(src, PATCH)
    after = inventory(src)
    expected = {'native_qwen4_'+name for name in ('attn_block.c', 'attn_block.h',
                'shared_dense.m', 'shared_dense.h', 'decode.m')}
    if before.keys() != after.keys() or {k for k in before if before[k] != after[k]} != expected:
        raise ValueError('Unexpected changes to deferred host')
    return after


def append_loop(shaders, work, log):
    template = (HERE/TEMPLATE).read_text()
    before = inventory(shaders)
    expected = set()
    for n, m, mask in SHAPES:
        path = shaders/f'attn_{n}_{m}_{mask}.metal'
        src = path.read_text()
        if not src.startswith(f'// qwen4_attn_v1 {n} {m} {mask}\n') or 'q4_dense_loop' in src:
            raise ValueError(f'Unexpected attention shader {path.name}')
        body = template.replace('@N@', str(n)).replace('@LM6@', str(int(mask == 1024)))
        body = body.replace('@WORDS@', '3' if mask == 1024 else '4')
        if '@' in body or body.count('kernel void q4_dense_loop(') != 1:
            raise ValueError('Invalid loop template')
        path.write_text(src+'\n'+body)
        obj = work/'dense.air'
        lib = path.with_suffix('.metallib')
        for args in (['metal', '-std=metal3.1', '-fno-fast-math', '-c', path, '-o', obj],
                     ['metallib', obj, '-o', lib]):
            subprocess.run(['xcrun', *args], stdout=log, stderr=subprocess.STDOUT, check=True)
        expected.update([path.name, lib.name])
    after = inventory(shaders)
    if before.keys() != after.keys() or {k for k in before if before[k] != after[k]} != expected:
        raise ValueError('Unexpected shader changes')


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    recipe = inputs()
    with tempfile.TemporaryDirectory(dir=out) as temp, (out/(ARM+'.log')).open('x') as log:
        work = Path(temp)
        src, bundle = work/'src', work/ARM
        src.mkdir()
        before = sources(src)
        folded.export(src, work, model, upstream, bundle, log)
        append_loop(bundle/'shaders', work, log)
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Changed inputs during export')
        files = inventory(bundle)
        if (files.get('shaders/'+parent.parent.SHADER) != before[parent.parent.SHADER] or
                not {'native_qwen4', 'libqwen4_native.dylib'} <= files.keys()):
            raise ValueError('Incomplete decoder')
        bundle.rename(out/ARM)
    report = dict(revision=revision, inputs=recipe, model=str(model),
                  variants={ARM: dict(sources=before, files=files)})
    with (out/'build.json').open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print('Built', out/ARM)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    from build_port import DEFAULT_UPSTREAM
    parser.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True))
