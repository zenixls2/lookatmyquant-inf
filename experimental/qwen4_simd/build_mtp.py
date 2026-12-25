"""Build the opt-in ranked MTP SSE worker and its exact Qwen4 target."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory
from build_adjusted import apply
import build_hc_residual as parent
import build_hc_fold as folded
from build_dense_loop import SHAPES, TEMPLATE

ARM = 'mtp'
MTP = HERE / ARM
TOKENIZER = 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
PROJECTIONS = {'project_dn', 'project_gu', 'qwen4_attn_lm5', 'qwen4_hc_project',
               'qwen4_head', 'qwen4_vocab'}


def inputs():
    names = ['build_mtp.py', 'build_dense_loop.py', TEMPLATE,
             *('mtp/'+n for n in ('native.patch', 'shaders.patch', 'rank.cpp',
                'guarded_worker.h', 'predict.hpp', 'pack.hpp', 'serve.c', 'decode.cpp'))]
    return {**parent.inputs(), **{n: digest(HERE/n) for n in names}}


def compile_worker(work, model, log):
    tokenizer = model/'tokenizer.json'
    if digest(tokenizer) != TOKENIZER:
        raise ValueError('Unsupported Qwen4 tokenizer')
    include = subprocess.check_output(['pkg-config', '--variable=includedir', 'json-c'], text=True).strip()
    libs = shlex.split(subprocess.check_output(['pkg-config', '--libs', 'json-c'], text=True))
    flags = ['-Wall', '-Wextra', '-Werror', '-Wno-unused-function', '-O3',
             '-isystem', include, '-I', ROOT]

    def run(*args):
        subprocess.run(['xcrun', *args], stdout=log, stderr=subprocess.STDOUT, check=True)

    run('clang++', '-std=c++17', *flags, MTP/'rank.cpp', *libs, '-o', work/'rank')
    mask = subprocess.check_output([work/'rank', tokenizer], text=True)
    if not mask.startswith('static const uint32_t q4_eligible[7760]={\n') or digest(tokenizer) != TOKENIZER:
        raise ValueError('Unexpected draft token table')
    run('clang', '-std=gnu11', *flags, '-c', MTP/'serve.c', '-o', work/'serve.o')
    run('clang++', '-std=c++17', '-fblocks', '-fno-strict-aliasing', '-DACCELERATE_NEW_LAPACK',
        *flags, MTP/'decode.cpp', work/'serve.o', '-framework', 'Accelerate', *libs, '-o', work/'stream')
    return mask


def sources(src, mask):
    before = parent.sources(src)
    apply(src, 'mtp/native.patch')
    for name in ('model', 'vocab'):
        path = src/f'native_qwen4_{name}.m'
        text = path.read_text()
        marker = '@MTP_BPE_ELIGIBLE@\n'
        if text.count(marker) != 1:
            raise ValueError('Missing token table marker')
        path.write_text(text.replace(marker, mask))
    after = inventory(src)
    if before.keys() != after.keys() or sum(before[k] != after[k] for k in before) != 20:
        raise ValueError('Unexpected target host changes')
    return after


def shaders(folder, work, log):
    before = inventory(folder)
    apply(folder, 'mtp/shaders.patch')
    kernels = set(PROJECTIONS)
    template = (HERE/TEMPLATE).read_text()
    # The verifier always binds exactly three rows. The ordinary prefill
    # continues to use the original scalar LM6/8 kernels.
    template = template.replace('constant uint &width [[buffer(3)]]',
                                'constant uint &active [[buffer(3)]]')
    template = template.replace('    const uint row=gid>>4, lane=gid&15;',
        '    if (active!=3) return;\n    constexpr uint width=3;\n    const uint row=gid>>4, lane=gid&15;')
    for n, m, mask in SHAPES:
        name = f'attn_{n}_{m}_{mask}'
        path = folder/(name+'.metal')
        body = template.replace('@N@', str(n)).replace('@LM6@', str(int(mask == 1024)))
        body = body.replace('@WORDS@', '3' if mask == 1024 else '4')
        if '@' in body or body.count('constexpr uint width=3;') != 1:
            raise ValueError('Unexpected loop template')
        path.write_text(path.read_text()+'\n'+body)
        kernels.add(name)
    for kernel in sorted(kernels):
        path = folder/(kernel+'.metal')
        obj = work/(kernel+'.air')
        for args in (['metal', '-std=metal3.1', '-fno-fast-math', '-c', path, '-o', obj],
                     ['metallib', obj, '-o', path.with_suffix('.metallib')]):
            subprocess.run(['xcrun', *args], stdout=log, stderr=subprocess.STDOUT, check=True)
    after = inventory(folder)
    expected = {k+ext for k in kernels for ext in ('.metal', '.metallib')}
    if after.keys() != before.keys() or {k for k in before if before[k] != after[k]} != expected:
        raise ValueError('Unexpected shader changes')


def build(out, model, upstream):
    recipe = inputs()
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    out.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp, (out/'mtp.log').open('x') as log:
        work = Path(tmp)
        src, bundle = work/'src', work/ARM
        src.mkdir()
        mask = compile_worker(work, model, log)
        before = sources(src, mask)
        folded.export(src, work, model, upstream, bundle, log)
        shaders(bundle/'shaders', work, log)
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Changed recipe during export')
        files = inventory(bundle)
        if not {'native_qwen4', 'libqwen4_native.dylib'} <= files.keys():
            raise ValueError('Incomplete target export')
        bundle.rename(out/ARM)
        (work/'stream').rename(out/'stream')
    data = dict(revision=revision, inputs=recipe, model=str(model), stream=digest(out/'stream'),
                variants={ARM: dict(sources=before, files=files)})
    with (out/'build.json').open('x') as f:
        json.dump(data, f, sort_keys=True, indent=2)
    print('Built', out/ARM, 'and', out/'stream')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    from build_port import DEFAULT_UPSTREAM
    parser.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True))
