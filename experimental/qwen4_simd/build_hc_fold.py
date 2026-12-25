"""Opt-in M3 decoder with 1024-thread HC down rotations and grouped prefill."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory, apply_local
import build_lm5_scaled as scaled

ARM = 'hc_fold'
NATIVE = 'hc_fold_native.patch'
GENERATED = 'hc_fold_generated.patch'
EXPORTED = {
    'attn_2048_4096_1024', 'attn_2048_4096_64', 'attn_2048_512_1024',
    'attn_2048_512_2048', 'attn_2048_8192_64', 'attn_4096_2048_1024',
    'attn_4096_2048_2048', 'attn_4096_2048_64', 'qwen4_shared_post',
    'project_dn', 'project_gu',
}


def inputs():
    return {**scaled.inputs(), **{k: digest(HERE/k) for k in ('build_hc_fold.py', NATIVE, GENERATED)}}


def sources(src):
    base = scaled.sources(src)
    scaled.streamed.prefill.apply(src, NATIVE)
    builder = src/'build_qwen4_native.py'
    text = builder.read_text()
    anchor = '"-DNATIVE_QWEN4_PIPELINE=1"]'
    if text.count(anchor) != 1:
        raise ValueError('Unexpected native flags')
    builder.write_text(text.replace(anchor, '"-DNATIVE_QWEN4_PIPELINE=1", "-DQ4_BANK_SLOTS=9"]'))
    updated = inventory(src)
    expected = {'native_qwen4_'+s for s in (
        'attn_block.c', 'attn_block.h', 'attn_lm5.h', 'attn_lm5.m', 'cold.c', 'cold.h',
        'cold_encode.m', 'decode.m', 'hc_project.m', 'project.m', 'rotate.h', 'rotate.m',
        'route_layout.c', 'route_layout.h', 'stage.m')}
    expected.update({'pairs.h', 'plan.h', builder.name, 'qwen4_attn_lm5.metal',
                     'qwen4_hc_project.metal', 'qwen4_rotate.metal'})
    if (base.keys()-updated.keys() or updated.keys()-base.keys() != {'pairs.h', 'plan.h'}
            or {k for k in updated if base.get(k) != updated[k]} != expected):
        raise ValueError('Unexpected source changes')
    return updated


def specialize_attention(path):
    # 0.8.14 already stages both RTR4 and LM levels. Preserve its barrier
    # and matrix loop, with the same row tiling as the older HC experiment.
    text = path.read_text()
    _, columns, rows, mask = path.stem.split('_')
    rps = 1 if rows == '512' else 2
    if columns == '4096':
        rps = {'1024': 1, '2048': 4, '64': 2}[mask]
    for old, new in [('#define RPS 2u', f'#define RPS {rps}u'),
                     ('rows_per_tg = SG * 2u * 2u;', 'rows_per_tg = SG * 2u * RPS;'),
                     ('(simd * 2u + hw) * 2u;', '(simd * 2u + hw) * RPS;')]:
        if text.count(old) != 1:
            raise ValueError(f'Unexpected dense kernel: {path.name}: {old}')
        text = text.replace(old, new)
    # With RPS=2 the constants already match; a spelling-only edit can
    # produce a byte-identical metallib. Keep the original pair intact.
    if rps != 2:
        path.write_text(text)
    return rps != 2


def export(src, work, model, upstream, bundle, log):
    scaled.streamed.export(src, work, model, upstream, bundle, log)
    shaders = bundle/'shaders'
    before = inventory(shaders)
    changed = EXPORTED.copy()
    if 'threadgroup half4 lv4[' in (shaders/'attn_2048_4096_1024.metal').read_text():
        apply_local(shaders, HERE/GENERATED, strict=True, exclude=('attn_*.metal',))
        for name in sorted(EXPORTED):
            if name.startswith('attn_'):
                if not specialize_attention(shaders/(name+'.metal')):
                    changed.remove(name)
    else:
        scaled.streamed.prefill.apply(shaders, GENERATED)
    patched = inventory(shaders)
    if (patched.keys() != before.keys() or
            {k for k in patched if patched[k] != before[k]} != {k+'.metal' for k in changed}):
        raise ValueError('Unexpected generated Metal changes')
    for name in sorted(changed):
        path = shaders/(name+'.metal')
        obj = work/(name+'.air')
        for cmd in (['metal', '-std=metal3.1', '-fno-fast-math', '-c', path, '-o', obj],
                    ['metallib', obj, '-o', path.with_suffix('.metallib')]):
            subprocess.run(['xcrun', *cmd], stdout=log, stderr=subprocess.STDOUT, check=True)
    after = inventory(shaders)
    if {k for k in after if after[k] != patched[k]} != {k+'.metallib' for k in changed}:
        raise ValueError('Missing rebuilt libraries')


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    recipe = inputs()
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    bundle = out/ARM
    with tempfile.TemporaryDirectory() as tmp, (out/(ARM+'.log')).open('x') as log:
        src = Path(tmp)/'src'
        src.mkdir()
        before = sources(src)
        export(src, Path(tmp), model, upstream, bundle, log)
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Changed inputs during export')
    files = inventory(bundle)
    if not {'native_qwen4', 'libqwen4_native.dylib'} <= files.keys():
        raise ValueError('Missing native decoder')
    for name in ('qwen4_hc_project', 'qwen4_attn_lm5', 'qwen4_rotate'):
        path = name+'.metal'
        if files.get('shaders/'+path) != before[path] or 'shaders/'+path+'lib' not in files:
            raise ValueError('Changed or incomplete '+name)
    report = dict(revision=revision, inputs=recipe, model=str(model),
                  variants={ARM: dict(sources=before, files=files)})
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
