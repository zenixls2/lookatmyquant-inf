"""Build the optional scaled-table T1 attention shader on the streamed embedding host."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory
import build_streamed_embed as streamed

ARM = 'lm5_scaled'
METAL = 'qwen4_attn_lm5.metal'


def inputs():
    return {**streamed.inputs(), **{k: digest(HERE/k) for k in ('build_lm5_scaled.py', 'lm5_scaled.patch')}}


def sources(src):
    base = streamed.sources(src)
    streamed.prefill.apply(src, 'lm5_scaled.patch')
    updated = inventory(src)
    if base.keys() != updated.keys() or {k for k in base if base[k] != updated[k]} != {METAL}:
        raise ValueError('Expected one LM5 shader change')
    return updated


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    recipe = inputs()
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'], text=True).strip()
    bundle = out/ARM
    with tempfile.TemporaryDirectory() as tmp, (out/(ARM+'.log')).open('x') as log:
        src = Path(tmp)/'src'
        src.mkdir()
        before = sources(src)
        streamed.export(src, Path(tmp), model, upstream, bundle, log)
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Inputs changed during compilation')
    files = inventory(bundle)
    if (not {'native_qwen4', 'libqwen4_native.dylib', 'shaders/'+METAL+'lib'} <= files.keys()
            or files.get('shaders/'+METAL) != before[METAL]):
        raise ValueError('Incomplete decoder or mismatched shader')
    variant = dict(sources=before, files=files)
    report = dict(revision=revision, inputs=recipe, model=str(model), variants={ARM: variant})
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
