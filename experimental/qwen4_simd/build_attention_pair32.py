"""Opt-in M3 two-query attention with the 32-stripe sum."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import build_hc_fold as parent
from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory

ARM = 'attention_pair32'
PATCH = 'attention_pair32.patch'
SHADER = 'qwen4_full_attention.metal'


def inputs():
    return {**parent.inputs(), PATCH: digest(HERE/PATCH), Path(__file__).name: digest(Path(__file__))}


def sources(src):
    before = parent.sources(src)
    parent.scaled.streamed.prefill.apply(src, PATCH)
    after = inventory(src)
    if before.keys() != after.keys() or {k for k in before if before[k] != after[k]} != {SHADER, 'native_qwen4_full_attention.m'}:
        raise ValueError('Unexpected changes to the HC decoder')
    return after


def build(out, model, upstream):
    out.mkdir(mode=0o700, parents=True)
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    recipe = inputs()
    bundle = out/ARM
    with tempfile.TemporaryDirectory() as temp, (out/(ARM+'.log')).open('x') as log:
        src = Path(temp)/'src'
        src.mkdir()
        before = sources(src)
        parent.export(src, Path(temp), model, upstream, bundle, log)
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Changed inputs during export')
    files = inventory(bundle)
    if (files.get('shaders/'+SHADER) != before[SHADER] or
            not {'native_qwen4', 'libqwen4_native.dylib', 'shaders/'+SHADER+'lib'} <= files.keys()):
        raise ValueError('Incomplete native decoder')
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
