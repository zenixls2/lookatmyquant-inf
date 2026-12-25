"""Build the M3 HC decoder with pre-recorded shared work and deferred submission."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import build_hc_residual as parent
import build_hc_fold as folded
from build_adjusted import apply
from build_port import DEFAULT_MODEL, HERE, ROOT, digest, inventory

ARM = 'deferred'
PATCH = 'deferred.patch'


def inputs():
    return {**parent.inputs(), PATCH: digest(HERE/PATCH), Path(__file__).name: digest(Path(__file__))}


def sources(src):
    before = parent.sources(src)
    apply(src, PATCH)
    after = inventory(src)
    expected = {'native_qwen4_'+name for name in ('cold_submit.h', 'cold_submit.m',
                 'moe_submit.m', 'pipeline.h', 'decode.m')}
    if (after.keys() - before.keys() != {'queue.h', 'handoff.h'} or
            {k for k in before if before[k] != after.get(k)} != expected):
        raise ValueError('Unexpected changes to HC inputs')
    return after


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
        if before != inventory(src) or recipe != inputs():
            raise ValueError('Changed inputs during export')
        files = inventory(bundle)
        if (files.get('shaders/'+parent.SHADER) != before[parent.SHADER] or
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
