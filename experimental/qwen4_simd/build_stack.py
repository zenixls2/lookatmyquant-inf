"""Build opt-in cumulative patches above the verified HC lane decoder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from build_port import HERE, ROOT, DEFAULT_MODEL, digest, inventory
import build_variants as parent

# Each pair compares adjacent variants. Keep the parent recipe immutable
# so reference builds remain reproducible as new experiments are added.
STEPS = ('attlanes',)


def patches(candidate, arm):
    if arm not in ('control', candidate):
        raise ValueError('Unexpected arm')
    return STEPS[:STEPS.index(candidate) + int(arm == candidate)]


def inputs(candidate):
    files = ['build_stack.py', *(name+'.patch' for name in patches(candidate,candidate))]
    return {**parent.inputs('hclanes'), **{name:digest(HERE/name) for name in files}}


def sources(src, candidate, arm):
    parent.sources(src,'hclanes')
    for step in patches(candidate,arm):
        from build_port import apply_local
        apply_local(src, HERE/(step+'.patch'))
    return inventory(src)


def build(out, model, upstream, candidate, pair):
    out.mkdir(mode=0o700, parents=True)
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()
    recipe = inputs(candidate)
    result = dict(revision=revision, model=str(model), inputs=recipe, variants={})
    for arm in (['control',candidate] if pair else [candidate]):
        print('Building', arm, flush=True)
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)
            before = sources(src, candidate, arm)
            # Keep local imports confined to the checked snapshot.
            command = [sys.executable, '-I', '-B', '-c',
                       "import runpy,sys; sys.path.insert(0,'.'); "
                       "runpy.run_path('build_qwen4_native.py',run_name='__main__')",
                       '--model', model, '--upstream', upstream, '--out', out/arm]
            with (out/(arm+'.log')).open('x') as log:
                subprocess.run(command,cwd=src,stdout=log,stderr=subprocess.STDOUT,check=True)
            if before != inventory(src) or recipe != inputs(candidate):
                raise ValueError('Source changed during build')
            files = inventory(out/arm)
            if not {'native_qwen4','libqwen4_native.dylib'} <= files.keys():
                raise ValueError('Incomplete build')
            result['variants'][arm] = dict(sources=before, files=files)
    with (out/'build.json').open('x') as report:
        json.dump(result, report, indent=2, sort_keys=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate',choices=STEPS)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    from build_port import DEFAULT_UPSTREAM
    parser.add_argument('--upstream',type=Path,default=DEFAULT_UPSTREAM)
    parser.add_argument('--pair',action='store_true',help='Also build the preceding version')
    args = parser.parse_args()
    build(args.out.resolve(),args.model.resolve(strict=True),args.upstream.resolve(strict=True),
          args.candidate,args.pair)
