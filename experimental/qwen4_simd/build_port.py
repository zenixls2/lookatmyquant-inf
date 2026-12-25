"""Build the opt-in Qwen4 SIMD decoder in isolation, leaving the checkout intact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_MODEL = ROOT/'models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB'
DEFAULT_UPSTREAM = Path(os.getenv('QWEN4_UPSTREAM', Path.home()/'src/lookatmyquant'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_local(folder, patch, *, strict=False, exclude=()):
    # git apply can silently skip every hunk below an enclosing checkout.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(folder.resolve().parent))
    flags = ['--whitespace=error'] if strict else []
    flags.extend('--exclude='+pattern for pattern in exclude)
    subprocess.run(['git', 'apply', '--no-index', *flags, patch], cwd=folder,
                   env=env, check=True)


def inventory(folder):
    return {str(p.relative_to(folder)): digest(p)
            for p in sorted(folder.rglob('*')) if p.is_file()}


def prepare(src, simd):
    expected = json.loads((HERE/'inputs.json').read_bytes())
    for name, sha in expected.items():
        # Only the exporter package needs nested paths in the isolated build.
        if Path(name).parent not in (Path('.'), Path('tools'), Path('tools/exporters')) or not (ROOT/name).is_file():
            raise ValueError(f'Missing source {name}')
        (src/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, src/name)
        if digest(src/name) != sha:
            raise ValueError(f'Base source changed since export: {name}')
    diffs = ['gather_record.patch']
    if simd:
        diffs.append('simd.patch')
    for diff in diffs:
        apply_local(src, HERE/diff)
    if not simd:
        router = src/'qwen4_router.metal'
        router.write_text('#define LAMQ_ROUTER_SERIAL 1\n' + router.read_text())
    return inventory(src)


def build(out, model, upstream, pair):
    out.mkdir(mode=0o700,parents=True)
    inputs = [Path(__file__), HERE/'inputs.json', HERE/'gather_record.patch', HERE/'simd.patch']
    hashes = {p.name:digest(p) for p in inputs}
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()
    result = dict(revision=revision, inputs=hashes, model=str(model), variants={})
    for arm in (['control','simd_pair'] if pair else ['simd_pair']):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)
            sources = prepare(src, arm == 'simd_pair')
            bundle = out/arm
            print('Building', arm, flush=True)
            with (out/(arm+'.log')).open('x') as log:
                subprocess.run([sys.executable,'-I','-B','-c',
                                "import runpy,sys; sys.path.insert(0,'.'); "
                                "runpy.run_path('build_qwen4_native.py',run_name='__main__')",
                                '--model',model,'--upstream',upstream,'--out',bundle],
                               cwd=src,stdout=log,stderr=subprocess.STDOUT,check=True)
            if inventory(src) != sources or hashes != {p.name:digest(p) for p in inputs}:
                raise ValueError('Source changed during build')
            files = inventory(bundle)
            if not {'native_qwen4','libqwen4_native.dylib'} <= files.keys():
                raise ValueError('Incomplete build')
            result['variants'][arm] = dict(sources=sources,files=files)
    with (out/'build.json').open('x') as report:
        json.dump(result,report,indent=2,sort_keys=True)
    print('Built', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument('--pair', action='store_true', help='Also compile the gathered control')
    args = parser.parse_args()
    build(args.out.resolve(), args.model.resolve(strict=True), args.upstream.resolve(strict=True), args.pair)
