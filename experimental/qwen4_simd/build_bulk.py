"""Build paired staged decoders with and without layer-major prompt ingestion."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from build_port import ROOT, HERE, DEFAULT_MODEL, digest, inventory
import build_staged as staged


def inputs():
    return {**staged.inputs(), **{p:digest(HERE/p) for p in ('build_bulk.py','bulk.patch')}}


def sources(src, arm):
    if arm not in ('control','bulk'):
        raise ValueError('Expected staged control or bulk decoder')
    staged.parent.sources(src,'attlanes','attlanes')
    if arm=='bulk':
        subprocess.run(['git','apply','--no-index','--whitespace=error',HERE/'bulk.patch'],
                       cwd=src,check=True)
    return inventory(src)


def build(out, model, upstream, pair):
    out.mkdir(mode=0o700,parents=True)
    recipe=inputs()
    revision=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()
    result=dict(revision=revision,inputs=recipe,model=str(model),variants={})
    for arm in (['control','bulk'] if pair else ['bulk']):
        print('Building',arm,flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)
            before=sources(src,arm)
            bundle=out/arm
            command=[sys.executable,'-I','-B','-c',
                     "import runpy,sys; sys.path.insert(0,'.'); "
                     "runpy.run_path('build_qwen4_native.py',run_name='__main__')",
                     '--model',model,'--upstream',upstream,'--out',bundle]
            with (out/(arm+'.log')).open('x') as log:
                subprocess.run(command,cwd=src,stdout=log,stderr=subprocess.STDOUT,check=True)
                with tempfile.TemporaryDirectory() as work:
                    staged.stage(bundle/'shaders',Path(work),log)
            if before!=inventory(src) or inputs()!=recipe:
                raise ValueError('Build inputs changed')
            files=inventory(bundle)
            if not {'native_qwen4','libqwen4_native.dylib'}<=files.keys():
                raise ValueError('Missing native host')
            result['variants'][arm]=dict(sources=before,files=files)
    if pair:
        control=result['variants']['control']['files']
        if (files.keys()!=control.keys() or {k for k in files if files[k]!=control[k]}
                !={'native_qwen4','libqwen4_native.dylib'}):
            raise ValueError('Expected only the host to change')
    with (out/'build.json').open('x') as f:
        json.dump(result,f,indent=2,sort_keys=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--upstream',type=Path,default=Path.home()/'qwen4-upstream-review')
    parser.add_argument('--pair',action='store_true',help='Also build the staged control')
    args=parser.parse_args()
    build(args.out.resolve(),args.model.resolve(strict=True),args.upstream.resolve(strict=True),args.pair)
