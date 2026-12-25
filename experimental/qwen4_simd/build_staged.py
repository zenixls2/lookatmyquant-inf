"""Build the opt-in Qwen4 decoder with group-local trellis tables."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from build_port import HERE, DEFAULT_MODEL, digest, inventory
import build_stack as parent

PATCHES = {'qwen4_head':'stage.patch', 'project_gu':'gutable.patch', 'project_dn':'down.patch'}


def inputs():
    return {**parent.inputs('attlanes'),
            **{p:digest(HERE/p) for p in ('build_staged.py',*PATCHES.values())}}


def stage(folder, work, log):
    # Apply these after export. Both projection sources are generated from
    # the pinned upstream project, whereas the head comes from this repo.
    for name, patch in PATCHES.items():
        from build_port import apply_local
        apply_local(folder, HERE/patch)
        src = folder/(name+'.metal')
        obj = work/(name+'.air')
        subprocess.run(['xcrun','metal','-std=metal3.1','-fno-fast-math','-c',src,'-o',obj],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['xcrun','metallib',obj,'-o',src.with_suffix('.metallib')],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def build(out, model, upstream, pair):
    out.mkdir(mode=0o700,parents=True)
    recipe=inputs()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work=Path(tmp)
        base=work/'base'
        parent.build(base,model,upstream,'attlanes',False)
        report=json.loads((base/'build.json').read_bytes())
        control=report['variants'].pop('attlanes')
        original=base/'attlanes'
        if control['files']!=inventory(original) or report['inputs']!=parent.inputs('attlanes'):
            raise ValueError('Attention control changed during build')
        if pair:
            shutil.copytree(original,out/'control')
            if inventory(out/'control')!=control['files']:
                raise ValueError('Failed to copy control')
            report['variants']['control']=control
        (base/'attlanes.log').rename(out/'attlanes.log')
        with (out/'staged.log').open('x') as log:
            stage(original/'shaders',work,log)
        files=inventory(original)
        expected={f'shaders/{name}.{ext}' for name in PATCHES for ext in ('metal','metallib')}
        if (files.keys()!=control['files'].keys()
                or {p for p in files if files[p]!=control['files'][p]}!=expected
                or recipe!=inputs()):
            raise ValueError('Unexpected changes in staged shaders')
        original.rename(out/'staged')
        report['variants']['staged']=dict(sources=control['sources'],files=files)
        report['inputs']=recipe
    with (out/'build.json').open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    from build_port import DEFAULT_UPSTREAM
    parser.add_argument('--upstream',type=Path,default=DEFAULT_UPSTREAM)
    parser.add_argument('--pair',action='store_true',help='Retain the original attention decoder')
    args=parser.parse_args()
    build(args.out.resolve(),args.model.resolve(strict=True),args.upstream.resolve(strict=True),args.pair)
