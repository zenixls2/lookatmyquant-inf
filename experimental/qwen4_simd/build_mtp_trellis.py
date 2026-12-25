"""Stage the remaining Qwen4 MTP trellis tables in Metal threadgroup memory."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from build_port import HERE, ROOT, digest, inventory, apply_local
from build_mtp import ARM, apply
from run_mtp_warm import check

PATCH = 'trellis_lut.patch'
NAMES = {
    'shared_2048_1088_2', 'shared_2048_2112_2', 'shared_2048_64_1',
    'shared_2048_64_2', 'shared_512_64_1', 'qwen4_ple_lookup',
    'qwen4_ple_project', 'qwen4_embed', 'qwen4_hc_project', 'qwen4_head'
}


def inputs():
    return {name: digest(HERE/name) for name in (PATCH, 'build_mtp_trellis.py')}


def patch_shaders(shaders):
    shared = {name for name in NAMES if name.startswith('shared_')}
    staged = set()
    for name in shared:
        body = (shaders/(name+'.metal')).read_text()
        if ('threadgroup half4 lv4[1024]' in body and
                'lv4[i] = ((const device half4*)scalar_luts)[i]' in body):
            staged.add(name)
    if staged:
        if staged != shared:
            raise ValueError('Mixed shared shader generations')
        # 0.8.14 already stages the shared RTR4 tables.
        apply_local(shaders, HERE/PATCH, strict=True, exclude=('shared_*.metal',))
    else:
        apply(shaders, PATCH)
    return NAMES - staged


def build(base, out):
    if base == out or base in out.parents:
        raise ValueError('Keep the input build intact')
    manifest = base/'build.json'
    original = digest(manifest)
    _, bundle = check(base, joint=True)
    parent = json.loads(manifest.read_bytes())
    if 'trellis_inputs' in parent:
        raise ValueError('Use a plain joint build')
    recipe = inputs()
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()
    out.mkdir(parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        dest = work/ARM
        shutil.copytree(bundle,dest)
        shaders = dest/'shaders'
        changed = patch_shaders(shaders)
        for name in sorted(changed):
            path = shaders/(name+'.metal')
            obj = work/(name+'.air')
            subprocess.run(['xcrun','metal','-std=metal3.1','-fno-fast-math','-Werror',
                            '-c',path,'-o',obj],check=True)
            subprocess.run(['xcrun','metallib',obj,'-o',path.with_suffix('.metallib')],check=True)
        before = parent['variants'][ARM]['files']
        after = inventory(dest)
        expected = {'shaders/'+n+ext for n in changed for ext in ('.metal','.metallib')}
        if before.keys()!=after.keys() or {k for k in before if before[k]!=after[k]}!=expected:
            raise ValueError('Unexpected shader inventory')
        shutil.copy2(base/'stream',work/'stream')
        check(base, joint=True)
        if (digest(manifest)!=original or recipe!=inputs()
                or digest(work/'stream')!=parent['stream']):
            raise ValueError('Input changed during build')
        parent.update(trellis_inputs=recipe, trellis_base=original, trellis_revision=revision)
        parent['variants'][ARM]['files'] = after
        dest.rename(out/ARM)
        (work/'stream').rename(out/'stream')
    with (out/'build.json').open('x') as f:
        json.dump(parent,f,sort_keys=True,indent=2)
    check(out,joint=True)
    print('Compiled',len(changed),'Metal libraries and verified',len(after),'target files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    build(args.base.resolve(strict=True),args.out.resolve())
