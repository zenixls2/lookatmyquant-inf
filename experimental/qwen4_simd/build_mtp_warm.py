"""Extend a verified local MTP export with tiled prompt history and direct expert writeback."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import build_mtp
import run_mtp
from build_port import HERE, ROOT, digest, inventory
from build_dense_loop import SHAPES, TEMPLATE

PATCH = 'mtp_warm.patch'
ARM = build_mtp.ARM
KERNEL = 'kernel void q4_dense_loop('


def inputs(joint=False):
    names = (PATCH, 'build_mtp_warm.py', 'run_mtp_warm.py', 'run_mtp.py')
    if joint:
        names += tuple('mtp_joint/'+f for f in ('joint.patch','joint.metal','accept.inc','joint_encode.inc'))
    return {name: digest(HERE/name) for name in names}


def extend(original, template, n, m, mask):
    if (n, m, mask) not in SHAPES or not original.startswith(f'// qwen4_attn_v1 {n} {m} {mask}\n'):
        raise ValueError('Unexpected attention matrix')
    if (original.count(KERNEL) != 1 or original.count('constexpr uint width=3;') != 1
            or 'q4_dense_prompt' in original or template.count(KERNEL) != 1):
        raise ValueError('Expected the three-position verifier and an unmodified loop template')
    body = template.split(KERNEL)[1].replace('@N@', str(n))
    body = body.replace('@WORDS@', '3' if mask == 1024 else '4')
    if '@' in body or body.count('constant uint &width [[buffer(3)]]') != 1:
        raise ValueError('Unexpected prompt kernel signature')
    return original+'\nkernel void q4_dense_prompt('+body


def add_joint(src, before):
    build_mtp.apply(src,'mtp_joint/joint.patch')
    includes = {'accept.inc','joint_encode.inc'}
    for name in includes:
        shutil.copyfile(HERE/'mtp_joint'/name,src/name)
    after = inventory(src)
    expected = {'native_qwen4_'+k for k in ('decode.m','tail.c','head.m')}
    if (after.keys()!=before.keys()|includes or includes & before.keys()
            or {k for k in before if before[k]!=after[k]}!=expected):
        raise ValueError('Unexpected joint verifier sources')
    return after


def build(base, out, joint=False):
    model, existing = run_mtp.check(base)
    if base == out or base in out.parents:
        raise ValueError('Keep the base export immutable')
    recipe, extra = build_mtp.inputs(), inputs(joint)
    parent = json.loads((base/'build.json').read_bytes())
    if 'warm_inputs' in parent:
        raise ValueError('Use a plain MTP export as the base')
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()
    out.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp, (out/'warm.log').open('x') as log:
        work = Path(tmp)
        src, bundle = work/'src', work/ARM
        src.mkdir()
        mask = build_mtp.compile_worker(work,model,log)
        before = build_mtp.sources(src,mask)
        if before != parent['variants'][ARM]['sources'] or digest(work/'stream') != parent['stream']:
            raise ValueError('Worker or target sources differ from the base build')
        build_mtp.apply(src,PATCH)
        after = inventory(src)
        host = {'native_qwen4_'+k for k in ('attn_block.c','attn_block.h','decode.m','shared_dense.m')}
        if before.keys()!=after.keys() or {k for k in before if before[k]!=after[k]} != host:
            raise ValueError('Unexpected host changes')
        if joint:
            after = add_joint(src,after)
        shutil.copytree(existing,bundle)

        def compile(*args):
            subprocess.run(['xcrun',*args],stdout=log,stderr=subprocess.STDOUT,check=True)

        lib = 'libqwen4_native.dylib'
        flags = ['-O3','-fobjc-arc','-fblocks','-DNATIVE_QWEN4_LM5_T1=1','-DNATIVE_QWEN4_T1_REDUCE_TAIL=1',
                 '-DNATIVE_QWEN4_PROFILE=0','-DNATIVE_QWEN4_DIAGNOSTIC_DUMP=0','-DNATIVE_QWEN4_FUSE_EXPERT_MID=0',
                 '-DNATIVE_QWEN4_STANDALONE=1','-DNATIVE_QWEN4_PIPELINE=1','-DQ4_BANK_SLOTS=9']
        units = sorted(p for p in src.glob('native_qwen4_*.[mc]') if p.name!='native_qwen4_main.m')
        compile('clang',*flags,'-dynamiclib','-install_name','@loader_path/'+lib,*units,
                '-framework','Foundation','-framework','Metal','-o',bundle/lib)
        template = (HERE/TEMPLATE).read_text()
        changed = {lib}

        def shader(key, text):
            p = bundle/(key+'.metal')
            p.write_text(text)
            obj = work/(p.stem+'.air')
            compile('metal','-std=metal3.1','-fno-fast-math','-c',p,'-o',obj)
            compile('metallib',obj,'-o',p.with_suffix('.metallib'))
            changed.update({key+'.metal',key+'.metallib'})
        for n,m,fmt in SHAPES:
            key = f'shaders/attn_{n}_{m}_{fmt}'
            shader(key,extend((bundle/(key+'.metal')).read_text(),template,n,m,fmt))
        if joint:
            key = 'shaders/qwen4_head'
            original = (bundle/(key+'.metal')).read_text()
            if 'q4_joint' in original:
                raise ValueError('Use a base without a joint head')
            shader(key,original+'\n'+(HERE/'mtp_joint/joint.metal').read_text())
        files = inventory(bundle)
        prior = parent['variants'][ARM]['files']
        if files.keys()!=prior.keys() or {k for k in files if files[k]!=prior[k]} != changed:
            raise ValueError('Unexpected changes to the target bundle')
        run_mtp.check(base)
        if (recipe!=build_mtp.inputs() or extra!=inputs(joint) or after!=inventory(src)
                or parent!=json.loads((base/'build.json').read_bytes())):
            raise ValueError('Inputs changed during build')
        bundle.rename(out/ARM)
        (work/'stream').rename(out/'stream')
    report = dict(revision=revision,inputs=recipe,warm_inputs=extra,joint=joint,model=str(model),
                  stream=digest(out/'stream'),base_manifest=digest(base/'build.json'),
                  variants={ARM:dict(sources=after,files=files)})
    with (out/'build.json').open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True)
    print('Built',out/ARM,'and',out/'stream')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--joint',action='store_true',help='Also build the optional three-position output head')
    args = parser.parse_args()
    build(args.base.resolve(strict=True),args.out.resolve(),args.joint)
