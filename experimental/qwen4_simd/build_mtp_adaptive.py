"""Build the four-position verifier and SDOT predictor from a prompt-tiles export."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import build_mtp as mtp
import build_mtp_compact as compact
import build_mtp_packed as packed
import run_mtp_prompt as prompt
from build_port import HERE, digest, inventory

ADAPTIVE = HERE/'mtp_adaptive'
SHADERS = {'hc_pair': 'hc_project', 'draft_screen': 'head', 'head_pair': 'head',
           'packet_four': 'project', 'expert_middle': 'rotate'}
HEADERS = ('draft_i8.hpp', 'expert_i8.hpp', 'pair_dot.hpp')


def inputs():
    files = ['target.patch', 'predictor.patch', *HEADERS, *(n+'.metal.in' for n in SHADERS)]
    return {**packed.inputs(ple_ring=True, rtr4=True, route_event=True, rotation=True, prompt_tiles=True),
            **compact.inputs(), 'build_mtp_adaptive.py': digest(Path(__file__)),
            **{'mtp_adaptive/'+n: digest(ADAPTIVE/n) for n in files}}


def target(src, mask, expected):
    # Recreate the prompt export inside the temporary build directory.
    src.mkdir()
    mtp.sources(src, mask)
    mtp.apply(src, packed.warm.PATCH)
    packed.warm.add_joint(src, inventory(src))
    mtp.apply(src, packed.PATCH)
    state = packed.add_ring(src, inventory(src))
    packed.add_rtr4(src, state)
    mtp.apply(src, packed.EVENT)
    state = packed.add_rotation(src, inventory(src))
    if packed.add_prompt(src, state) != expected:
        raise ValueError('Parent sources do not match the prompt-tiles build')
    mtp.apply(src, 'mtp_adaptive/target.patch')
    for name, unit in SHADERS.items():
        path = src/f'native_qwen4_{unit}.m'
        text = path.read_text()
        marker = name.upper()+'_SOURCE'
        if text.count(marker) != 1:
            raise ValueError('Missing adaptive shader marker '+marker)
        path.write_text(text.replace(marker, json.dumps((ADAPTIVE/(name+'.metal.in')).read_text())))
    changed = {'conv.inc', 'ring.inc', 'undo.h', 'plan.h'}
    changed.update('native_qwen4_'+s for s in ('attn_block.c', 'cold.c', 'cold.h', 'decode.m',
        'hc_mix.m', 'hc_project.m', 'head.m', 'model.m', 'ple_conv.m', 'ple_runtime.m',
        'project.m', 'rotate.m', 'stage.m', 'vocab.m'))
    actual = inventory(src)
    packed.require_delta(expected, actual, changed)
    return actual


def worker(work, model, log):
    src = work/'worker'
    compact.prepare(src)
    mtp.apply(src, 'mtp_adaptive/predictor.patch')
    for name in HEADERS:
        shutil.copy2(ADAPTIVE/name, src/name)
    previous = mtp.MTP
    try:
        mtp.MTP = src
        return mtp.compile_worker(work, model, log)
    finally:
        mtp.MTP = previous


def check(root):
    model, bundle = packed.check(root, joint=True)
    doc = json.loads((root/'build.json').read_bytes())
    if (doc.get('adaptive') is not True or doc.get('verify_slots_per_layer') != 32 or
            doc.get('packed_inputs') != inputs() or doc.get('prompt_tiles') is not True):
        raise ValueError('Expected the matching adaptive export')
    return model, bundle


def build(base, out):
    if out.exists() or base in out.parents:
        raise ValueError('Use a fresh directory outside the base export')
    original = digest(base/'build.json')
    prompt.check_build(base)
    model, bundle = packed.check(base, joint=True)
    doc = json.loads((base/'build.json').read_bytes())
    if 'compact_inputs' in doc or doc.get('verify_slots_per_layer') != 28:
        raise ValueError('Use the unmodified --prompt-tiles target before compact conversion')
    recipe = inputs()
    variant = doc['variants'][mtp.ARM]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        src, result = work/'src', work/'export'
        result.mkdir(mode=0o700)
        dest = result/mtp.ARM
        with (result/'build.log').open('x') as log:
            mask = worker(work, model, log)
        sources = target(src, mask, variant['sources'])
        shutil.copytree(bundle, dest)
        (work/'stream').rename(result/'stream')
        flags = ['-O3', '-fobjc-arc', '-fblocks', '-DNATIVE_QWEN4_LM5_T1=1',
                 '-DNATIVE_QWEN4_T1_REDUCE_TAIL=1', '-DNATIVE_QWEN4_PROFILE=0',
                 '-DNATIVE_QWEN4_DIAGNOSTIC_DUMP=0', '-DNATIVE_QWEN4_FUSE_EXPERT_MID=0',
                 '-DNATIVE_QWEN4_STANDALONE=1', '-DNATIVE_QWEN4_PIPELINE=1', '-DQ4_BANK_SLOTS=9']
        units = sorted(f for f in src.glob('native_qwen4_*.[mc]') if f.name != 'native_qwen4_main.m')
        subprocess.run(['xcrun', 'clang', *flags, '-dynamiclib', '-install_name',
                        '@loader_path/'+packed.LIB, *units, '-framework', 'Foundation',
                        '-framework', 'Metal', '-o', dest/packed.LIB], check=True)
        files = inventory(dest)
        packed.require_delta(variant['files'], files, {packed.LIB})
        prompt.check_build(base)
        if inputs()!=recipe or digest(base/'build.json')!=original or inventory(src)!=sources:
            raise ValueError('Adaptive source changed during compilation')
        variant.update(files=files, sources=sources)
        doc.update(adaptive=True, adaptive_parent=original, packed_inputs=recipe,
                   stream=digest(result/'stream'), verify_slots_per_layer=32)
        (result/'build.json').write_text(json.dumps(doc, indent=2, sort_keys=True))
        check(result)
        result.rename(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.base.resolve(strict=True), args.out.resolve())
