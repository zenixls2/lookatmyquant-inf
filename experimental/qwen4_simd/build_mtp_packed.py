"""Build a joint MTP variant with 28 layer-sized expert slots per layer."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import build_mtp
import build_mtp_warm as warm
from build_port import HERE, ROOT, digest, inventory
from run_mtp_warm import check

PATCH = 'mtp_joint/packed.patch'
ROTATION_PATCH = 'mtp_joint/rotation.patch'
ROTATION_SHADER = 'mtp_joint/rotation.metal.in'
ROTATION_HOST = 'native_qwen4_gu_input.m'
EVENT = 'mtp_joint/route_event.patch'
PROMPT_PATCH = 'mtp_joint/prompt.patch'
PROMPT_MIX = 'mtp_joint/hc_mix.metal.in'
PROMPT_FOUR = 'mtp_joint/hc_four.metal.in'
PROMPT_HOST = {'native_qwen4_'+suffix for suffix in
               ('attn_block.c', 'attn_block.h', 'decode.m', 'hc_mix.m',
                'hc_project.m', 'ple_conv.m', 'ple_runtime.m')}
PREPARE = 'mtp_joint/record_next.patch'
RING = 'mtp_joint/ple/ring.patch'
RTR4_PATCH = 'mtp_joint/rtr4.patch'
RTR4_SHADER = 'mtp_joint/rtr4.metal.in'
RTR4_HOST = {'native_qwen4_'+suffix for suffix in
             ('attn_block.c', 'attn_block.h', 'shared_dense.m', 'decode.m')}
RING_FILES = ('undo.h','conv.inc','ring.inc')
RING_HOST = {'native_qwen4_'+name+'.m' for name in ('decode','ple_lookup','ple_runtime','ple_conv')}
LIB = 'libqwen4_native.dylib'
HOST = {'native_qwen4_' + suffix for suffix in
        ('cold.c', 'cold.h', 'route_layout.c', 'stage.m', 'decode.m')}


def inputs(prepare_shared=False, ple_ring=False, rtr4=False, route_event=False, rotation=False, prompt_tiles=False):
    if prompt_tiles and not (ple_ring and rtr4 and route_event and rotation):
        raise ValueError('Prompt tiles extend the ring, RTR4, route-event and SIMD rotation build')
    if route_event and not ple_ring:
        raise ValueError('The event schedule requires the PLE ring')
    paths = ('build_mtp_packed.py', PATCH) + ((PREPARE,) if prepare_shared else ())
    if ple_ring:
        paths += (RING, *('mtp_joint/ple/'+n for n in RING_FILES))
    if rtr4:
        paths += (RTR4_PATCH, RTR4_SHADER)
    if route_event:
        paths += (EVENT,)
    if rotation:
        paths += (ROTATION_PATCH, ROTATION_SHADER)
    if prompt_tiles:
        paths += (PROMPT_PATCH, PROMPT_MIX, PROMPT_FOUR)
    return {name: digest(HERE/name) for name in paths}


def require_delta(before, after, allowed):
    if before.keys() != after.keys() or {k for k in before if before[k] != after[k]} != allowed:
        raise ValueError('Unexpected change to the joint export')


def add_ring(src, previous):
    build_mtp.apply(src, RING)
    require_delta(previous, inventory(src), RING_HOST)
    for name in RING_FILES:
        if (src/name).exists():
            raise ValueError('Unexpected ring header collision')
        shutil.copy2(HERE/'mtp_joint/ple'/name, src/name)
    return inventory(src)


def add_rotation(src, previous):
    build_mtp.apply(src, ROTATION_PATCH)
    path = src/ROTATION_HOST
    text = path.read_text()
    marker = 'ROTATION_METAL_SOURCE'
    if text.count(marker) != 1:
        raise ValueError('Expected one rotation shader insertion point')
    path.write_text(text.replace(marker, json.dumps('\n' + (HERE/ROTATION_SHADER).read_text())))
    after = inventory(src)
    require_delta(previous, after, {ROTATION_HOST})
    return after


def add_rtr4(src, previous):
    build_mtp.apply(src, RTR4_PATCH)
    host = src/'native_qwen4_shared_dense.m'
    source = host.read_text()
    marker = 'RTR4_METAL_SOURCE'
    if source.count(marker) != 1:
        raise ValueError('Expected one RTR4 shader insertion point')
    # The scalar source defines the Metal namespace and the host supplies
    # RTR_N from the validated projection descriptor at pipeline creation.
    shader = '\n' + (HERE/RTR4_SHADER).read_text()
    host.write_text(source.replace(marker, json.dumps(shader)))
    after = inventory(src)
    require_delta(previous, after, RTR4_HOST)
    return after


def prompt_shader(src):
    # The scalar rotation already defines the butterfly order for both
    # shapes. Fold the activation into the first load of the 256-wide up pass.
    project = (src/'qwen4_hc_project.metal').read_text()
    start = project.index('    threadgroup float buf[8192];')
    rotation = project[start:project.index('\n}', start)]
    if rotation.count('float(x[i])') != 2 or rotation.count('i+=256)') != 1:
        raise ValueError('Unexpected HC rotation layout')
    rotation = rotation.replace('i+=256)', 'i+=(n==256?256:1024))')
    rotation = rotation.replace('float(x[i])', '(n==256?activate3(x[i]):float(x[i]))')
    shader = '\n#define HC_WIDTH 1024u\n' + (src/'lamq_rotation.metalh').read_text()
    shader += '\ninline uint hc_slot(uint i){return i^((i>>5)&31u);}\n'
    template = (HERE/PROMPT_MIX).read_text()
    helper, tile = template.split('// TILE\n')
    shader += helper
    # Use compile-time bindings so each threadgroup reads just its token.
    stages = {'START': ('delta', '+norm', '+hyper', 'inj'),
              'END': ('norm', 'up', '+mixed', '+inj'), 'ROT': ('x', '*rot')}
    for width in (3, 4):
        text = tile.replace('WIDTH', str(width)).replace('CONFIG_SLOT', str(2*width+1))
        for stage, fields in stages.items():
            args, bind = [], []
            for field in fields:
                name = field.lstrip('+*')
                ty = {'*': 'float', '+': 'bfloat'}.get(field[0], 'const bfloat')
                for i in range(width):
                    args.append(f'device {ty} *{name}{i} [[buffer({len(args)+1})]]')
                select = ''.join(f't=={i}?{name}{i}:' for i in range(width-1))
                bind.append(f'device {ty} *{name}={select}{name}{width-1};')
            text = text.replace(stage+'_ARGS', ',\n'.join(args))
            text = text.replace(stage+'_BIND', '\n    '.join(bind))
        shader += text.replace('    ROT_BODY', rotation)
    return shader


def add_prompt(src, previous):
    build_mtp.apply(src, PROMPT_PATCH)
    for unit, marker, shader in (
            ('hc_mix.m', 'HC_MIX_SOURCE', prompt_shader(src)),
            ('hc_project.m', 'HC_FOUR_SOURCE', '\n'+(HERE/PROMPT_FOUR).read_text())):
        path = src/('native_qwen4_'+unit)
        text = path.read_text()
        if text.count(marker) != 1:
            raise ValueError('Missing prompt shader insertion point')
        path.write_text(text.replace(marker, json.dumps(shader)))
    after = inventory(src)
    require_delta(previous, after, PROMPT_HOST)
    return after


def build(base, out, prepare_shared=False, ple_ring=False, rtr4=False, route_event=False, rotation=False, prompt_tiles=False):
    if prepare_shared and ple_ring:
        raise ValueError('Both variants replace the same command schedule')
    if out == base or base in out.parents or out.exists():
        raise ValueError('Use a fresh directory outside the joint build')
    manifest = base/'build.json'
    original = digest(manifest)
    model, bundle = check(base, joint=True)
    doc = json.loads(manifest.read_bytes())
    variant = doc['variants'][build_mtp.ARM]
    recipe = inputs(prepare_shared, ple_ring, rtr4, route_event, rotation, prompt_tiles)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        src, result = work/'src', work/'export'
        src.mkdir()
        result.mkdir(mode=0o700)
        dest = result/build_mtp.ARM
        with (result/'build.log').open('x') as log:
            mask = build_mtp.compile_worker(work, model, log)
        build_mtp.sources(src, mask)
        build_mtp.apply(src, warm.PATCH)
        joint = warm.add_joint(src, inventory(src))
        if joint != variant['sources'] or digest(work/'stream') != doc['stream']:
            raise ValueError('Expected the matching original joint MTP build')
        build_mtp.apply(src, PATCH)
        packed = inventory(src)
        require_delta(joint, packed, HOST)
        if prepare_shared:
            build_mtp.apply(src, PREPARE)
            prepared = inventory(src)
            require_delta(packed, prepared, {'native_qwen4_decode.m'})
            packed = prepared
            doc['prepare_shared'] = True
        if ple_ring:
            packed = add_ring(src, packed)
            doc['ple_ring'] = True
        if rtr4:
            packed = add_rtr4(src, packed)
            doc['rtr4'] = True
        if route_event:
            build_mtp.apply(src, EVENT)
            scheduled = inventory(src)
            require_delta(packed, scheduled, {'native_qwen4_decode.m'})
            packed = scheduled
            doc['route_event'] = True
        if rotation:
            packed = add_rotation(src, packed)
            doc['rotation'] = True
        if prompt_tiles:
            packed = add_prompt(src, packed)
            doc['prompt_tiles'] = True
        shutil.copytree(bundle, dest)
        shutil.copy2(base/'stream', result/'stream')
        flags = ['-O3', '-fobjc-arc', '-fblocks', '-DNATIVE_QWEN4_LM5_T1=1',
                 '-DNATIVE_QWEN4_T1_REDUCE_TAIL=1', '-DNATIVE_QWEN4_PROFILE=0',
                 '-DNATIVE_QWEN4_DIAGNOSTIC_DUMP=0', '-DNATIVE_QWEN4_FUSE_EXPERT_MID=0',
                 '-DNATIVE_QWEN4_STANDALONE=1', '-DNATIVE_QWEN4_PIPELINE=1', '-DQ4_BANK_SLOTS=9']
        units = sorted(p for p in src.glob('native_qwen4_*.[mc]') if p.name != 'native_qwen4_main.m')
        subprocess.run(['xcrun', 'clang', *flags, '-dynamiclib', '-install_name',
                        '@loader_path/'+LIB, *units, '-framework', 'Foundation',
                        '-framework', 'Metal', '-o', dest/LIB], check=True)
        files = inventory(dest)
        require_delta(variant['files'], files, {LIB})
        check(base, joint=True)
        if digest(manifest) != original or inputs(prepare_shared, ple_ring, rtr4, route_event, rotation, prompt_tiles) != recipe or inventory(src) != packed:
            raise ValueError('Inputs changed during the build')
        variant.update(files=files, sources=packed)
        doc.update(packed_inputs=recipe, packed_base=original, verify_slots_per_layer=28,
                   packed_revision=subprocess.check_output(
                       ['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip())
        with (result/'build.json').open('x') as f:
            json.dump(doc, f, indent=2, sort_keys=True)
        check(result, joint=True)
        result.rename(out)
    print('Verified packed joint export', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-shared', action='store_true',
                        help='Compile support for Q4_RECORD_NEXT in three-row verification')
    parser.add_argument('--ple-ring', action='store_true',
                        help='Compile support for ordered three-row PLE verification')
    parser.add_argument('--rtr4', action='store_true',
                        help='Compile grouped RTR4 attention for verification and prompt processing')
    parser.add_argument('--route-event', action='store_true',
                        help='Compile Q4_ROUTE_EVENT shared launch support with --ple-ring')
    parser.add_argument('--simd-rotation', action='store_true',
                        help='Compile Q4_FAST_ROT support for signed projection inputs')
    parser.add_argument('--prompt-tiles', action='store_true',
                        help='Include four-row HC and ordered prompt PLE with the complete SIMD schedule')
    args = parser.parse_args()
    if args.prompt_tiles:
        args.ple_ring = args.rtr4 = args.route_event = args.simd_rotation = True
    build(args.base.resolve(strict=True), args.out.resolve(), args.prepare_shared, args.ple_ring, args.rtr4, args.route_event, args.simd_rotation, args.prompt_tiles)
