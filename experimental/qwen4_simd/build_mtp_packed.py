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
PREPARE = 'mtp_joint/record_next.patch'
RING = 'mtp_joint/ple/ring.patch'
RING_FILES = ('undo.h','conv.inc','ring.inc')
RING_HOST = {'native_qwen4_'+name+'.m' for name in ('decode','ple_lookup','ple_runtime','ple_conv')}
LIB = 'libqwen4_native.dylib'
HOST = {'native_qwen4_' + suffix for suffix in
        ('cold.c', 'cold.h', 'route_layout.c', 'stage.m', 'decode.m')}


def inputs(prepare_shared=False, ple_ring=False):
    paths = ('build_mtp_packed.py', PATCH) + ((PREPARE,) if prepare_shared else ())
    if ple_ring:
        paths += (RING, *('mtp_joint/ple/'+n for n in RING_FILES))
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


def build(base, out, prepare_shared=False, ple_ring=False):
    if prepare_shared and ple_ring:
        raise ValueError('Both variants replace the same command schedule')
    if out == base or base in out.parents or out.exists():
        raise ValueError('Use a fresh directory outside the joint build')
    manifest = base/'build.json'
    original = digest(manifest)
    model, bundle = check(base, joint=True)
    doc = json.loads(manifest.read_bytes())
    variant = doc['variants'][build_mtp.ARM]
    recipe = inputs(prepare_shared, ple_ring)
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
        if digest(manifest) != original or inputs(prepare_shared, ple_ring) != recipe or inventory(src) != packed:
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
    args = parser.parse_args()
    build(args.base.resolve(strict=True), args.out.resolve(), args.prepare_shared, args.ple_ring)
