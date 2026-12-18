"""Compare grouped GDN, causal attention or eight-row hyperconnections with reference kernels."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import build_mtp_adaptive as build
import run_mtp_adaptive as runner


def hc_shader(src, shader, work):
    """Use the same embedded projection kernels as the reconstructed library."""
    text = (src/'native_qwen4_hc_project.m').read_text()
    parts = [json.JSONDecoder().raw_decode(part)[0]
             for part in text.split('text=[text stringByAppendingString:@')[1:]]
    if sum('kernel void q4_hc_four(' in part for part in parts) != 1 or sum(
            'kernel void q4_hc_oct(' in part for part in parts) != 1:
        raise ValueError('Missing reference or eight-row projection')
    path = work/'test.metal'
    path.write_text((shader/'qwen4_hc_project.metal').read_text() + '\n' + '\n'.join(parts))
    return path


def check(base, export, report, attention=False, hc8=False):
    model, bundle = build.check(export)
    doc = json.loads((export/'build.json').read_bytes())
    if doc.get('temporal_gdn') is not True or build.digest(base/'build.json') != doc['adaptive_parent']:
        raise ValueError('Use --temporal-gdn and its original prompt-tiles parent')
    if hc8 and (attention or doc.get('prompt_hc8') is not True):
        raise ValueError('Use --prompt-hc8 with the HC8 probe')
    build.prompt.check_build(base)
    expected = json.loads((base/'build.json').read_bytes())['variants'][build.mtp.ARM]['sources']
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = work/'src'
        with (work/'build.log').open('w') as log:
            mask = build.worker(work, model, log, overlap=True)
        build.target(src, mask, expected)
        build.mtp.apply(src, 'mtp_adaptive/concurrent/target.patch')
        shutil.copy2(build.ADAPTIVE/'concurrent/project.inc', src)
        build.add_overlap(src, 'target', build.OVERLAP_TARGET)
        build.mtp.apply(src, 'mtp_adaptive/concurrent/moe.patch')
        for name in ('shared.inc', 'router.inc'):
            shutil.copy2(build.ADAPTIVE/'concurrent'/name, src)
        build.mtp.apply(src, 'mtp_adaptive/concurrent/boundary.patch')
        shutil.copy2(build.ADAPTIVE/'concurrent/ple_rows.inc', src)
        build.add_ple_tiles(src)
        build.add_warm_chain(src)
        build.add_temporal(src)
        if doc.get('causal_rows'):
            build.add_causal(src, bundle)
        elif attention:
            raise ValueError('Use --causal-rows for the attention comparison')
        if doc.get('packed_draft'):
            build.mtp.apply(src, 'mtp_adaptive/packed_draft/target.patch')
        if doc.get('prompt_hc8'):
            build.add_prompt_hc8(src)
        if build.inventory(src) != doc['variants'][build.mtp.ARM]['sources']:
            raise ValueError('Probe sources differ from the export')
        units = [src/f'native_qwen4_{name}.m' for name in ('attn_bridge', 'gdn_pre', 'gdn_step', 'gdn_post')]
        test = build.ADAPTIVE/'temporal/test_state.m'
        shader = bundle/'shaders'
        if attention:
            units = [src/'native_qwen4_full_attention.m']
            test = build.ADAPTIVE/'causal/test_causal.m'
            shader = shader/'qwen4_full_attention.metal'
        compiler = ['clang']
        if hc8:
            units = []
            test = build.ADAPTIVE/'hc8/test_hc8.mm'
            shader = hc_shader(src, shader, work)
            compiler = ['clang++', '-std=c++17']
        exe = work/'state'
        subprocess.run(['xcrun', *compiler, '-O3', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                        '-I', src, test, *units,
                        '-framework', 'Metal', '-framework', 'Foundation', '-o', exe], check=True)
        runner.base.guard.supervise([exe, shader], report)
    build.check(export)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('--base', '--build', '--report'):
        parser.add_argument(flag, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--hc8', action='store_true', help='Compare eight-row and paired four-row HC projections')
    mode.add_argument('--attention', action='store_true', help='Compare causal attention and complete KV buffers')
    args = parser.parse_args()
    check(args.base.resolve(), args.build.resolve(), args.report.resolve(), args.attention, args.hc8)
