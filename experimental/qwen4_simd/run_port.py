"""Run one guarded native Qwen4 request with a 64-token binary prompt."""
import argparse
import json
import os
from pathlib import Path
import struct
import sys
import time

from build_port import HERE, ROOT, digest, inventory

sys.path.insert(0, str(ROOT))
import qwen4_lm5_guard as guard

LAUNCH_FREE_PERCENT = 50
ROUTER_MODES = ('stock', 'fast')


def add_router_option(parser):
    parser.add_argument('--router-mode', choices=ROUTER_MODES, default='stock',
                        help='Target expert router. Fast changes expert selection and may change outputs.')


def validate_router(mode):
    if mode not in ROUTER_MODES:
        raise ValueError('Expected stock or fast router')


def check_build(root, arm):
    meta = json.loads((root/'build.json').read_bytes())
    for name, sha in meta['inputs'].items():
        if Path(name).name != name or digest(HERE/name) != sha:
            raise ValueError('Build recipe changed')
    bundle = root/arm
    if meta['variants'][arm]['files'] != inventory(bundle):
        raise ValueError(f'Binary or shader changed in {bundle}')
    return Path(meta['model']), bundle


def wait_for_native_memory():
    consecutive = 0
    for attempt in range(31):
        if attempt:
            time.sleep(3)
        guard.check_lane()
        pressure, free = guard.system_state()
        consecutive = consecutive+1 if pressure == 1 and LAUNCH_FREE_PERCENT <= free <= 100 else 0
        if consecutive == 4:
            break
    else:
        raise RuntimeError(f'Need stable normal pressure and at least {LAUNCH_FREE_PERCENT}% free')


def run(root, arm, prompt, tokens, out, router_mode='stock'):
    validate_router(router_mode)
    model, bundle = check_build(root, arm)
    ids = struct.unpack('<64I', prompt.read_bytes())
    if max(ids) >= 248320:
        raise ValueError('Expected Qwen4 token IDs')
    os.environ['NATIVE_QWEN4_LM5_T1'] = '1'
    wait_for_native_memory()
    out.mkdir(parents=True, mode=0o700)
    local_prompt = out/'prompt.bin'
    local_prompt.write_bytes(struct.pack('<64I', *ids))
    guard.supervise([bundle/'native_qwen4','--tokens',str(tokens),'--router-mode',router_mode,model,bundle/'shaders',
                     local_prompt,out/'output.json',out/'first_logits.bin'], out/'guard.json')
    check_build(root, arm)
    result = json.loads((out/'output.json').read_bytes())
    if (result.get('router_mode') != router_mode or len(result['output_ids']) != tokens or result['profile_enabled'] is not False
            or result['reduce_tail'] is not True or (out/'first_logits.bin').stat().st_size != 248320*4):
        raise ValueError('Incomplete decode')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--arm', choices=('simd_pair','layer_cache','hclanes','attlanes','staged',
                        'bulk','tiles','adjusted','overlap','embed_row','hc_residual',
                        'compact_fragments','deferred','dense_loop','control'),default='simd_pair')
    parser.add_argument('--prompt',type=Path,required=True)
    parser.add_argument('--tokens',type=int,choices=(16,128),default=16)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',action='store_true',required=True)
    add_router_option(parser)
    args = parser.parse_args()
    run(args.build.resolve(),args.arm,args.prompt,args.tokens,args.out.resolve(),args.router_mode)
