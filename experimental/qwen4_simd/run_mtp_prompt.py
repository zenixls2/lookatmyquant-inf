"""Run a guarded 64+128 request with the grouped prompt and verification kernels."""
import argparse
import json
import os
from pathlib import Path
import re

import build_mtp_packed as packed
import build_mtp_compact as compact
import run_mtp_warm as warm
from check_mtp_packed import traffic
from check_mtp_rtr4 import verify_events, verify_rotation, verify_schedule, verify_tiles


def verify_prompt(lines, enabled):
    def require(tag, expected):
        actual = [s for s in lines if s.startswith(tag+' ')]
        if actual != [tag+' '+item for item in expected]:
            raise ValueError('Unexpected '+tag+' schedule')

    groups = [f'{i} {min(8, 63-i)}' for i in range(0, 63, 8)]
    require('q4prompt_ple', groups if enabled else [])
    require('q4prompt_read', ['63 1'] if enabled else [])
    require('q4prompt_hc', ['1110 74' if enabled else '0 0'])
    require('q4warm_schedule', ['2520 320' if enabled else '2457 375'])
    require('q4tile', ['dispatches=408 projections=3213'])
    require('q4group', ['dispatches=216 projections=1701'])
    require('q4overlap', ['prefixes=266'])
    mode = 'F' if enabled else 'A'
    starts = [line.split()[1] for line in lines if line.startswith('q4joint ')]
    tiles = [f'{mode} {pos} 74' for pos in starts]
    if any(line.startswith('q4parts 189 0 2 ') for line in lines):
        tiles.append(f'{mode} 189 0')
    require('q4six', tiles)
    bulk, = [line for line in lines if line.startswith('q4bulk n=')]
    m = re.fullmatch(r'q4bulk n=63 width=8 groups=(\d+) hits=(\d+) misses=(\d+) bytes=(\d+)', bulk)
    if (not m or int(m[1]) != (320 if enabled else 375)
            or int(m[2])+int(m[3]) != 40*63*8 or int(m[4]) <= 0):
        raise ValueError('Invalid prompt expert counts')


def check_build(root):
    warm.check(root, joint=True)
    doc = json.loads((root/'build.json').read_bytes())
    if (doc.get('prompt_tiles') is not True or
            doc.get('packed_inputs') != packed.inputs(ple_ring=True, rtr4=True, route_event=True,
                                                      rotation=True, prompt_tiles=True)):
        raise ValueError('Use the matching --prompt-tiles export')
    if 'compact_inputs' in doc and doc['compact_inputs'] != compact.inputs():
        raise ValueError('Use the matching compact build without projected caching')


def verify(lines, enabled):
    warm.verify_head(lines, True)
    verify_prompt(lines, enabled)
    verify_events(lines, True)
    verify_rotation(lines, True)
    verify_tiles(lines, True, True)
    verify_schedule(lines, True)
    traffic(lines, True)


def run(root, weights, prompt, out, control=False, router_mode='stock'):
    check_build(root)
    flags = dict.fromkeys((*warm.FEATURES, 'Q4_FAST_ROT', 'Q4_PLE_RING', 'Q4_PLE_GROUP',
                          'Q4_ROUTE_EVENT', 'Q4_RTR4_VERIFY', 'Q4_RTR4_PROMPT'), '1')
    flags.update(Q4_JOINT_HEAD='4', Q4_PROMPT_TILES=None if control else '1')
    saved = {k: os.getenv(k) for k in (*flags, *warm.run_mtp.FLAGS, 'Q4_VERIFY_ROWS')}
    try:
        for key, value in flags.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        warm.run_mtp.run(root, weights, prompt, out, router_mode)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    verify((out/'worker.log').read_text().splitlines(), not control)
    check_build(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'weights', 'prompt', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu', action='store_true', required=True)
    parser.add_argument('--control', action='store_true', help='Disable fused HC and grouped prompt PLE')
    warm.run_mtp.add_router_option(parser)
    args = parser.parse_args()
    run(args.build.resolve(strict=True), args.weights.resolve(strict=True),
        args.prompt.resolve(strict=True), args.out.resolve(), args.control, args.router_mode)
