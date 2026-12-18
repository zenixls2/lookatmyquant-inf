"""Run one guarded request on the MTP export with tiled prompt history."""
import argparse
import json
import os
from pathlib import Path

import build_mtp_warm
import run_mtp

FEATURES = ('Q4_WARM_LOOP','Q4_WARM_PIPE','Q4_WARM_DIRECT')


def check(root,joint=False):
    doc = json.loads((root/'build.json').read_bytes())
    enabled = doc.get('joint')
    current = build_mtp_warm.inputs(enabled)
    previous = {**current,
                'run_mtp_warm.py': 'dcbd50557e8f75c9edf55a945795b6844e9ba5b721b7035ba3093f040f3a3a3b',
                'run_mtp.py': 'e7eac9a5e4c1bb4e6f0e60884452964181a200a665c0822fd03f1b6b99195ed5'}
    if type(enabled)!=bool or (joint and not enabled) or doc.get('warm_inputs') not in (current, previous):
        raise ValueError('Use the matching build_mtp_warm export')
    return run_mtp.check(root)


def verify_log(lines,control):
    schedule = '0 0' if control else '2457 375'
    tiles = '0 projections=0' if control else '408 projections=3213'
    for prefix, expected in [('q4warm_schedule ',schedule),('q4tile dispatches=',tiles),
                             ('q4group dispatches=','216 projections=1701')]:
        if [line for line in lines if line.startswith(prefix)] != [prefix+expected]:
            raise ValueError('Unexpected prompt work for '+prefix)


def verify_head(lines,joint):
    pos, groups = 64, 0
    for line in lines:
        if line.startswith('q4joint '):
            _, start, rows, keep, reused, _, _ = line.split()
            if (not joint or int(start)!=pos or rows!='4' or int(keep) not in (1,2,3)
                    or int(reused)!=int(groups>0) or pos>188):
                raise ValueError('Invalid three-position commit')
            pos += int(keep)
            groups += 1
        elif line.startswith('q4vocab '):
            if int(line.split()[1])!=pos or (joint and pos<=188):
                raise ValueError('Unexpected serial verification')
            pos += 1
    if pos not in (190,191) or bool(groups)!=joint:
        raise ValueError('Incomplete verification log')


def run(root,weights,prompt,out,control=False,joint=False,router_mode='stock'):
    check(root,joint)
    previous = dict(os.environ)
    try:
        os.environ.pop('Q4_JOINT_HEAD',None)
        if joint:
            os.environ['Q4_JOINT_HEAD']='4'
        for name in FEATURES:
            if control:
                os.environ.pop(name,None)
            else:
                os.environ[name] = '1'
        run_mtp.run(root,weights,prompt,out,router_mode)
    finally:
        for name in (*FEATURES,*run_mtp.FLAGS,'Q4_VERIFY_ROWS','Q4_JOINT_HEAD'):
            if name in previous:
                os.environ[name] = previous[name]
            else:
                os.environ.pop(name,None)
    lines = (out/'worker.log').read_text().splitlines()
    verify_log(lines,control)
    verify_head(lines,joint)
    check(root,joint)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('build','weights','prompt','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--gpu',action='store_true',required=True)
    parser.add_argument('--control',action='store_true',help='Run the original MTP prompt on this binary')
    parser.add_argument('--joint',action='store_true',help='Enable the four-row joint verifier on a compatible build')
    run_mtp.add_router_option(parser)
    args=parser.parse_args()
    run(args.build.resolve(strict=True),args.weights.resolve(strict=True),
        args.prompt.resolve(strict=True),args.out.resolve(),args.control,args.joint,args.router_mode)
