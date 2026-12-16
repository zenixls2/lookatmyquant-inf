"""Compare two guarded MTP requests with the same input and draft policy."""
import argparse
import json
from pathlib import Path

import build_mtp_trellis as build
import run_mtp_warm as runner


def read(path):
    return json.loads(path.read_bytes())


def evidence(folder):
    guard = read(folder/'guard.json')
    if (not guard['completed'] or guard['minimum_free_percent']<guard['free_floor_percent']
            or guard['peak_sampled_footprint_bytes']>=guard['stop_bytes']):
        raise ValueError('Incomplete or interrupted run')
    prompt = (folder/'prompt.bin').read_bytes()
    row = read(folder/'result.json')
    if row['prompt_ids']!=runner.run_mtp.prompt_ids(prompt):
        raise ValueError('Inconsistent prompt')
    lines = (folder/'worker.log').read_text().splitlines()
    # Archived results before router selection were always stock.
    mode = row.get('router_mode', 'stock')
    runner.run_mtp.validate_router(mode)
    expected = [f'q4router {mode}'] if 'router_mode' in row else []
    if [line for line in lines if line.startswith('q4router ')] != expected:
        raise ValueError('Inconsistent router mode')
    runner.verify_log(lines,False)
    runner.verify_head(lines,True)
    hashes = [s.split()[1:] for s in lines if s.startswith('q4warm ')]
    logits = (folder/'first_logits.bin').read_bytes()
    ids = row['output_ids']
    counts = [row[k] for k in ('rounds','accepted','offered')]
    if ([int(h[0]) for h in hashes]!=list(range(64)) or len(logits)!=248320*4
            or len(ids)!=128 or row['timed_decode_forwards']!=127
            or counts[0]+counts[1]!=127
            or [s for s in lines if s.startswith('q4served ')]!=['q4served '+' '.join(map(str,counts))]):
        raise ValueError('Missing outputs or inconsistent draft counters')
    return dict(router_mode=mode, prompt=prompt, states=hashes, logits=logits, ids=ids, counts=counts)


def compare(root,reference,candidate):
    if reference.samefile(candidate):
        raise ValueError('Supply independent run directories')
    runner.check(root,True)
    if read(root/'build.json').get('trellis_inputs')!=build.inputs():
        raise ValueError('Trellis build and recipe differ')
    a,b = evidence(reference),evidence(candidate)
    for key in a:
        if a[key]!=b[key]:
            raise ValueError('Mismatch in '+key)
    print('Matched 64 prompt states, 248320 first logits, 128 IDs and draft counts',a['counts'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build','reference','candidate'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    compare(args.build,args.reference,args.candidate)
