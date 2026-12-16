"""Compare a packed three-row PLE run with the original joint reference."""
from check_mtp_packed import evidence, read, traffic
from build_mtp_packed import (HOST, RING_HOST, RING_FILES, LIB, HERE, check, digest,
                              inputs, require_delta)
from pathlib import Path
import argparse


def verify_schedule(lines, overlap):
    def records(key):
        return [line.split()[1:] for line in lines if line.startswith(key+' ')]
    plan = [(r[0], r[2]) for r in records('q4joint')]
    if not plan or [tuple(r) for r in records('q4ple_ring')] != plan:
        raise ValueError('Incomplete PLE commit history')
    expected = [[p, '3', '1'] for p, _ in plan] if overlap else []
    if records('q4pleread') != expected:
        raise ValueError('Unexpected PLE read schedule')
    positions = {p for p, _ in plan}
    if len(positions) != len(plan):
        raise ValueError('Duplicate verification start')
    actual = [r[:3] for r in records('q4parts') if r[0] in positions]
    if actual != [[p, str(layer), '3'] for p, _ in plan for layer in range(40)]:
        raise ValueError('Unexpected grouped routes')
    return plan


def compare(base, build, reference, candidate, overlap):
    if reference.samefile(candidate):
        raise ValueError('Use separate runs')
    for root in (base, build):
        check(root, joint=True)
    doc = read(build/'build.json')
    original = read(base/'build.json')
    if (doc.get('ple_ring') is not True or doc.get('prepare_shared') or
            doc['packed_inputs'] != inputs(False, True) or doc['verify_slots_per_layer'] != 28 or
            doc['stream'] != original['stream'] or doc['packed_base'] != digest(base/'build.json')):
        raise ValueError('Unexpected ring build')
    old, new = [item['variants']['mtp'] for item in (original, doc)]
    require_delta(old['files'], new['files'], {LIB})
    sources = new['sources'].copy()
    for name in RING_FILES:
        if sources.pop(name) != digest(HERE/'mtp_joint/ple'/name):
            raise ValueError('Changed PLE helper')
    require_delta(old['sources'], sources, HOST | RING_HOST)
    if evidence(reference) != evidence(candidate):
        raise ValueError('Changed output, warm state, router or draft counts')
    lines = (candidate/'worker.log').read_text().splitlines()
    plan = verify_schedule(lines, overlap)
    ref = (reference/'worker.log').read_text().splitlines()
    if plan != [(r[1], r[3]) for r in map(str.split, ref) if r and r[0]=='q4joint']:
        raise ValueError('Changed verification boundaries')
    _, misses, size = traffic(lines, True)
    print('Matched groups, staging misses and requested bytes', len(plan), misses, size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','build','reference','candidate'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--overlap', action='store_true')
    compare(**vars(parser.parse_args()))
