"""Compare two guarded requests on the same packed RTR4 export."""
import argparse
from pathlib import Path

import build_mtp_packed as build
from check_mtp_packed import evidence, read, traffic
from check_mtp_ring import verify_schedule


def verify_tiles(lines, verify, prompt):
    def records(tag):
        return [line.split()[1:] for line in lines if line.startswith(tag+' ')]

    starts = [r[0] for r in records('q4joint')]
    expected = [['0', '63', '192', '1512'] if prompt else ['0', '63', '0', '0']]
    expected += [[p, '3', '24', '72'] if verify else [p, '3', '0', '0'] for p in starts]
    # A two-row serial tail can follow the last full joint group.
    if any(r[2] == '2' for r in records('q4parts')):
        expected.append(['189', '2', '0', '0'])
    if not starts or records('q4rtr') != expected:
        raise ValueError('Unexpected RTR4 attention dispatches')


def verify_events(lines, enabled):
    positions = [line.split()[1] for line in lines if line.startswith('q4joint ')]
    rows = [line.split()[1:] for line in lines if line.startswith('q4event ')]
    expected = [(p, str(layer)) for p in positions for layer in range(3, 40)] if enabled else []
    if not positions or len(expected) != len(rows):
        raise ValueError('Unexpected event count')
    for mark, (row, pair) in enumerate(zip(rows, expected), 1):
        if (len(row) != 6 or tuple(row[:2]) != pair or row[2] != str(mark)
                or row[3] not in ('0', '1') or min(map(int, row[4:])) < 0):
            raise ValueError('Unexpected event order or timing')


def verify_rotation(lines, enabled):
    rows = [line.split()[1:] for line in lines if line.startswith('q4rotation ')]
    if any(len(r) != 2 or r[1] != str(int(enabled)) for r in rows):
        raise ValueError('Unexpected SIMD rotation mode')
    widths = sorted(int(r[0]) for r in rows)
    if widths != [512, 2048, 2048, 2048, 4096]:
        raise ValueError('Unexpected rotation pipelines')


def compare(base, root, reference, candidate, verify, prompt, event=False, rotation=False):
    if reference.samefile(candidate) or not (verify or prompt):
        raise ValueError('Compare a separate control with at least one enabled path')
    for path in (base, root):
        build.check(path, joint=True)
    doc, original = read(root/'build.json'), read(base/'build.json')
    ring, prepared = doc.get('ple_ring', False), doc.get('prepare_shared', False)
    if (doc.get('rtr4') is not True or doc.get('verify_slots_per_layer') != 28
            or doc.get('packed_base') != build.digest(base/'build.json')
            or doc.get('packed_inputs') != build.inputs(prepared, ring, True, event, rotation)
            or doc.get("rotation", False) is not rotation
            or doc.get("route_event", False) is not event
            or doc['stream'] != original['stream'] or (ring and prepared)):
        raise ValueError('Unexpected RTR4 build')
    old, new = [item['variants']['mtp'] for item in (original, doc)]
    build.require_delta(old['files'], new['files'], {build.LIB})
    sources = new['sources'].copy()
    allowed = build.HOST | build.RTR4_HOST
    if rotation:
        allowed.add(build.ROTATION_HOST)
    if ring:
        allowed |= build.RING_HOST
        for name in build.RING_FILES:
            if sources.pop(name, None) != build.digest(build.HERE/'mtp_joint/ple'/name):
                raise ValueError('Changed PLE helper')
    build.require_delta(old['sources'], sources, allowed)
    if evidence(reference) != evidence(candidate):
        raise ValueError('Changed outputs, prompt states, router or proposal counts')
    control, tiled = [(p/'worker.log').read_text().splitlines() for p in (reference, candidate)]
    if rotation:
        verify_rotation(control, False)
        verify_rotation(tiled, True)
    verify_tiles(control, verify and (event or rotation), prompt and (event or rotation))
    verify_events(control, False)
    verify_events(tiled, event)
    if event and not any(line.startswith('q4ple_ring ') for line in control):
        raise ValueError('Event comparison requires the ring schedule')
    verify_tiles(tiled, verify, prompt)
    if traffic(control, True) != traffic(tiled, True):
        raise ValueError('Changed per-layer traffic')
    if ring and any(s.startswith('q4ple_ring ') for s in control+tiled):
        overlap = any(s.startswith('q4pleread ') for s in control)
        if verify_schedule(control, overlap) != verify_schedule(tiled, overlap):
            raise ValueError('Changed PLE commits')
    print('Matched RTR4 schedules, warm states, first logits, outputs and traffic')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'build', 'reference', 'candidate'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--prompt', action='store_true')
    parser.add_argument('--route-event', action='store_true',
                        help='Compare event off vs on with identical RTR4 flags')
    parser.add_argument('--simd-rotation', action='store_true',
                        help='Compare original and SIMD rotations with identical RTR4 flags')
    args = parser.parse_args()
    compare(args.base, args.build, args.reference, args.candidate, args.verify, args.prompt, args.route_event, args.simd_rotation)
