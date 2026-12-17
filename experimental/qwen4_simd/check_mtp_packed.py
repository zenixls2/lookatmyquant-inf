"""Compare the joint MTP worker with its packed expert cache variant."""
import argparse
from pathlib import Path
import re

from build_mtp_packed import check, digest, inputs, require_delta, HOST, LIB
from check_mtp_trellis import evidence, read


def traffic(lines, packed, *, per_layer=28):
    if per_layer not in (28, 32) or (not packed and per_layer!=28):
        raise ValueError('Unknown layer bank layout')
    slots = 40*per_layer if packed else 960
    slab = {28: 1264320512, 32: 1444937728}[per_layer]
    bank = [f'q4banks slots={per_layer} slab={slab}'] if packed else []
    if [l for l in lines if l.startswith('q4banks ')] != bank:
        raise ValueError('Unexpected layer bank sizes')
    records = [l for l in lines if l.startswith('qwen4_layer_cache ')]
    if len(records) != 1:
        raise ValueError('Expected one verifier cache')
    match = re.fullmatch(r'qwen4_layer_cache slots=(\d+) stride=1318912 hits=(\d+) misses=(\d+) bytes=(\d+)', records[0])
    if not match or int(match[1]) != slots:
        raise ValueError('Unexpected cache configuration')
    hits, misses, size = map(int, match.groups()[1:])
    parts = [list(map(int, l.split()[1:6])) for l in lines if l.startswith('q4parts ')]
    if (not parts or sum(r[3] for r in parts) != misses or sum(r[4] for r in parts) != size
            or hits + misses != sum(8*r[2] for r in parts)):
        raise ValueError('Inconsistent expert traffic')
    return parts, misses, size


def verify_prepared(lines, enabled):
    positions = [line.split()[1] for line in lines if line.startswith('q4joint ')]
    actual = [line for line in lines if line.startswith('q4record_next ')]
    expected = [f'q4record_next {pos} 37' for pos in positions] if enabled else []
    if actual != expected or (enabled and not positions):
        raise ValueError('Unexpected shared command preparation schedule')


def compare(base, build, reference, candidate):
    if reference.samefile(candidate):
        raise ValueError('Use independent requests')
    check(base, joint=True)
    check(build, joint=True)
    original = read(base/'build.json')
    doc = read(build/'build.json')
    prepared = doc.get('prepare_shared', False)
    if (type(prepared) is not bool or doc.get('packed_base') != digest(base/'build.json')
            or doc.get('packed_inputs') != inputs(prepared)
            or doc.get('verify_slots_per_layer') != 28 or doc['stream'] != original['stream']):
        raise ValueError('Packed build provenance mismatch')
    for key, allowed in [('sources', HOST), ('files', {LIB})]:
        require_delta(original['variants']['mtp'][key], doc['variants']['mtp'][key], allowed)
    a, b = evidence(reference), evidence(candidate)
    verify_prepared((candidate/'worker.log').read_text().splitlines(), prepared)
    for key in a:
        if a[key] != b[key]:
            raise ValueError('Mismatch in '+key)
    t, u = [traffic((p/'worker.log').read_text().splitlines(), packed)
            for p, packed in [(reference, False), (candidate, True)]]
    if (len(t[0]) != len(u[0]) or any(x[:3] != y[:3] or x[3] < y[3] or x[4] < y[4]
                                      for x,y in zip(t[0],u[0]))):
        raise ValueError('Changed verification schedule or increased read traffic')
    print(a['router_mode'], 'matched states, first logits, IDs and draft counts', a['counts'],
          'misses and requested bytes', t[1:], '->', u[1:])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','build','reference','candidate'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.base, args.build, args.reference, args.candidate)
