"""Check the LM5-only build delta and two matching joint MTP requests."""
import argparse
from pathlib import Path

import build_mtp_prefetch as build
from check_mtp_trellis import evidence, read


def verify(base, root, reference, candidate):
    _, old = build.check(base, joint=True)
    _, new = build.check(root, joint=True)
    doc = read(root/'build.json')
    parent = read(base/'build.json')
    if (doc.get('prefetch_inputs') != build.inputs()
            or doc.get('prefetch_base') != build.digest(base/'build.json')
            or doc['stream'] != parent['stream'] or doc['model'] != parent['model']):
        raise ValueError('Different worker, model or build inputs')
    a = parent['variants'][build.ARM]['files']
    b = doc['variants'][build.ARM]['files']
    shader = build.KEY+'.metal'
    if (a.keys() != b.keys() or {k for k in a if a[k] != b[k]} != {shader, shader+'lib'}
            or (new/shader).read_text() != build.expand(old/shader)):
        raise ValueError('Expected only the expanded LM5 verifier')
    if reference.samefile(candidate):
        raise ValueError('Use independent request directories')
    first, second = evidence(reference), evidence(candidate)
    for key in first:
        if first[key] != second[key]:
            raise ValueError('Mismatch in '+key)

    def work(d):
        rows = (d/'worker.log').read_text().splitlines()
        gemm, = [line.split() for line in rows if line.startswith('q4gemm ')]
        if gemm[1] != '1' or int(gemm[2]) <= 0 or int(gemm[2]) != int(gemm[3])+int(gemm[4]):
            raise ValueError('Expected the mixed-shape verifier')
        return (gemm, [r.split()[:5] for r in rows if r.startswith('q4joint ')],
                [r for r in rows if r.startswith(('q4bulk ', 'qwen4_layer_cache '))],
                [r.split()[:6] for r in rows if r.startswith('q4parts ')])

    if work(reference) != work(candidate):
        raise ValueError('Different verifier schedule or expert traffic')
    print('Matched prompt states, first logits, 128 outputs, verifier schedule and expert traffic')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'build', 'reference', 'candidate'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    verify(args.base, args.build, args.reference, args.candidate)
