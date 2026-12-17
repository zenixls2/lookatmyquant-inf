"""Serial native T1 reduction-tail experiment. First screen, then ABBA/BAAB."""
import argparse
import sys
import hashlib
import json
from pathlib import Path
from statistics import mean

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.benchmarks import bench_qwen4_standalone as bench


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(build, model, parity_dir, directory, confirm=None):
    shaders = build / 'shaders'
    binaries = {'A': build / 'native_qwen4_control', 'B': build / 'native_qwen4'}
    def fingerprint():
        return dict(model=str(model.resolve()), reference=digest(bench.REFERENCE),
                    binaries={key: digest(path) for key, path in binaries.items()},
                    libraries={key: bench.library_digest(path, key == 'B', False)
                               for key, path in binaries.items()},
                    shaders={p.name: digest(p) for p in sorted(shaders.glob('*.metal*'))},
                    parity=digest(parity_dir / 'summary.json'))
    identity = fingerprint()
    if not identity['shaders'] or len(set(identity['binaries'].values())) != 2:
        raise ValueError('Missing shaders or identical executables')
    ref = bench.parity.load(bench.REFERENCE)
    if (ref.get('router') != 'stock' or ref.get('capacity') != 192
            or ref.get('exact_output_match') is not True):
        raise ValueError('Expected stock 64+128 reference')
    tokens, orders = (16, ['AB']) if confirm is None else (128, ['ABBA', 'BAAB'])
    if confirm is not None:
        short = bench.parity.load(confirm / 'summary.json')
        if (short.get('identity') != identity or short.get('orders') != ['AB']
                or short.get('exact_ids') != 32 or short.get('change_percent', 0) <= 0):
            raise ValueError('Need a promising matched 16-output screen for this build')
    directory.mkdir()
    arms = {'A': [], 'B': []}
    guards, changes = [], []
    first = None
    for order in orders:
        block = {'A': [], 'B': []}
        for arm in order:
            out = directory / f'{arm}{len(arms[arm])}'
            if fingerprint() != identity:
                raise ValueError('Experiment inputs changed')
            report = bench.run(binaries[arm], model, shaders, out, parity_dir=parity_dir,
                               first_logits=True, tokens=tokens, reduce_tail=arm=='B')
            if fingerprint() != identity:
                raise ValueError('Experiment inputs changed during decode')
            logits = digest(out / 'first_logits.bin')
            if first is None:
                first = logits
            if first != logits or (confirm is not None and logits != short['first_logits_sha256']):
                raise ValueError('First full-vocabulary logits differ')
            guards.append(report['memory_guard'])
            arms[arm].append(report['decode_tps'])
            block[arm].append(report['decode_tps'])
        changes.append(100*(mean(block['B'])/mean(block['A'])-1))
    a, b = mean(arms['A']), mean(arms['B'])
    result = dict(identity=identity, orders=orders, tokens=tokens, rates=arms,
                  diagnostic_only=tokens==16, standalone_native=True,
                  control_tps=a, candidate_tps=b, change_percent=100*(b/a-1),
                  order_changes_percent=changes, first_logits_sha256=first,
                  exact_ids=len(guards)*tokens, guards_passed=len(guards),
                  peak_bytes=max(g['peak_sampled_footprint_bytes'] for g in guards),
                  minimum_free_percent=min(g['minimum_free_percent'] for g in guards),
                  quality_qualified=False, unsloth_parity_established=False)
    with (directory / 'summary.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'model', 'parity_dir', 'directory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--confirm', type=Path, help='Successful short screen directory')
    print(json.dumps(experiment(**vars(parser.parse_args())), indent=2))
