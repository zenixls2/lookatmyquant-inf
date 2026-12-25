"""Guarded standalone 64+16 screen. Run only after numerical parity."""
import argparse
import sys
import hashlib
import json
import math
import os
from pathlib import Path
import struct

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import qwen4_lm5_guard as guard
import run_native_parity as parity

REFERENCE = Path.home() / 'kv-cache-validation/qwen4-lm5-t1-abba-v1/candidate0.json'
VOCAB = 248320
EXPERIMENTS = ('FUSED_GDN', 'FUSE_EXPERT_MID', 'GATHER_QMV', 'GATHER_QMM',
               'GQA_TILED', 'SDPA_2PASS', 'DEVICE_MV')


def active_kernels():
    return [name for name in EXPERIMENTS if os.getenv('NATIVE_QWEN4_'+name) == '1']


def library_digest(executable, reduce_tail, profile):
    variant = '_profile' if profile else '' if reduce_tail else '_control'
    library = executable.parent / f'libqwen4_native{variant}.dylib'
    return hashlib.sha256(library.read_bytes()).hexdigest()


def shader_digests(shaders):
    result = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(shaders.glob('*.metal*'))}
    if not result:
        raise ValueError('Missing shader bundle')
    return result


def ids(values, size):
    if (not isinstance(values, list) or len(values) != size
            or any(type(i) is not int or not 0 <= i < VOCAB for i in values)):
        raise ValueError(f'Expected {size} valid token IDs')
    return values


def validate(result, expected, tokens=16):
    if not isinstance(result, dict) or result.get('standalone_native') is not True:
        raise ValueError('Expected standalone native output')
    if tokens not in (16, 128) or ids(result.get('output_ids'), tokens) != expected:
        raise ValueError('Output differs from reference token IDs')
    count = result.get('measured_decode_tokens')
    seconds = result.get('decode_seconds')
    if (type(count) is not int or count != tokens-1 or type(seconds) not in (int, float)
            or not 0 < seconds < math.inf or not math.isfinite(count / seconds)):
        raise ValueError('Invalid decode timing')
    return count / seconds


def validate_parity(directory, model):
    if directory.is_symlink() or not model.is_dir():
        raise ValueError('Invalid parity or model directory')
    summary = parity.load(directory / 'summary.json')
    commands = summary['commands']
    # Reconstruct the runner's plan with its recorded fixture/config choices.
    args = argparse.Namespace(output=directory.absolute(), model=model.resolve(),
                              upstream=commands['gu_input'][3],
                              fixtures=Path(commands['cold_encode'][-2]),
                              config=commands['lm5'][-2])
    plan = dict(parity.plan(args))
    parity.expect(list(commands), list(plan), 'component order')
    parity.expect(summary, dict(completed=True, validated=list(plan), commands=commands),
                  'parity summary')
    reports = {}
    for name, expected in plan.items():
        cmd = commands[name]
        if not isinstance(cmd, list) or not all(isinstance(s, str) for s in cmd):
            raise ValueError(f'Invalid command for {name}')
        if expected[4] == str(args.model):
            recorded = Path(cmd[4])
            if not recorded.is_absolute() or not recorded.samefile(model):
                raise ValueError(f'Wrong model for {name}')
            expected[4] = cmd[4]
        parity.expect(cmd[1:], expected[1:], name + ' command')
        component = directory / name
        if component.is_symlink():
            raise ValueError(f'Linked parity component: {name}')
        parity.validate_guard(parity.load(component / 'guard.json'))
        report = parity.load(component / 'parity.json')
        # Archived evidence can be read without installing its original MLX.
        # All components of one suite must still share the same oracle version.
        if name == 'gu_input':
            mlx = report['mlx']
        parity.validate(name, report, mlx=mlx)
        reports[name] = report
        if name == 'project_layer3_39':
            for side in ('gu', 'dn'):
                if report[side]['fixture_sha256'] == reports['project_layer0'][side]['fixture_sha256']:
                    raise ValueError(f'Repeated {side} projection fixture')
        if name.startswith('routed_moe'):
            stock = reports['stock_router']['cases']['stock']['reference_ids']
            parity.expect(report['runs'][0]['ids'], stock, 'router/dispatch selection')
        if name.endswith('_tail'):
            for key in ('runs', 'cold_end'):
                parity.expect(report[key], reports[name[:-5]][key], 'tail vs separate ' + key)
    return dict(mlx=mlx, upstream_revision=parity.cold.REVISION)


def run(executable, model, shaders, directory, *, parity_dir, first_logits=False,
        tokens=16, reduce_tail=True, profile=False, router_mode='stock', fast_reference=None,
        elide_prefill=False):
    if tokens not in (16, 128) or (profile and tokens != 16):
        raise ValueError('Unsupported screen length')
    oracle = validate_parity(parity_dir, model)
    kernels = active_kernels()
    if len(kernels) > 1:
        raise ValueError('Screen one experimental kernel at a time')
    if router_mode not in ('stock', 'fast') or (router_mode == 'fast') != (fast_reference is not None):
        raise ValueError('Only fast routing requires --fast-reference with matching native IDs')
    reference_path = fast_reference if router_mode == 'fast' else REFERENCE
    reference = parity.load(reference_path)
    if reference.get('router_mode', reference.get('router', 'stock')) != router_mode:
        raise ValueError('Reference router mode mismatch')
    prompt = ids(reference['prompt_ids'], 64)
    expected = ids(reference['output_ids'][:tokens], tokens)
    # check_lane rejects qwen4_full_quality.py and qwen4_corpus_worker.py;
    # supervise repeats this check under the exclusive lock and during decode.
    guard.check_lane()
    identity = library_digest(executable, reduce_tail, profile)
    shader_identity = shader_digests(shaders)
    directory.mkdir()
    prompt_bin = directory / 'prompt.bin'
    output = directory / 'output.json'
    logits = directory / 'first_logits.bin'
    with prompt_bin.open('xb') as f:
        f.write(struct.pack('<64I', *prompt))
    command = [executable.absolute(), model, shaders, prompt_bin, output]
    if elide_prefill:
        command.insert(1, '--elide-prefill')
    if tokens == 128:
        command[1:1] = ['--tokens', '128']
    if router_mode == 'fast':
        command[1:1] = ['--router-mode', router_mode]
    if first_logits:
        command.append(logits)
    guard.supervise(command, directory / 'guard.json')
    if identity != library_digest(executable, reduce_tail, profile):
        raise ValueError('Decoder library changed during screen')
    if shader_identity != shader_digests(shaders):
        raise ValueError('Shader bundle changed during screen')
    memory_guard = parity.load(directory / 'guard.json')
    parity.validate_guard(memory_guard)
    result = parity.load(output)
    if result.get('elide_prefill', False) is not elide_prefill:
        raise ValueError('Prefill mode mismatch')
    seconds = result.get('prompt_seconds')
    if (elide_prefill or seconds is not None) and (
            type(seconds) not in (float, int) or not 0 < seconds < math.inf):
        raise ValueError('Invalid prompt timing')
    if result.get('router_mode', 'stock') != router_mode:
        raise ValueError('Decoder router mode mismatch')
    if result.get('reduce_tail') is not reduce_tail or result.get('profile_enabled') is not profile:
        raise ValueError('Unexpected compiled benchmark variant')
    tps = validate(result, expected, tokens)
    if first_logits:
        if (logits.stat().st_size != VOCAB * 4
                or any(not math.isfinite(x) for x, in struct.iter_unpack('<f', logits.read_bytes()))):
            raise ValueError('Invalid first logits')
    report = dict(reference=str(reference_path), router_mode=router_mode, prompt_ids=prompt, output_ids=expected,
                  parity_dir=str(parity_dir.absolute()), parity_oracle=oracle, model=str(model.resolve()),
                  diagnostic_only=tokens==16, memory_guard=memory_guard,
                  elide_prefill=elide_prefill, prompt_seconds=seconds,
                  reduce_tail=reduce_tail, profile_enabled=profile, library_sha256=identity,
                  shaders_sha256=shader_identity, experimental_kernels=kernels,
                  timing_scope='synchronous-in-process-token-availability-not-http',
                  exact_output_match=True, standalone_native=True, measured_decode_tokens=tokens-1,
                  decode_seconds=result['decode_seconds'], decode_tps=None if profile else tps)
    with (directory / 'report.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('executable', 'model', 'shaders', 'directory'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--router-mode', choices=('stock', 'fast'), default='stock')
    parser.add_argument('--fast-reference', type=Path,
                        help='Native fast-router JSON with router_mode, prompt_ids and output_ids')
    parser.add_argument('--first-logits', action='store_true')
    parser.add_argument('--elide-prefill', action='store_true',
                        help='Skip the final MoE and head for the first 63 known prompt tokens')
    parser.add_argument('--profile', action='store_true', help='Instrumented diagnostic, no throughput credit')
    parser.add_argument('--parity-dir', required=True, type=Path,
                        help='Completed run_native_parity output directory')
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
