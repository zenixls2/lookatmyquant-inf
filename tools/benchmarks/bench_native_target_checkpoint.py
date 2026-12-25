"""Prepare and run standalone Metal checkpoint decode benchmarks (no MLX runtime)."""
import argparse
import sys
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from build_native_target_checkpoint import build, DEFAULT_CHECKPOINT, ROOT
from tools.benchmarks.bench_inkling_inference import checkpoint_info


DEFAULT_KERNEL_CONFIG = ROOT / 'native_kernel_config.json'


def default_checkpoint():
    local = ROOT / 'models' / 'Inkling-2-Mini-LookAtMyQuant-3.9GB'
    return local if (local / 'head_packed.safetensors').is_file() else DEFAULT_CHECKPOINT


def benchmark_environment(profile, config=None):
    env = os.environ.copy()
    if profile == 'optimized':
        defaults = json.loads(DEFAULT_KERNEL_CONFIG.read_text())
        if config is not None:
            overrides = json.loads(config.read_text())
            if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
                raise ValueError('unknown kernel configuration option')
            defaults.update(overrides)
        for name, value in defaults.items():
            allowed = {
                'NATIVE_DECODER_RMS_REGISTER_CACHE': ('0', '1', 'mlx'),
                'NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD': ('0', '1', '2'),
                'NATIVE_METAL_CONV_PROJECT_SIMD': ('0', '1', '2', '3'),
            }.get(name, ('0', '1'))
            if value not in allowed:
                raise ValueError(f'invalid kernel setting {name}: {value!r}')
            if config is not None:
                env[name] = value
            else:
                env.setdefault(name, value)
    flags = {name: value for name, value in env.items() if name.startswith(
        ('NATIVE_DECODER_', 'NATIVE_METAL_', 'NATIVE_TARGET_', 'NATIVE_DFLASH2_', 'NATIVE_SSD_'))}
    return env, flags


def load_reference(path, checkpoint):
    """Import tensor step fixtures or native/MLX benchmark JSON."""
    if path.suffix not in ('.npz', '.safetensors'):
        report = json.loads(path.read_text())
        if isinstance(report, list):
            report = report[0]
        if 'prompt_token_ids' in report:
            info = checkpoint_info(checkpoint)
            for key in ('config_sha256', 'packed_shards'):
                if report.get(key) and report[key] != info[key]:
                    raise ValueError(f'reference checkpoint mismatch: {key}')
            runs = report['runs']
            baseline = next((runs[k] for k in ('fresh', 'serial', 'fp16') if runs.get(k)), None)
            if not baseline:
                raise ValueError('reference has no fresh, serial or fp16 run')
            return {'prompt_ids': report['prompt_token_ids'], 'output_ids': baseline[0]['tokens'],
                    'loop_passes': report.get('loop_passes', 0),
                    'shared_loop_kv': report.get('shared_loop_kv', False)}
        if 'runs' in report:
            runs = report['runs']
            runs = runs[0]
            if 'output_ids' not in runs:
                raise ValueError('reference run has no output_ids')
            return {'prompt_ids': report['prompt_ids'], 'output_ids': runs['output_ids']}
        return report
    import numpy as np  # export only; never imported by the native executable
    if path.suffix == '.safetensors':
        from safetensors import safe_open
        reader = safe_open(str(path), framework='numpy')
    else:
        reader = np.load(path, allow_pickle=False)
    with reader as ref:
        if path.suffix == '.safetensors':
            tensor = ref.get_tensor
            metadata = (ref.metadata() or {}).get('metadata_json')
        else:
            tensor = ref.__getitem__
            metadata = None
        meta = json.loads(metadata or tensor('metadata_json').tobytes())
        if meta['schema_version'] != 1 or meta['loop_passes'] < 1:
            raise ValueError('unsupported reference schema or loop passes')
        if meta['config_sha256'] != hashlib.sha256((checkpoint / 'config.json').read_bytes()).hexdigest():
            raise ValueError('reference checkpoint mismatch')
        prompt, teacher, expected = [], [], []
        position = 0
        for index, step in enumerate(meta['steps']):
            name = step['name']
            ids = tensor(name + '/token_ids')
            picks = tensor(name + '/argmax')
            if (ids.ndim != 1 or not ids.size or ids.dtype != np.int32 or
                    picks.shape != ids.shape or step['start_position'] != position or
                    step['end_position'] != position + ids.size):
                raise ValueError('invalid reference steps')
            position += ids.size
            if index == 0:
                prompt = ids.tolist()
                expected.append(int(picks[-1]))
            else:
                teacher.extend(ids.tolist())
                expected.extend(picks.tolist())
        return {'prompt_ids': prompt, 'decode_ids': teacher, 'output_ids': expected,
                'loop_passes': meta['loop_passes'], 'shared_loop_kv': meta['shared_loop_kv']}


def specification(reference, mode, tokens, context, width, prefill_width, profile_stages=False):
    prompt = reference['prompt_ids']
    expected = reference.get('output_ids', [])[:tokens]
    teacher = reference.get('decode_ids', expected[:-1])[:tokens-1]
    for ids in (prompt, expected, teacher):
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 2**31 for i in ids):
            raise ValueError('invalid token IDs')
    if not prompt or tokens < 1 or context < max(len(prompt) + tokens - 1, width, prefill_width) or context >= 2**32:
        raise ValueError('invalid prompt, token count or context')
    if mode == 'teacher' and len(teacher) != tokens-1:
        raise ValueError('teacher mode requires tokens-1 decode IDs')
    if expected and len(expected) != tokens:
        raise ValueError('expected outputs must cover the requested token count')
    return dict(prompt_ids=prompt, output_ids=expected, decode_ids=teacher, mode=mode,
                tokens=tokens, context=context, width=width, prefill_width=prefill_width,
                loop_passes=reference.get('loop_passes', 0),
                shared_loop_kv=reference.get('shared_loop_kv', False),
                profile_stages=profile_stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=default_checkpoint(),
                        help='Packed Safetensors or NPZ directory (default: %(default)s)')
    parser.add_argument('--upstream', type=Path, default=Path.home() / 'src/lookatmyquant')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--runtime-config', type=Path,
                        help='Native SSD/drafter policy JSON (separate from kernel arithmetic)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--reference', type=Path, help='MLX/native JSON, Safetensors or NPZ reference')
    source.add_argument('--reference-cache', type=Path,
                        help='Use cached quality reference tokens as teacher inputs')
    source.add_argument('--prompt-ids', type=int, nargs='+')
    parser.add_argument('--mode', choices=('teacher', 'greedy'), default='greedy')
    parser.add_argument('--tokens', type=int)
    parser.add_argument('--context', type=int)
    parser.add_argument('--preset', type=int, choices=(128, 1088))
    parser.add_argument('--width', type=int, choices=(1, 8), default=1)
    parser.add_argument('--prefill-width', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--output', type=Path, required=True)
    profiling = parser.add_mutually_exclusive_group()
    profiling.add_argument('--profile-stages', action='store_true',
                        help='diagnostic Metal encoder timestamp counters')
    profiling.add_argument('--profile-decode-only', action='store_true',
                        help='collect stage counters only during single-token decode')
    profiling.add_argument('--profile-verification-regions', action='store_true',
                        help='profile batched regions and first recurrent row during decode')
    profiling.add_argument('--no-profile', action='store_true',
                        help='disable stage timestamp counters (default); retain command timing')
    parser.add_argument('--full-logits', type=Path, help='Teacher-only FP32 .npy logits for every input position')
    parser.add_argument('--visit-trace', type=Path, help='Teacher-only raw FP32 per-visit roots for every input position')
    parser.add_argument('--dflash2-checkpoint', type=Path)
    parser.add_argument('--dspark-checkpoint', type=Path)
    parser.add_argument('--dspark-coreml-backbone', type=Path)
    parser.add_argument('--dspark-coreml-markov', type=Path)
    parser.add_argument('--dspark-coreml-capacity', type=int, default=0)
    parser.add_argument('--dflash2-backend', choices=('cpu', 'metal-bf16', 'metal-q4'), default='cpu')
    parser.add_argument('--kernel-profile', choices=('optimized', 'legacy'), default='optimized',
                        help='optimized benchmark defaults (explicit environment overrides win); legacy inherits flags only')
    parser.add_argument('--kernel-config', type=Path,
                        help='JSON kernel settings, overriding inherited environment for listed options')
    parser.add_argument('--ssd-dir', type=Path, help='Opt into experimental SSD-backed global KV history')
    parser.add_argument('--ssd-sink-tokens', type=int, help='Historical sink tokens (rounded up to pages)')
    parser.add_argument('--ssd-recent-pages', type=int, help='Additional recent historical pages of eight tokens')
    parser.add_argument('--ssd-read-workers', type=int, help='Parallel archive read workers (1–32)')
    parser.add_argument('--ssd-resident-recent', action='store_true',
                        help='Keep the selected recent SSD history in a bounded GPU ring')
    parser.add_argument('--ssd-retain-sink', action='store_true',
                        help='Retain sink pages between resident-recent commands')
    parser.add_argument('--ssd-speculative-prefetch', action='store_true',
                        help='Overlap committed SSD history reads with DSpark/DFlash2 drafting')
    parser.add_argument('--ssd-prefetch-validation', action='store_true',
                        help='Teacher-only async staging diagnostic for full-logit parity (no drafting overlap)')
    parser.add_argument('--ssd-feature-prefetch', action='store_true',
                        help='Experimental advisory ranked-page reads from future draft features')
    parser.add_argument('--ssd-feature-observe', action='store_true',
                        help='Feature-prefetch control: same bounded capture/bank/cache without predictions')
    parser.add_argument('--ssd-feature-replay', action='store_true',
                        help='Diagnostic synchronous frozen-query replay; not end-to-end throughput')
    parser.add_argument('--draft-background', action='store_true',
                        help='Use a fixed native worker and separate drafter Metal queue')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--skip-build', action='store_true')
    args = parser.parse_args()
    if args.ssd_feature_replay and not args.ssd_feature_prefetch:
        parser.error('--ssd-feature-replay requires --ssd-feature-prefetch')
    if args.ssd_feature_replay and args.ssd_dir is None:
        parser.error('--ssd-feature-replay requires --ssd-dir')
    if args.draft_background and not (args.dspark_checkpoint or args.dflash2_checkpoint):
        parser.error('--draft-background requires DSpark or DFlash2')
    if args.kernel_config and args.kernel_profile == 'legacy':
        parser.error('--kernel-config requires the optimized kernel profile')
    if args.dflash2_checkpoint and (args.mode != 'greedy' or args.width != 8):
        parser.error('--dflash2-checkpoint requires greedy mode and --width 8')
    if args.dspark_checkpoint and (args.dflash2_checkpoint or args.mode != 'greedy' or args.width != 8):
        parser.error('--dspark-checkpoint requires greedy mode, --width 8, and no DFlash2 checkpoint')
    if args.dspark_coreml_backbone and (not args.dspark_checkpoint or args.dspark_coreml_capacity <= 0):
        parser.error('--dspark-coreml-backbone requires DSpark and a positive --dspark-coreml-capacity')
    if args.dspark_coreml_markov and not args.dspark_checkpoint:
        parser.error('--dspark-coreml-markov requires DSpark')
    if args.dflash2_backend != 'cpu' and not args.dflash2_checkpoint:
        parser.error('--dflash2-backend requires --dflash2-checkpoint')
    if args.ssd_speculative_prefetch and not (args.dspark_checkpoint or args.dflash2_checkpoint):
        parser.error('--ssd-speculative-prefetch requires DSpark or DFlash2')
    if args.ssd_prefetch_validation and args.mode != 'teacher':
        parser.error('--ssd-prefetch-validation requires teacher mode')
    if (args.ssd_feature_prefetch or (args.ssd_feature_observe and args.mode != 'teacher')) and not (args.dspark_checkpoint or args.dflash2_checkpoint):
        parser.error('SSD feature experiments require DSpark or DFlash2')
    if (args.ssd_feature_prefetch or args.ssd_feature_observe) and args.ssd_speculative_prefetch:
        parser.error('feature and window prefetch experiments must run separately')
    if args.ssd_feature_prefetch and (args.profile_stages or args.profile_decode_only or args.profile_verification_regions):
        parser.error('feature prefetch requires an unprofiled run')
    if args.reference_cache and args.mode != 'teacher':
        parser.error('--reference-cache requires teacher mode')
    if args.full_logits and (args.mode != "teacher" or args.prepare_only):
        parser.error("--full-logits requires teacher execution")
    if args.visit_trace and (args.mode != "teacher" or args.prepare_only):
        parser.error("--visit-trace requires teacher execution")
    if args.visit_trace and args.full_logits and args.visit_trace.resolve() == args.full_logits.resolve():
        parser.error("trace and logits paths must differ")
    if args.preset and (args.tokens or args.context):
        parser.error('--preset sets both tokens and context')
    if not args.preset and not (args.tokens and args.context):
        parser.error('provide --preset or both --tokens and --context')
    checkpoint = args.checkpoint.expanduser().resolve()
    ref = load_reference(args.reference, checkpoint) if args.reference else {'prompt_ids': args.prompt_ids or [371, 151451, 149879, 151194, 149884]}
    if args.reference_cache:
        identity = json.loads((args.reference_cache / 'identity.json').read_text())
        ids = identity['tokens']
        if identity.get('schema') != 1 or len(ids) < 2:
            raise ValueError('invalid cached quality reference identity')
        ref = {'prompt_ids': ids[:1], 'decode_ids': ids[1:-1], 'shared_loop_kv': True}
    spec = specification(ref, args.mode, args.preset or args.tokens,
                         args.preset + 64 if args.preset else args.context,
                         args.width, args.prefill_width, args.profile_stages or args.profile_decode_only
                          or args.profile_verification_regions)
    if args.runtime_config:
        spec['runtime_config'] = str(args.runtime_config.expanduser().resolve())
    if args.profile_decode_only or args.profile_verification_regions:
        spec['profile_decode_only'] = True
    if args.profile_verification_regions:
        spec['profile_verification_regions'] = True
    if args.dflash2_checkpoint:
        spec['dflash2_checkpoint'] = str(args.dflash2_checkpoint.expanduser().resolve())
        spec['dflash2_backend'] = args.dflash2_backend
    if args.dspark_checkpoint:
        spec['dspark_checkpoint'] = str(args.dspark_checkpoint.expanduser().resolve())
    if args.draft_background:
        spec['draft_background'] = True
    if args.ssd_speculative_prefetch:
        spec['ssd_speculative_prefetch'] = True
    if args.ssd_prefetch_validation:
        spec['ssd_prefetch_validation'] = True
    if args.ssd_feature_prefetch:
        spec['ssd_feature_prefetch'] = True
    if args.ssd_feature_observe:
        spec['ssd_feature_observe'] = True
    if args.ssd_feature_replay:
        spec['ssd_feature_replay'] = True
    if args.dspark_coreml_backbone:
        spec['dspark_coreml_backbone'] = str(args.dspark_coreml_backbone.expanduser().resolve())
        spec['dspark_coreml_capacity'] = args.dspark_coreml_capacity
    if args.dspark_coreml_markov:
        spec['dspark_coreml_markov'] = str(args.dspark_coreml_markov.expanduser().resolve())
    env, flags = benchmark_environment(args.kernel_profile, args.kernel_config)
    if args.ssd_dir is not None:
        env['NATIVE_SSD_DIR'] = str(args.ssd_dir.expanduser().resolve())
    if args.ssd_resident_recent:
        env['NATIVE_SSD_RESIDENT_RECENT'] = '1'
    if args.ssd_retain_sink:
        env['NATIVE_SSD_RETAIN_SINK'] = '1'
    if env.get('NATIVE_SSD_RETAIN_SINK') == '1' and env.get('NATIVE_SSD_RESIDENT_RECENT') != '1':
        parser.error('SSD sink retention requires resident recent history')
    for name, value, low, high in (
        ('NATIVE_SSD_SINK_TOKENS', args.ssd_sink_tokens, 0, 2**32-1),
        ('NATIVE_SSD_RECENT_PAGES', args.ssd_recent_pages, 0, 2**32-1),
        ('NATIVE_SSD_READ_WORKERS', args.ssd_read_workers, 1, 32),
    ):
        if value is not None:
            if not low <= value <= high:
                parser.error(f'{name} must be between {low} and {high}')
            env[name] = str(value)
    flags.update({name: value for name, value in env.items() if name.startswith('NATIVE_SSD_')})
    spec['kernel_profile'] = args.kernel_profile
    spec['kernel_environment'] = flags
    spec['checkpoint'] = str(checkpoint)
    spec.update(checkpoint_info(checkpoint))
    config_path = (args.kernel_config or DEFAULT_KERNEL_CONFIG).resolve() if args.kernel_profile == 'optimized' else None
    spec['kernel_config'] = str(config_path) if config_path else None
    if args.visit_trace:
        args.visit_trace.parent.mkdir(parents=True, exist_ok=True)
        spec['visit_trace_raw'] = str(args.visit_trace.resolve())
    directory = args.build_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    fixture = args.output.with_suffix('.fixture.json')
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(json.dumps(spec, indent=2) + '\n')
    if not args.skip_build:
        build(directory, args.upstream)
    if not args.prepare_only and args.full_logits:
        import numpy as np
        args.full_logits.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.full_logits.parent) as temp:
            raw = Path(temp) / 'logits.raw'
            spec['full_logits_raw'] = str(raw.resolve())
            fixture.write_text(json.dumps(spec, indent=2) + '\n')
            try:
                with args.output.open('w') as output:
                    subprocess.run([str(directory / 'bench-native-target-checkpoint'), str(checkpoint),
                                    str(directory), str(fixture)], stdout=output, check=True, env=env)
                report = json.loads(args.output.read_text())
                report.update({k: spec[k] for k in ('checkpoint', 'config_sha256', 'packed_format', 'packed_shards')})
                shape = tuple(report['full_logits_shape'])
                if raw.stat().st_size != shape[0] * shape[1] * 4:
                    raise ValueError('unexpected full logits byte count')
                logits = np.memmap(raw, dtype='<f4', mode='r', shape=shape)
                picks = report['prefill_picks'] + report['output_ids'][1:]
                if len(picks) != shape[0] or any(
                        not np.isfinite(row).all() or int(row.argmax()) != pick
                        for row, pick in zip(logits, picks)):
                    raise ValueError('exported logits do not match device greedy picks')
                with args.full_logits.open('wb') as output:
                    np.save(output, logits, allow_pickle=False)
                report['full_logits_input_ids'] = spec['prompt_ids'] + spec['decode_ids']
                report['full_logits_path'] = str(args.full_logits.resolve())
                report['kernel_profile'] = args.kernel_profile
                report['kernel_environment'] = flags
                report['kernel_config'] = spec['kernel_config']
                args.output.write_text(json.dumps(report, indent=2) + '\n')
            finally:
                del spec['full_logits_raw']
                fixture.write_text(json.dumps(spec, indent=2) + '\n')
    elif not args.prepare_only:
        with args.output.open('w') as output:
            subprocess.run([str(directory / 'bench-native-target-checkpoint'), str(checkpoint),
                            str(directory), str(fixture)], stdout=output, check=True, env=env)
        report = json.loads(args.output.read_text())
        report.update({k: spec[k] for k in ('checkpoint', 'config_sha256', 'packed_format', 'packed_shards')})
        report['kernel_profile'] = args.kernel_profile
        report['kernel_environment'] = flags
        report['kernel_config'] = spec['kernel_config']
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
