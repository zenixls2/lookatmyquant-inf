import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.benchmarks.bench_inkling_inference import checkpoint_info
from tools.benchmarks.bench_native_target_checkpoint import benchmark_environment, load_reference, main, specification


class BenchmarkFixtureTests(unittest.TestCase):
    def test_mlx_to_native_prepare_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text('{}')
            (root / 'head_packed.npz').touch()
            self.assertEqual(checkpoint_info(root)['packed_format'], 'npz')
            (root / 'head_packed.safetensors').write_bytes(b'new')
            reference = root / 'mlx.json'
            reference.write_text(json.dumps({
                **checkpoint_info(root), 'prompt_token_ids': [1, 2], 'loop_passes': 3,
                'shared_loop_kv': True, 'runs': {'fresh': [{'tokens': [3, 4]}]},
            }))
            with patch('sys.argv', ['bench', '--checkpoint', str(root), '--reference', str(reference),
                                    '--mode', 'teacher', '--tokens', '2', '--context', '8',
                                    '--skip-build', '--prepare-only', '--build-dir', str(root),
                                    '--output', str(root / 'result.json')]):
                main()
            fixture = json.loads((root / 'result.fixture.json').read_text())
            self.assertEqual(fixture['packed_shards'], {'head_packed.safetensors': 3})
            self.assertEqual(fixture['decode_ids'], [3])
            self.assertEqual(fixture['output_ids'], [3, 4])
            self.assertTrue(fixture['shared_loop_kv'])
            self.assertEqual(fixture['loop_passes'], 3)
            (root / 'head_packed.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint mismatch'):
                load_reference(reference, root)

    def test_tensor_reference_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_bytes(b'{}')
            meta = json.dumps(dict(schema_version=1, loop_passes=3, shared_loop_kv=False,
                                   config_sha256=hashlib.sha256(b'{}').hexdigest(),
                                   steps=[dict(name='prompt', start_position=0, end_position=2)]))
            tensors = {'prompt/token_ids': np.array([1, 2], dtype=np.int32),
                       'prompt/argmax': np.array([4, 5], dtype=np.int32)}
            np.savez(root / 'ref.npz', metadata_json=np.frombuffer(meta.encode(), np.uint8), **tensors)
            legacy = load_reference(root / 'ref.npz', root)
            self.assertEqual(legacy['output_ids'], [5])
            try:
                from safetensors.numpy import save_file
            except ImportError:
                self.skipTest('Safetensors dependency unavailable')
            save_file(tensors, str(root / 'ref.safetensors'), metadata={'metadata_json': meta})
            self.assertEqual(load_reference(root / 'ref.safetensors', root), legacy)

    def test_kernel_profiles(self):
        with patch.dict('os.environ', {'NATIVE_METAL_T1_MOE': '0'}, clear=True):
            env, flags = benchmark_environment('optimized')
            self.assertEqual(env['NATIVE_METAL_T1_MOE'], '0')
            self.assertEqual(flags['NATIVE_DECODER_RMS_REGISTER_CACHE'], 'mlx')
            self.assertEqual(flags['NATIVE_METAL_KV_SEGMENTED_SPLIT'], '1')
            self.assertEqual(flags['NATIVE_METAL_KV_VECTOR_HALF'], '1')
            self.assertEqual(flags['NATIVE_DFLASH2_TILED_PROJECTION'], '1')
            self.assertEqual(flags['NATIVE_DFLASH2_MLX_QUANT'], '1')
            self.assertEqual(flags['NATIVE_METAL_MOE_REUSE4'], '0')
            self.assertEqual(flags['NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD'], '1')
            self.assertEqual(flags['NATIVE_METAL_MOE_ADDRESS_INDUCTION'], '0')
            self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_LOOKAHEAD'], '0')
            self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_HT_GROUP_MAJOR'], '1')
            self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_HT_VECTOR_INPUT'], '0')
            self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_RTR_GROUP_MAJOR'], '0')
            self.assertEqual(flags['NATIVE_METAL_MOE_RTR1_INTERLEAVED_PAIR_LOAD'], '0')
            self.assertEqual(flags['NATIVE_METAL_MOE_RTR1_SCALAR_TAIL'], '1')
            self.assertEqual(flags['NATIVE_METAL_MOE_REDUCE_CONV_T1'], '1')
            self.assertEqual(flags['NATIVE_METAL_T1_MOE_ROUTE_LOCAL'], '0')
            self.assertEqual(flags['NATIVE_METAL_T1_MOE_GU_STRIPE_ROUTE'], '0')
            self.assertEqual(benchmark_environment('legacy')[1], {'NATIVE_METAL_T1_MOE': '0'})
            with tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / 'kernels.json'
                config.write_text(json.dumps({'NATIVE_METAL_T1_MOE': '1', 'NATIVE_METAL_MOE_REUSE4': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_T1_MOE'], '1')
                self.assertEqual(flags['NATIVE_METAL_MOE_REUSE4'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_KV_SEGMENTED_SPLIT': '0'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_KV_SEGMENTED_SPLIT'], '0')
                config.write_text(json.dumps({'NATIVE_METAL_KV_VECTOR_HALF': '0'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_KV_VECTOR_HALF'], '0')
                for mode in ('1', '2'):
                    config.write_text(json.dumps({'NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD': mode}))
                    _, flags = benchmark_environment('optimized', config)
                    self.assertEqual(flags['NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD'], mode)
                config.write_text(json.dumps({'NATIVE_METAL_MOE_ADDRESS_INDUCTION': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_ADDRESS_INDUCTION'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_INTERLEAVED_LOOKAHEAD': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_LOOKAHEAD'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_INTERLEAVED_HT_GROUP_MAJOR': '0'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_HT_GROUP_MAJOR'], '0')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_INTERLEAVED_HT_VECTOR_INPUT': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_HT_VECTOR_INPUT'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_INTERLEAVED_RTR_GROUP_MAJOR': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_INTERLEAVED_RTR_GROUP_MAJOR'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_RTR1_INTERLEAVED_PAIR_LOAD': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_RTR1_INTERLEAVED_PAIR_LOAD'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_RTR1_SCALAR_TAIL': '0'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_MOE_RTR1_SCALAR_TAIL'], '0')
                config.write_text(json.dumps({'NATIVE_METAL_T1_MOE_ROUTE_LOCAL': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_T1_MOE_ROUTE_LOCAL'], '1')
                self.assertEqual(flags['NATIVE_METAL_T1_MOE_ACCEPTED_GEOMETRY'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_T1_MOE_GU_STRIPE_ROUTE': '1'}))
                _, flags = benchmark_environment('optimized', config)
                self.assertEqual(flags['NATIVE_METAL_T1_MOE_GU_STRIPE_ROUTE'], '1')
                config.write_text(json.dumps({'NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD': '3'}))
                with self.assertRaises(ValueError):
                    benchmark_environment('optimized', config)
                config.write_text(json.dumps({'NATIVE_METAL_T1_MOE': 'invalid'}))
                with self.assertRaises(ValueError):
                    benchmark_environment('optimized', config)

    def test_native_benchmark_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.json'
            path.write_text(json.dumps([{'prompt_ids': [1, 2], 'runs': [{'output_ids': [3, 4, 5]}]}]))
            reference = load_reference(path, None)
            for mode in ('teacher', 'greedy'):
                spec = specification(reference, mode, 3, 8, 8, 8)
                self.assertEqual(spec['decode_ids'], [3, 4])
                self.assertEqual(spec['output_ids'], [3, 4, 5])

    def test_teacher_inputs_distinct_from_expected(self):
        ref = {'prompt_ids': [1], 'decode_ids': [2, 3], 'output_ids': [4, 5, 6]}
        self.assertEqual(specification(ref, 'teacher', 3, 8, 8, 8)['decode_ids'], [2, 3])
        with self.assertRaises(ValueError):
            specification(ref, 'teacher', 4, 8, 8, 8)

    def test_presets_capacity(self):
        for count in (128, 1088):
            spec = specification({'prompt_ids': [1]}, 'greedy', count, count+64, 1, 8)
            self.assertEqual(spec['tokens'], count)
            self.assertEqual(spec['context'], count+64)
            with self.assertRaises(ValueError):
                specification({'prompt_ids': [1, 2]}, 'greedy', count, count, 1, 8)

    def test_stage_profile_fixture_opt_in(self):
        ref = {'prompt_ids': [1], 'output_ids': [2, 3]}
        regular = specification(ref, 'greedy', 2, 8, 1, 8)
        profiled = specification(ref, 'greedy', 2, 8, 1, 8, profile_stages=True)
        self.assertFalse(regular['profile_stages'])
        self.assertEqual(profiled, dict(regular, profile_stages=True))
    def test_cached_teacher_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'identity.json').write_text(json.dumps({'schema': 1, 'tokens': [7, 8, 9, 10]}))
            output = root / 'report.json'
            logits = root / 'candidate.npy'
            expected = np.arange(12, dtype=np.float32).reshape(3, 4)

            def fake_run(command, stdout, check, env):
                spec = json.loads(Path(command[-1]).read_text())
                self.assertEqual(spec['prompt_ids'], [7])
                self.assertEqual(spec['decode_ids'], [8, 9])
                self.assertTrue(spec['shared_loop_kv'])
                self.assertEqual(spec['kernel_environment']['NATIVE_DECODER_DEPTH_FUSED'],
                                 env['NATIVE_DECODER_DEPTH_FUSED'])
                expected.tofile(spec['full_logits_raw'])
                json.dump({'full_logits_available': True, 'full_logits_shape': [3, 4],
                           'prefill_picks': [3], 'output_ids': [3, 3, 3]}, stdout)

            with patch('sys.argv', ['bench', '--reference-cache', str(root), '--mode', 'teacher',
                                    '--tokens', '3', '--context', '8', '--skip-build',
                                    '--build-dir', str(root), '--output', str(output),
                                    '--full-logits', str(logits)]), \
                    patch('tools.benchmarks.bench_native_target_checkpoint.subprocess.run', side_effect=fake_run):
                main()
            np.testing.assert_array_equal(np.load(logits), expected)
            report = json.loads(output.read_text())
            self.assertEqual(report['full_logits_input_ids'], [7, 8, 9])
            self.assertEqual(report['kernel_profile'], 'optimized')
            self.assertEqual(report['kernel_environment'],
                             json.loads(output.with_suffix('.fixture.json').read_text())['kernel_environment'])
            self.assertNotIn('full_logits_raw', json.loads(output.with_suffix('.fixture.json').read_text()))
