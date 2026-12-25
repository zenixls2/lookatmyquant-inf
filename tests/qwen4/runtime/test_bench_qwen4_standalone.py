"""CPU-only tests; never launch the standalone executable."""
import argparse
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools.benchmarks import bench_qwen4_standalone as bench
from tools.benchmarks.bench_qwen4_tail import experiment
from tests.runtime.test_run_native_parity import reports


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.directory = root / 'fresh'
        model = root / 'model'
        model.mkdir()
        self.parity = root / 'parity'
        self.parity.mkdir()
        self.args = root / 'binary', model, root / 'shaders', self.directory
        self.args[2].mkdir()
        (self.args[2]/'kernel.metal').write_text('fixture')
        for suffix in ('', '_control', '_profile'):
            (root / f'libqwen4_native{suffix}.dylib').write_text('model'+suffix)
        plan = dict(bench.parity.plan(argparse.Namespace(
            output=self.parity, model=model, upstream=root, fixtures=root, config=root / 'config')))
        self.summary = dict(completed=True, validated=list(plan), commands=plan)
        (self.parity / 'summary.json').write_text(json.dumps(self.summary))
        for name in plan:
            component = self.parity / name
            component.mkdir()
            watchdog, data = reports(name)
            (component / 'guard.json').write_text(json.dumps(watchdog))
            (component / 'parity.json').write_text(json.dumps(data))
        self.watchdog = watchdog
        self.prompt = list(range(256, 320))
        self.expected = list(range(16))
        self.result = dict(output_ids=self.expected, decode_seconds=.5, reduce_tail=True, profile_enabled=False,
                           measured_decode_tokens=15, standalone_native=True)
        reference = root / 'candidate0.json'
        reference.write_text(json.dumps(dict(prompt_ids=self.prompt,
                                             output_ids=self.expected + [42])))
        self.enterContext(patch.object(bench, 'REFERENCE', reference))
        self.launch = self.enterContext(patch.object(bench.guard, 'supervise'))
        self.ps = self.enterContext(patch.object(bench.guard.subprocess, 'check_output',
                                                 side_effect=['AC Power', '']))

    def test_versioned_oracle(self):
        for version in ('0.32.5', '0.33.0'):
            for path in self.parity.glob('*/parity.json'):
                data = json.loads(path.read_text())
                if 'mlx' in data:
                    data['mlx'] = version
                    path.write_text(json.dumps(data))
            self.assertEqual(bench.validate_parity(self.parity, self.args[1])['mlx'], version)
        path = self.parity/'lm5/parity.json'
        path.write_text(json.dumps(dict(json.loads(path.read_text()), mlx='0.32.5')))
        with self.assertRaises(ValueError):
            bench.validate_parity(self.parity, self.args[1])

    def test_protocol(self):
        def simulate(command, report):
            self.assertEqual(command[:3], list(self.args[:3]))
            self.assertEqual(report, self.directory / 'guard.json')
            report.write_text(json.dumps(self.watchdog))
            prompt, output, logits = command[3:]
            self.assertEqual(prompt.read_bytes(), struct.pack('<64I', *self.prompt))
            self.assertFalse(output.exists() or logits.exists())
            output.write_text(json.dumps(self.result))
            logits.write_bytes(bytes(248320 * 4))

        self.launch.side_effect = simulate
        report = bench.run(*self.args, parity_dir=self.parity, first_logits=True)
        self.assertEqual(report['decode_tps'], 30)
        self.assertIs(report['diagnostic_only'], True)
        self.assertEqual(report['memory_guard'], self.watchdog)
        self.assertEqual(report['timing_scope'], 'synchronous-in-process-token-availability-not-http')
        self.assertEqual(report, json.loads((self.directory / 'report.json').read_text()))

    def test_fast_requires_matching_reference(self):
        with self.assertRaisesRegex(ValueError, 'fast-reference'):
            bench.run(*self.args, parity_dir=self.parity, router_mode='fast')
        with self.assertRaisesRegex(ValueError, 'Reference router'):
            bench.run(*self.args, parity_dir=self.parity, router_mode='fast', fast_reference=bench.REFERENCE)
        self.launch.assert_not_called()

    def test_fast_reference(self):
        ref = self.directory.parent / 'fast.json'
        ref.write_text(json.dumps(dict(router_mode='fast', prompt_ids=self.prompt, output_ids=self.expected)))
        def simulate(command, report):
            self.assertEqual(command[1:3], ['--router-mode', 'fast'])
            report.write_text(json.dumps(self.watchdog))
            command[-1].write_text(json.dumps(dict(self.result, router_mode='fast')))
        self.launch.side_effect = simulate
        report = bench.run(*self.args, parity_dir=self.parity, router_mode='fast', fast_reference=ref)
        self.assertEqual(report['router_mode'], 'fast')
        self.assertEqual(report['reference'], str(ref))

    def tail_setup(self, fault=None):
        root, model, shaders = self.directory.parent, self.args[1], self.args[2]
        for name in ('native_qwen4', 'native_qwen4_control'):
            (root / name).write_text(name)
        bench.REFERENCE.write_text(json.dumps(dict(prompt_ids=self.prompt,
            output_ids=list(range(128)), router='stock', capacity=192, exact_output_match=True)))
        self.ps.side_effect = ['AC Power', ''] * 10

        def simulate(cmd, guard):
            tail = cmd[0].name == 'native_qwen4'
            count = 128 if cmd[1:3] == ['--tokens', '128'] else 16
            guard.write_text(json.dumps(self.watchdog))
            row = dict(self.result, reduce_tail=tail, measured_decode_tokens=count-1,
                       output_ids=list(range(count)), decode_seconds=(count-1)/(10 if tail else 8))
            if fault == 'profile' and tail:
                row['profile_enabled'] = True
            if fault == 'output' and count == 128:
                row['output_ids'][-1] = 0
            cmd[-2].write_text(json.dumps(row))
            cmd[-1].write_bytes(struct.pack('<f', float(tail and fault=='logits')) + bytes(248319*4))

        self.launch.side_effect = simulate
        return root, model, self.parity

    def test_screen_then_two_orders(self):
        args = self.tail_setup()
        screen = experiment(*args, self.directory)
        self.assertEqual(screen['exact_ids'], 32)
        result = experiment(*args, self.directory.parent/'long', self.directory)
        self.assertEqual(result['exact_ids'], 1024)
        self.assertEqual(result['order_changes_percent'], [25,25])
        self.assertEqual([call.args[0][0].name == 'native_qwen4' for call in self.launch.call_args_list],
                         [s=='B' for s in 'ABABBABAAB'])
        self.assertFalse(result['quality_qualified'])

    def test_abort_on_instrumented_arm(self):
        with self.assertRaisesRegex(ValueError, 'compiled'):
            experiment(*self.tail_setup('profile'), self.directory)
        self.assertFalse((self.directory/'summary.json').exists())

    def test_abort_on_logits_drift(self):
        with self.assertRaisesRegex(ValueError, 'logits differ'):
            experiment(*self.tail_setup('logits'), self.directory)

    def test_confirmation_rejects_last_token_drift(self):
        args = self.tail_setup('output')
        experiment(*args, self.directory)
        with self.assertRaisesRegex(ValueError, 'differs'):
            experiment(*args, self.directory.parent/'long', self.directory)

    def test_changed_shader_needs_new_screen(self):
        args = self.tail_setup()
        experiment(*args, self.directory)
        (self.args[2]/'kernel.metal').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'screen'):
            experiment(*args, self.directory.parent/'long', self.directory)
        self.assertEqual(self.launch.call_count, 2)

    def test_changed_library_needs_new_screen(self):
        args = self.tail_setup()
        experiment(*args, self.directory)
        (self.directory.parent/'libqwen4_native.dylib').write_text('rebuilt')
        with self.assertRaisesRegex(ValueError, 'screen'):
            experiment(*args, self.directory.parent/'long', self.directory)
        self.assertEqual(self.launch.call_count, 2)

    def test_incomplete_reordered_or_wrong_model(self):
        names = self.summary['validated']
        commands = self.summary['commands']
        for change in (dict(completed=1), dict(validated=names[:-1]),
                       dict(validated=names[::-1]), dict(commands=dict(reversed(list(commands.items()))))):
            (self.parity / 'summary.json').write_text(json.dumps(dict(self.summary, **change)))
            with self.assertRaises(ValueError):
                bench.run(*self.args, parity_dir=self.parity)
        commands['routed_moe_tail'][4] = str(self.parity)
        (self.parity / 'summary.json').write_text(json.dumps(self.summary))
        with self.assertRaisesRegex(ValueError, 'model'):
            bench.run(*self.args, parity_dir=self.parity)
        self.launch.assert_not_called()

    def test_recheck_artifacts(self):
        for name, filename, key, value in (
                ('gdn', 'guard.json', 'minimum_free_percent', 29),
                ('gdn', 'parity.json', 'ok', False),
                ('mixed_moe_tail', 'parity.json', 'cold_end', dict(
                    reports('mixed_moe_tail')[1]['cold_end'], slots=9, slab_bytes=9*1318912))):
            path = self.parity / name / filename
            original = path.read_text()
            path.write_text(json.dumps({**json.loads(original), key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.run(*self.args, parity_dir=self.parity)
            path.write_text(original)
        self.launch.assert_not_called()

    def test_stale_directory(self):
        self.directory.mkdir()
        with self.assertRaises(FileExistsError):
            bench.run(*self.args, parity_dir=self.parity)
        self.launch.assert_not_called()

    def test_quality_and_corpus_exclusion(self):
        for worker in ('qwen4_full_quality.py', 'qwen4_corpus_worker.py'):
            self.ps.side_effect = ['AC Power', f'999999 2 python -u /lab/{worker}']
            with self.assertRaisesRegex(RuntimeError, 'occupied'):
                bench.run(*self.args, parity_dir=self.parity)
        self.ps.side_effect = ['Battery Power']
        with self.assertRaisesRegex(RuntimeError, 'AC power'):
            bench.run(*self.args, parity_dir=self.parity)
        self.launch.assert_not_called()

    def test_mismatch_never_publishes(self):
        def simulate(command, report):
            self.assertEqual(len(command), 5)
            report.write_text(json.dumps(self.watchdog))
            command[-1].write_text(json.dumps(dict(self.result, output_ids=[0] * 16)))

        self.launch.side_effect = simulate
        with self.assertRaisesRegex(ValueError, 'differs'):
            bench.run(*self.args, parity_dir=self.parity)
        self.assertFalse((self.directory / 'report.json').exists())

    def test_reject_invalid_protocol(self):
        for key, values in (
                ('decode_seconds', (0, -1, True, '1', float('nan'), float('inf'), 1e-320)),
                ('measured_decode_tokens', (15., 16, None)),
                ('standalone_native', (False, 1)),
                ('output_ids', (self.expected[:-1], [False] + self.expected[1:]))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    bench.validate(dict(self.result, **{key: value}), self.expected)
