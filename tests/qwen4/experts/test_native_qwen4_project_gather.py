"""Generate and compile standard packed gathers offline, without a Metal device."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tools.exporters.export_qwen4_project import DEFAULT_UPSTREAM, project_source


class GatherTest(unittest.TestCase):
    def test_build_guarded_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            exe = base / 'gpu'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_project.m', Path(__file__).with_name(
                                'test_native_qwen4_project_gather_gpu.m'), '-o', exe],
                           cwd=ROOT, check=True)
            if os.getenv('NATIVE_QWEN4_GATHER_GPU_TEST') == '1':
                gu, dn = base / 'gu', base / 'dn'
                gu.write_text(project_source(DEFAULT_UPSTREAM, 2048, (4, 5)))
                dn.write_text(project_source(DEFAULT_UPSTREAM, 512, (4, 5, 6)))
                from qwen4_lm5_guard import supervise
                folder = Path(os.environ['QWEN4_GATHER_RESULTS'])
                folder.mkdir()
                with (folder/'projection.log').open('xb') as stderr:
                    supervise([exe, gu, dn], folder/'guard.json', stderr=stderr)

    @unittest.skipUnless(DEFAULT_UPSTREAM.exists(), "needs pinned Qwen4 emitter checkout")
    def test_resident_gather(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            exe = base / 'gather'
            modules = ('hot_encode', 'gu_input', 'cold_encode', 'route_project',
                       'project', 'rotate', 'swiglu', 'scatter')
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            *(f'native_qwen4_{name}.m' for name in modules),
                            Path(__file__).with_suffix('.m'), '-o', exe], cwd=ROOT, check=True)
            gu, dn = base / 'gu', base / 'dn'
            gu.write_text(project_source(DEFAULT_UPSTREAM, 2048, (4, 5)))
            dn.write_text(project_source(DEFAULT_UPSTREAM, 512, (4, 5, 6)))
            for mv, mm, device in ('100', '010', '110', '001', '011'):
                env = dict(os.environ, NATIVE_QWEN4_GATHER_QMV=mv, NATIVE_QWEN4_GATHER_QMM=mm,
                           NATIVE_QWEN4_DEVICE_MV=device)
                proc = subprocess.run([exe, base, gu, dn], env=env, check=True,
                                      stderr=subprocess.PIPE, text=True)
                self.assertEqual(proc.stderr.count('GATHER_QMV'), int(mv))
                self.assertEqual(proc.stderr.count('GATHER_QMM'), int(mm))
                for side in ('gu', 'dn'):
                    shader = base / f'{side}.metal'
                    text = shader.read_text()
                    self.assertEqual('kernel void qwen4_gather' in text, mv == '1' or mm == '1')
                    self.assertEqual('kernel void qwen4_device_mv' in text, device == '1')
                    self.assertEqual('hs1 += dot(' in text, mm == '1')
                    subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.1',
                                    '-fno-fast-math', '-Wno-sometimes-uninitialized', '-c', shader,
                                    '-o', base / f'{side}.air'], check=True)
