"""Offline metadata and standalone linking checks; never creates a Metal device."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from build_native_decoder_layer_metal import ROOT, build


class NativeDecoderLayerMetalTests(unittest.TestCase):
    def test_transactions(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'transactions'
            subprocess.run(['clang', '-I', str(ROOT), '-std=c11', '-Wall', '-Wextra', '-Werror',
                            str(ROOT/'tests/inkling/test_native_decoder_layer_metal.c'), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    @unittest.skipUnless(sys.platform == 'darwin', 'Metal requires macOS')
    def test_wiring_and_encode_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'wiring'
            includes = subprocess.check_output(['pkg-config', '--cflags', 'json-c'], text=True).split()
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-fobjc-arc-exceptions',
                            '-Wall', '-Wextra', '-Werror', *includes,
                            str(ROOT/'native_decoder_layer_metal.m'),
                            str(ROOT/'native_ssd_attention_metal.m'),
                            str(ROOT/'tests/inkling/test_native_decoder_layer_metal_wiring.m'),
                            '-framework', 'Foundation', '-framework', 'Metal',
                            '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    @unittest.skipUnless(sys.platform == 'darwin', 'Metal requires macOS')
    def test_model_wiring_and_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'model_wiring'
            includes = subprocess.check_output(['pkg-config', '--cflags', 'json-c'], text=True).split()
            sources = ('native_model_metal.m', 'tests/inkling/test_native_model_metal_wiring.m',
                       'native_metal_schedule.c', 'native_model_schedule.c',
                       'native_inference_cache.c', 'kv_slab.c', 'array_layout.c')
            for disabled in (0, 1):
                subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-fobjc-arc-exceptions',
                                f'-DNATIVE_DISABLE_DEBUG={disabled}',
                                '-Wall', '-Wextra', '-Werror', *includes,
                                *[str(ROOT/s) for s in sources], '-framework', 'Foundation',
                                '-framework', 'Metal', '-o', str(exe)], check=True)
                subprocess.run([str(exe)], check=True)

    @unittest.skipUnless(sys.platform == 'darwin', 'Metal requires macOS')
    def test_standalone_build(self):
        upstream = Path.home()/'src/lookatmyquant'
        if not upstream.is_dir():
            self.skipTest('packed shader source checkout unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'decoder.dylib'
            build(output, upstream)
            symbols = subprocess.check_output(['nm', '-gU', str(output)], text=True)
            for name in ('native_decoder_layer_encode', 'native_dense_projection_encode',
                         'native_decoder_layer_prepare_split', 'native_decoder_layer_resume_split',
                         'native_attention_prep_encode', 'native_kv_encode',
                         'native_conv_encode', 'packed_moe_region_encode',
                         'native_model_metal_encode', 'native_model_metal_finish'):
                self.assertIn('_'+name, symbols)
            libraries = subprocess.check_output(['otool', '-L', str(output)], text=True)
            self.assertNotIn('mlx', libraries.lower())


if __name__ == '__main__':
    unittest.main()
