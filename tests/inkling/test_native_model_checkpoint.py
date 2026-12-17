"""Offline build and optional actual checkpoint CPU geometry validation."""
import os
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from build_native_layer_checkpoint import build, DEFAULT_CHECKPOINT


@unittest.skipUnless(sys.platform == 'darwin', 'Metal toolchain requires macOS')
class NativeModelCheckpointTests(unittest.TestCase):
    def test_build_and_optional_cpu_checkpoint(self):
        upstream = Path.home() / 'src/lookatmyquant'
        if not upstream.is_dir():
            self.skipTest('packed shader source checkout unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            library, _ = build(directory, upstream)
            symbols = subprocess.check_output(['nm', '-gU', str(library)], text=True)
            for name in ('plan_init', 'plan_free', 'create', 'free', 'encode',
                         'finish', 'output', 'position', 'geometry',
                         'ssd_prefetch', 'ssd_prefetch_wait', 'ssd_prefetch_stats',
                         'ssd_feature_enable', 'ssd_feature_prefetch', 'ssd_feature_stats',
                          'ssd_feature_replay_enable', 'ssd_feature_replay_stats',
                          'ssd_stream_enable'):
                self.assertIn('_native_model_checkpoint_' + name, symbols)
            dependencies = subprocess.check_output(['otool', '-L', str(library)], text=True)
            self.assertNotIn('mlx', dependencies.lower())
            # Argument rejection exercises the exported CPU-only boundary API;
            # no Metal device or GPU command is created by this test.
            native = ctypes.CDLL(str(library))
            native.native_model_checkpoint_ssd_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            native.native_model_checkpoint_ssd_prefetch_wait.argtypes = [ctypes.c_void_p]
            native.native_model_checkpoint_ssd_prefetch_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.assertEqual(native.native_model_checkpoint_ssd_prefetch(None, 2), 0)
            self.assertEqual(native.native_model_checkpoint_ssd_prefetch_wait(None), 0)
            self.assertEqual(native.native_model_checkpoint_ssd_prefetch_stats(None, None), 0)
            native.native_model_checkpoint_ssd_feature_enable.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32]
            native.native_model_checkpoint_ssd_feature_prefetch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t]
            native.native_model_checkpoint_ssd_feature_stats.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p]
            self.assertEqual(native.native_model_checkpoint_ssd_feature_enable(None, 16, 0.0, 4), 0)
            self.assertEqual(native.native_model_checkpoint_ssd_feature_prefetch(None, None, 7, 2304), 0)
            self.assertEqual(native.native_model_checkpoint_ssd_feature_stats(None, None), 0)
            native.native_model_checkpoint_ssd_feature_replay_enable.argtypes = [ctypes.c_void_p]
            native.native_model_checkpoint_ssd_feature_replay_stats.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p]
            self.assertEqual(native.native_model_checkpoint_ssd_feature_replay_enable(None), 0)
            self.assertEqual(native.native_model_checkpoint_ssd_feature_replay_stats(None, None), 0)
            native.native_model_checkpoint_ssd_stream_enable.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            self.assertEqual(native.native_model_checkpoint_ssd_stream_enable(None, None, None, 32), 0)
            if os.environ.get('RUN_NATIVE_MODEL_CHECKPOINT_CPU') == '1':
                checkpoint = Path(os.environ.get('MOE_T1_CHECKPOINT', str(DEFAULT_CHECKPOINT))).expanduser()
                subprocess.run([str(directory / 'model-checkpoint'), str(checkpoint)], check=True)


if __name__ == '__main__':
    unittest.main()
