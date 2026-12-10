"""Offline build and optional actual checkpoint CPU geometry validation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from build_native_layer_checkpoint import build, DEFAULT_CHECKPOINT


@unittest.skipUnless(sys.platform == 'darwin', 'Metal toolchain requires macOS')
class NativeModelCheckpointTests(unittest.TestCase):
    def test_build_and_optional_cpu_checkpoint(self):
        upstream = Path(os.environ.get("INKLING_UPSTREAM", str(Path.home() / 'src/lookatmyquant')))
        if not upstream.is_dir():
            self.skipTest('packed shader source checkout unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            library, _ = build(directory, upstream)
            symbols = subprocess.check_output(['nm', '-gU', str(library)], text=True)
            for name in ('plan_init', 'plan_free', 'create', 'free', 'encode',
                         'finish', 'output', 'position', 'geometry'):
                self.assertIn('_native_model_checkpoint_' + name, symbols)
            dependencies = subprocess.check_output(['otool', '-L', str(library)], text=True)
            self.assertNotIn('mlx', dependencies.lower())
            if os.environ.get('RUN_NATIVE_MODEL_CHECKPOINT_CPU') == '1':
                checkpoint = Path(os.environ.get('MOE_T1_CHECKPOINT', str(DEFAULT_CHECKPOINT))).expanduser()
                subprocess.run([str(directory / 'model-checkpoint'), str(checkpoint)], check=True)


if __name__ == '__main__':
    unittest.main()
