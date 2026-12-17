"""CPU-only bounded exemplar predictor and native ranked-stage integration."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class FeaturePredictorTests(unittest.TestCase):
    def test_predictor_and_rank_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "predictor"
            subprocess.run([
                "clang", "-I", str(ROOT), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                str(ROOT / "native_ssd_feature_predictor.c"),
                str(ROOT / "native_ssd_slot.c"),
                str(ROOT / "tests/ssd/test_native_ssd_feature_predictor.c"),
                "-o", str(binary),
            ], check=True)
            subprocess.run([str(binary), directory], check=True)


if __name__ == "__main__":
    unittest.main()
