"""CPU-only bounded exemplar predictor and native ranked-stage integration."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


class FeaturePredictorTests(unittest.TestCase):
    def test_predictor_and_rank_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "predictor"
            subprocess.run([
                "clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                str(ROOT / "native_ssd_feature_predictor.c"),
                str(ROOT / "native_ssd_slot.c"),
                str(ROOT / "test_native_ssd_feature_predictor.c"),
                "-o", str(binary),
            ], check=True)
            subprocess.run([str(binary), directory], check=True)


if __name__ == "__main__":
    unittest.main()
