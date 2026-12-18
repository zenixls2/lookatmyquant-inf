"""CPU coverage of the two-stage training recipe."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers

from train_hybrid import MTP_FILES, run


class Hybrid(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        tok = Tokenizer(models.WordLevel({str(i): i for i in range(5)}))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(root / "tokenizer.json"))
        (root / "manifest.json").write_text("{}")
        for i, split in enumerate(("train", "valid", "test")):
            (root / (split + ".jsonl")).write_text(
                json.dumps({"prompt": (str(i) + " ") * 12})
            )
        self.a = SimpleNamespace(
            work=root / "work",
            runtime=root,
            target=root,
            splits=root,
            length=10,
            seed=42,
            mtp_steps=3,
            mtp_lr=0.01,
            near=2,
            steps=4,
            every=1,
            tokens=14,
            prepare_only=True,
        )

    def test_shorter_mtp_window(self):
        (self.a.splits / "test.jsonl").write_text(
            json.dumps({"prompt": "0 " * 10 + "1 2"})
        )
        with self.assertRaisesRegex(ValueError, "Repeated"):
            run(self.a)

    def test_split_digest(self):
        from pack import digest

        root = self.a.splits
        (root / "splits.json").write_text(
            json.dumps(
                {
                    "tokenizer": digest(root / "tokenizer.json"),
                    "files": {"train.jsonl": "wrong"},
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "Split changed"):
            run(self.a)

    def test_handoff(self):
        self.a.prepare_only = False
        work = self.a.work
        pack = work / "base/mtp-lamq"
        calls = []

        def execute(command, check, env=None):
            self.assertTrue(check)
            calls.append(command)
            if env is None:
                self.assertNotIn(str(work / "inputs/test.jsonl"), command)
                self.assertIn(str(work / "inputs/valid-000000.txt"), command)
                pack.mkdir(parents=True)
                (pack.parent / "mtp").mkdir()
                (pack.parent / "mtp/training.json").write_text("{}")
                for name in MTP_FILES:
                    (pack / name).write_text(name)
            else:
                self.assertEqual(env["CAPTURE_FROM"], "")
                self.assertEqual(env["MTP"], str(pack))
                self.assertEqual((env["NEAR"], env["SLOTS"]), ("2", "2"))
                dest = work / "hybrid/checkpoint"
                (dest / "mtp").mkdir(parents=True)
                for name in MTP_FILES:
                    (dest / "mtp" / name).write_text(name)
                (dest / "bundle.json").write_text("{}")
                (dest.parent / "test.json").write_text("{}")

        with (
            patch("prefix_data.runtime"),
            patch("train_hybrid.subprocess.run", execute),
        ):
            run(self.a)
        self.assertEqual(len(calls), 2)
        self.assertTrue((work / "results.json").exists())
        with self.assertRaises(FileExistsError):
            run(self.a)
