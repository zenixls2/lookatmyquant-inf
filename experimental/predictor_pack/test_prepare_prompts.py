"""CPU checks for domain balance, reproducibility and prompt leakage."""

import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

from prepare_prompts import prepare
from prefix_data import prompts


class Splits(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src = self.root / "docs"
        self.path = self.root / "tokenizer.json"
        self.tok = Tokenizer(models.WordLevel({str(i): i for i in range(12)}))
        self.tok.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tok.save(str(self.path))
        for i in range(8):
            directory = self.src / str(i // 4)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{i}.txt").write_text(f"{i} 9")

    def run_split(self, name):
        out = self.root / name
        prepare(self.src, self.path, out, (2, 1, 1), 1234)
        return out

    def test_repeat(self):
        a = self.run_split("first")
        (self.src / "0/0.txt").rename(self.src / "0/renamed.txt")
        b = self.run_split("second")
        for path in a.iterdir():
            self.assertEqual(path.read_bytes(), (b / path.name).read_bytes())
        self.assertEqual(
            len(list(prompts(a / "train.jsonl", a / "valid.jsonl", self.tok, 128))), 6
        )
        test = (a / "test.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["domain"] for row in test], ["0", "1"])
        with self.assertRaises(FileExistsError):
            self.run_split("first")

    def test_collision_after_truncation(self):
        for i in (0, 6):
            (self.src / str(i // 4) / f"{i}.txt").write_text("1 " * 128 + str(i))
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.run_split("bad")
        self.assertFalse((self.root / "bad").exists())

    def test_short_domain(self):
        (self.src / "0/0.txt").unlink()
        with self.assertRaisesRegex(ValueError, "Too few"):
            self.run_split("bad")
