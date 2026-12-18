"""CPU-only file and recipe tests. Set Q4_PACK_TEST_BUILD for native integration."""

import ctypes as c
import errno
import subprocess
import sys
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import contiguous_experts as pack


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "experts.bin"
        self.file.write_bytes(b"x" * 64)
        self.file.chmod(0o400)
        self.meta = dict(
            records=1,
            bytes=64,
            source="00" * 32,
            sha256=pack.digest(self.file),
            stamp=pack.stamp(self.file),
        )
        self.sources = self.inventory(self.meta)

    @staticmethod
    def inventory(meta):
        return {"expert_seal.h": hashlib.sha256(pack.seal(meta).encode()).hexdigest()}

    def test_recipe(self):
        pack.validate(True, True)
        pack.validate(False, False)
        for pair in ((1, True), (True, 1), (True, False), (None, True)):
            with self.assertRaises(ValueError):
                pack.validate(*pair)
        self.assertEqual(len(pack.inputs({})), 4)

    def test_metadata(self):
        pack.check(self.root, self.meta, self.sources, full=True)
        for key, value in (
            ("source", "ab" * 32),
            ("bytes", 65),
            ("records", 2),
            ("sha256", "01" * 32),
            ("sha256", None),
            ("stamp", []),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pack.check(self.root, {**self.meta, key: value}, self.sources)

    def test_full_checksum(self):
        changed = dict(self.meta, sha256="ff" * 32)
        with self.assertRaisesRegex(ValueError, "checksum"):
            pack.check(self.root, changed, self.inventory(changed), full=True)

    def test_replacement(self):
        replacement = self.root / "new"
        shutil.copy2(self.file, replacement)
        replacement.replace(self.file)
        with self.assertRaises(ValueError):
            pack.check(self.root, self.meta, self.sources)

    def test_write_and_symlink(self):
        self.file.chmod(0o600)
        with self.assertRaises(ValueError):
            pack.stamp(self.file)
        other = self.root / "elsewhere"
        self.file.rename(other)
        other.chmod(0o400)
        self.file.symlink_to(other)
        with self.assertRaises(ValueError):
            pack.stamp(self.file)


def gather(library, model):
    lib = c.CDLL(str(library))
    normal, hot = lib.native_qwen4_index_open, lib.native_qwen4_hot_index_open
    for fn in (normal, hot):
        fn.argtypes = [c.c_char_p, c.c_size_t]
        fn.restype = c.c_void_p
    fn = lib.native_qwen4_index_gather
    fn.argtypes = [c.c_void_p, c.c_void_p]
    args = (os.fsencode(model), 40)
    cold = normal(*args)
    warm = hot(*args)
    try:
        if not cold or not warm:
            raise ValueError("Failed to open test model")
        return fn(cold, warm)
    finally:
        lib.native_qwen4_index_destroy(c.c_void_p(cold))
        lib.native_qwen4_hot_index_destroy(c.c_void_p(warm))


@unittest.skipUnless(
    os.environ.get("Q4_PACK_TEST_BUILD"), "Requires local contiguous export"
)
class NativeTests(unittest.TestCase):
    def test_real_and_substituted_archive(self):
        import build_mtp_adaptive as builder

        root = Path(os.environ["Q4_PACK_TEST_BUILD"]).resolve()
        model, bundle = builder.check(root)
        meta = json.loads((root / "build.json").read_text())
        pack.check(
            root, meta["expert_pack"], meta["variants"]["mtp"]["sources"], full=True
        )
        library = bundle / builder.packed.LIB
        self.assertEqual(gather(library, model), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "mtp").mkdir()
            copy = path / "mtp" / library.name
            shutil.copy2(library, copy)
            fake = path / "experts.bin"
            with fake.open("xb") as f:
                f.truncate(meta["expert_pack"]["bytes"])
            fake.chmod(0o400)
            # Loading two copies of the same Objective-C classes in one process is unsafe.
            rc = subprocess.check_output(
                [sys.executable, "-B", Path(__file__).resolve(), copy, model], text=True
            )
            self.assertEqual(int(rc), errno.ESTALE)


if __name__ == "__main__":
    print(gather(sys.argv[1], sys.argv[2]))
