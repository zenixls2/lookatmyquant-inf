"""Compile and execute native pthread callbacks only; no Python job backend."""
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent


class NativeDraftWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shlex.split(os.environ.get("CC", "cc"))
        if not shutil.which(compiler[0]):
            raise unittest.SkipTest("C compiler unavailable")
        cls.temp = tempfile.TemporaryDirectory(prefix="native-draft-worker-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.binary = Path(cls.temp.name) / "worker-test"
        common = compiler + ["-std=c11", "-Wall", "-Wextra", "-Werror",
                             "-pedantic", "-pthread", "-I", str(ROOT)]
        subprocess.run(common + [str(ROOT / "test_native_draft_worker.c"),
                                 "-o", str(cls.binary)], check=True,
                       capture_output=True, text=True)
        # Also compile the actual production translation unit independently.
        subprocess.run(common + ["-c", str(ROOT / "native_draft_worker.c"),
                                 "-o", str(Path(cls.temp.name) / "worker.o")],
                       check=True, capture_output=True, text=True)

    def run_case(self, name):
        subprocess.run([str(self.binary), name], check=True, timeout=20,
                       capture_output=True, text=True)

    def test_nonblocking_single_slot_and_persistent_reuse(self):
        self.run_case("lifecycle")

    def test_validation_setup_and_submit_failure_retry(self):
        self.run_case("errors")

    def test_wait_and_join_failure_preserve_ownership_for_retry(self):
        self.run_case("retry")

    def test_destroy_drains_inflight_before_releasing_ownership(self):
        self.run_case("destroy")

    def test_callback_failure_and_self_join(self):
        self.run_case("callback")

    def test_no_allocator_or_growing_queue_in_executor(self):
        source = (ROOT / "native_draft_worker.c").read_text()
        self.assertIsNone(re.search(
            r"\b(malloc|calloc|realloc|free|alloca|mmap|sbrk)\s*\(", source))
        header = (ROOT / "native_draft_worker.h").read_text()
        self.assertNotIn("native_draft_worker *next", header)


if __name__ == "__main__":
    unittest.main()
