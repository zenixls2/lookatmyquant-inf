"""CPU-only regression checks for the staged PLE verifier."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import build_mtp_packed as build
from check_mtp_ring import verify_schedule


class RingTests(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'test'
            subprocess.run(['clang','-O2','-Wall','-Wextra','-Werror',
                            '-fsanitize=undefined,bounds','-fno-sanitize-recover=all',
                            build.HERE/'mtp_joint/ple/test.c','-o',out], check=True)
            subprocess.run([out], check=True)

    def test_schedule(self):
        rows = ['q4joint 64 4 2 0', 'q4ple_ring 64 2']
        rows += [f'q4parts 64 {l} 3' for l in range(40)]
        self.assertEqual(verify_schedule(rows, False), [('64','2')])
        verify_schedule(rows + ['q4pleread 64 3 1'], True)
        for broken in (rows[:-1], rows + rows, rows[:1]+rows[2:],
                       rows[:1]+['q4ple_ring 64 1']+rows[2:]):
            with self.assertRaises(ValueError):
                verify_schedule(broken, False)
        with self.assertRaises(ValueError):
            verify_schedule(rows, True)

    def test_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            build.build_mtp.sources(src, '// no tokenizer needed\n')
            build.build_mtp.apply(src, build.warm.PATCH)
            build.warm.add_joint(src, build.inventory(src))
            build.build_mtp.apply(src, build.PATCH)
            build.add_ring(src, build.inventory(src))
            subprocess.run(['clang','-fsyntax-only','-DNATIVE_QWEN4_PIPELINE=1','-fobjc-arc','-fblocks',
                            *(src/n for n in sorted(build.RING_HOST))],check=True)


if __name__ == '__main__':
    unittest.main()
