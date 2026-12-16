"""CPU-only checks of GDN fixture generation and transactional history."""
import os
import unittest
from unittest.mock import patch

import numpy as np

import qwen4_gdn_oracle as oracle


class CPU:
    float32 = np.float32
    bfloat16 = object()
    array = staticmethod(np.array)

    @staticmethod
    def eval(*outputs):
        assert len(outputs) == 5


class GdnTest(unittest.TestCase):
    def test_guard_and_pins(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "watchdog"):
            oracle.references(None)
        with patch.object(oracle, "require_guard"), \
                patch.object(oracle.subprocess, "check_output", return_value="wrong") as git:
            with self.assertRaisesRegex(ValueError, "revision"):
                oracle.references(None)
            git.return_value = oracle.REVISION
            with patch.object(oracle, "version", side_effect=[oracle.MLX, "wrong"]), \
                    self.assertRaisesRegex(ValueError, "mlx-metal"):
                oracle.references(None)

    # Distinct stand-in transforms expose swapped outputs and stale histories.
    def pre(self, *, inputs, grid, threadgroup, template, **kw):
        self.assertEqual((grid, threadgroup), ((8192, 1, 1), (128, 1, 1)))
        self.assertEqual(dict(template), dict(CD=8192, HK=16, DK=128, ACT=CPU.bfloat16))
        qkv, cs, w = inputs
        shifted = np.vstack((cs[1:], qkv))
        return (np.vstack((cs, qkv)) * w).sum(axis=0), shifted

    def step(self, *, inputs, grid, threadgroup, template, **kw):
        self.assertEqual((grid, threadgroup), ((32, 128, 32), (32, 1, 1)))
        self.assertEqual(dict(template), dict(HK=16, HV=32, DK=128, DV=128))
        x, a, b, decay, bias, state = inputs
        self.assertTrue((decay < 0).all())
        change = (a - b + decay + bias)[:, None] + x[4096:].reshape(32, 128)
        updated = state + change[..., None]
        return updated[:, :, 0].ravel(), updated

    def post(self, *, inputs, grid, threadgroup, template, **kw):
        self.assertEqual((grid, threadgroup), ((4096, 1, 1), (128, 1, 1)))
        self.assertEqual(dict(template), dict(DV=128, ACT=CPU.bfloat16))
        y, z, norm = inputs
        return ((y + z) * np.tile(norm, 32),)

    def sequence(self, seed=42, zero_start=False):
        return oracle._sequence(CPU, (self.pre, self.step, self.post), seed, zero_start)

    def test_rejected_branch(self):
        steps = self.sequence()
        self.assertEqual([s.position for s in steps], [0, 1, 2, 2, 3])
        self.assertEqual([s.accepted for s in steps], [True, True, False, True, True])
        cs, rec = steps[0].conv_in, steps[0].rec_in
        self.assertTrue(cs.any() and rec.any())
        for s in steps:
            np.testing.assert_array_equal(s.conv_in, cs)
            np.testing.assert_array_equal(s.rec_in, rec)
            for a in (s.qkv, s.z, s.a, s.b, s.conv_in, s.conv_out, steps[0].rec_in):
                self.assertFalse((a.view(np.uint32) & 0xffff).any())
            for a in vars(s).values():
                if isinstance(a, np.ndarray):
                    self.assertEqual(a.dtype, np.float32)
                    self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_array_equal(s.conv_out, np.vstack((cs[1:], s.qkv)))
            np.testing.assert_array_equal(s.y, s.rec_out[:, :, 0].ravel())
            np.testing.assert_array_equal(s.core, (s.y + s.z) * np.tile(s.norm, 32))
            if s.accepted:
                cs, rec = s.conv_out, s.rec_out
        self.assertFalse(np.array_equal(steps[2].qkv, steps[3].qkv))
        self.assertFalse(np.array_equal(steps[2].rec_out, steps[3].rec_out))

    def test_seed_and_empty_cache(self):
        first = self.sequence()[0]
        repeat = self.sequence()[0]
        np.testing.assert_array_equal(first.rec_in, repeat.rec_in)
        np.testing.assert_array_equal(first.core, repeat.core)
        self.assertFalse(np.array_equal(first.rec_in, self.sequence(seed=7)[0].rec_in))
        empty = self.sequence(zero_start=True)[0]
        self.assertFalse(empty.conv_in.any() or empty.rec_in.any())
        np.testing.assert_array_equal(first.qkv, empty.qkv)


if __name__ == "__main__":
    unittest.main()
