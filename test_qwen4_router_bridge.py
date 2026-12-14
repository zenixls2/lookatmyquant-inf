"""Offline Metal compilation, mocked commands and CPU-only router ABI checks."""
import ctypes as C
import errno
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import qwen4_router_bridge as bridge


class RouterBridgeTests(unittest.TestCase):
    def test_link_and_guard(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop("QWEN4_MEMORY_GUARD_PID", None)
            lib = bridge._build(Path(tmp))
            self.assertFalse(lib.router_fixture_create(b"mock"))
            self.assertEqual(C.get_errno(), errno.EPERM)
            self.assertFalse(lib.router_fixture_run(*([None]*8)))
            self.assertEqual(C.get_errno(), errno.EPERM)
            with patch.object(bridge, "_build") as build:
                with self.assertRaises(RuntimeError), bridge.open_bridge(tmp):
                    self.fail("entered without watchdog")
                build.assert_not_called()

    def test_offline_shader_and_host_mocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "mock"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-DQWEN4_ROUTER_HOST_TEST", "native_qwen4_router.m",
                            "-framework", "Foundation", "-framework", "Metal", "-o", exe],
                           cwd=bridge.ROOT, check=True)
            subprocess.run([exe], cwd=bridge.ROOT, check=True, timeout=30)

    def test_nonterminal_fence_keeps_ownership(self):
        mock = r'''
#include "parity_native_qwen4_router.m"
#include <assert.h>
@interface Command : NSObject
@property MTLCommandBufferStatus status;
@property NSUInteger waits;
@end
@implementation Command
- (void)waitUntilCompleted { ++_waits; }
@end
int main(void) {
    @autoreleasepool {
        router_fixture *f=calloc(1,sizeof(*f));
        Command *cb=[Command new];
        cb.status=MTLCommandBufferStatusScheduled;
        f->pending=(id<MTLCommandBuffer>)cb;
        assert(!router_fixture_destroy(f) && errno==ETIMEDOUT);
        assert(f->pending && cb.waits==1);
        cb.status=MTLCommandBufferStatusError;
        assert(!router_fixture_destroy(f) && errno==EIO);
        assert(!f->pending && cb.waits==2);
        f->pending=(id<MTLCommandBuffer>)cb;
        cb.status=MTLCommandBufferStatusCompleted;
        assert(router_fixture_destroy(f) && cb.waits==3);
    }
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fence"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "native_qwen4_router.m", "-framework", "Foundation",
                            "-framework", "Metal", "-o", exe, "-x", "objective-c", "-"],
                           cwd=bridge.ROOT, input=mock, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)

    @patch.object(bridge, "require_guard")
    @patch.object(bridge, "_build")
    def test_persistent_case_abi(self, build, guard):
        lib = build.return_value
        lib.router_fixture_create.return_value = 72
        x = np.zeros((1, 2048), np.uint16)
        w = np.zeros((256, 2048), np.uint16)
        expected = (np.zeros((1, 256), np.float32), np.full((1, 256), 1/256, np.float32),
                    np.arange(8, dtype=np.uint32)[None], np.full((1, 8), 1/8, np.float32))

        def run(handle, src, gate, *args):
            self.assertEqual((handle, src, gate), (72, x.ctypes.data, w.ctypes.data))
            self.assertEqual(list(args[-1]), [4096, 1048576, 1024, 1024, 32, 32])
            for dst, a in zip(args[:-1], expected):
                C.memmove(dst, a.ctypes.data, a.nbytes)
            return 1

        lib.router_fixture_run.side_effect = run
        with bridge.open_bridge(".") as call:
            first = call(x, w)
            expected[0].fill(1)
            second = call(x, w)
            self.assertFalse(first[0].any())
            for a, ref in zip(second, expected):
                self.assertTrue(a.flags.owndata and a.flags.c_contiguous)
                self.assertEqual(a.dtype, ref.dtype)
                np.testing.assert_array_equal(a, ref)
            for bad in (x.ravel(), x.astype(np.float16), x[:, ::-1],
                        np.full_like(x, 0x7f80), None):
                with self.assertRaises(ValueError):
                    call(bad, w)
            with self.assertRaises(ValueError):
                call(x, w[:-1])
            guard.side_effect = RuntimeError("watchdog lost")
            with self.assertRaisesRegex(RuntimeError, "watchdog lost"):
                call(x, w)
        with self.assertRaisesRegex(RuntimeError, "Closed"):
            call(x, w)
        lib.router_fixture_create.assert_called_once()
        self.assertEqual(lib.router_fixture_run.call_count, 2)
        lib.router_fixture_destroy.assert_called_once_with(72)
