"""Compile and exercise configuration/debug switches without creating a GPU."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native_build_config import compiler_flags, configuration

ROOT = Path(__file__).resolve().parent
HARNESS = r'''
#include "native_runtime_config.h"
#include "native_stage_counters.h"
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    @autoreleasepool {
        NSObject *object=[NSObject new];
        objc_setAssociatedObject(object,native_stage_key(),@{@"probe":@YES},
            OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        BOOL has_debug=native_stage_state((id<MTLCommandBuffer>)object)!=nil;
        setenv("NATIVE_SSD_DIR","unchanged",1);
        NSDictionary *result=native_runtime_configure(@(argv[1]),@(argv[2]),@{},atoi(argv[3]));
        NSDictionary *output=@{@"valid":@(result!=nil),@"result":result?:@{},
            @"ssd_directory":@(getenv("NATIVE_SSD_DIR")) ,@"debug_probe":@(has_debug)};
        NSData *data=[NSJSONSerialization dataWithJSONObject:output options:0 error:nil];
        fwrite(data.bytes,1,data.length,stdout);
        return 0;
    }
}
'''


class RuntimeConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.tmp.name)
        (cls.directory / "native_runtime_config.json").write_bytes(
            (ROOT / "native_runtime_config.json").read_bytes())
        source = cls.directory / "config.m"
        source.write_text(HARNESS)
        for disabled in (0, 1):
            subprocess.run(["clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                            f"-DNATIVE_DISABLE_DEBUG={disabled}", "-I" + str(ROOT),
                            str(source), "-framework", "Foundation", "-o",
                            str(cls.directory / f"config-{disabled}")], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_config(self, overrides, server=False, disabled=1):
        path = self.directory / "overrides.json"
        path.write_text(json.dumps(overrides))
        result = subprocess.run([str(self.directory / f"config-{disabled}"),
                                 str(self.directory), str(path), str(int(server))],
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    def test_defaults_and_compile_time_debug_switch(self):
        for disabled in (0, 1):
            result = self.run_config({}, disabled=disabled)
            self.assertTrue(result["valid"])
            self.assertEqual(result["debug_probe"], not disabled)
            self.assertFalse(result["result"]["ssd_adaptive_stream"])
            self.assertFalse(result["result"]["draft_background"])
            self.assertEqual(result["ssd_directory"], "")

    def test_native_policy_mapping_and_server_rejection(self):
        options = dict(ssd_directory="/a/local/archive", ssd_policy="stream_all",
                       ssd_prefetch="feature", ssd_recent_pages=8,
                       ssd_stream_chunk_pages=17, draft_background=True)
        result = self.run_config(options)
        self.assertTrue(result["valid"])
        for key in ("ssd_adaptive_stream", "ssd_actual_q_ranked",
                    "ssd_feature_prefetch", "draft_background"):
            self.assertTrue(result["result"][key])
        self.assertEqual(result["result"]["ssd_stream_chunk_pages"], 17)
        self.assertFalse(self.run_config(options, server=True)["valid"])
        options = dict(ssd_directory="/a/local/archive", ssd_prefetch="window")
        self.assertTrue(self.run_config(options)["result"]["ssd_speculative_prefetch"])
        self.assertTrue(self.run_config(dict(ssd_directory="/a/local/archive"),
                                       server=True)["valid"])
        # Model construction, not parsing, decides whether KV fits; a large
        # resident budget must still be permitted for an allocation-free no-op.
        self.assertTrue(self.run_config(dict(ssd_directory="/a/local/archive",
                                            ssd_policy="stream_all",
                                            ssd_recent_pages=128))["valid"])

    def test_invalid_inputs_do_not_change_environment(self):
        for options in (
                {"typo": True}, {"ssd_policy": "automatic"},
                {"ssd_read_workers": 0}, {"ssd_read_workers": True},
                {"ssd_recent_pages": -1}, {"ssd_stream_chunk_pages": 257},
                {"draft_background": "false"}, {"ssd_resident_recent": 1},
                {"ssd_directory": []}, {"ssd_prefetch": "feature"},
                {"ssd_directory": "/archive", "ssd_policy": "stream_all",
                 "ssd_recent_pages": 8, "ssd_prefetch": "window"},
                {"ssd_directory": "/archive", "ssd_policy": "actual_query_ranked",
                 "ssd_recent_pages": 8, "ssd_retain_sink": True}):
            with self.subTest(options=options):
                result = self.run_config(options)
                self.assertFalse(result["valid"])
                self.assertEqual(result["ssd_directory"], "unchanged")

    def test_build_configuration_is_strict_and_release_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configuration(), {"disable_debug": True})
            self.assertIn("-DNATIVE_DISABLE_DEBUG=1", compiler_flags())
        path = self.directory / "build.json"
        with patch.dict(os.environ, {"NATIVE_BUILD_CONFIG": str(path)}):
            path.write_text('{"disable_debug": false}')
            self.assertEqual(compiler_flags(), ["-DNATIVE_DISABLE_DEBUG=0", "-g"])
            for value in ('{"disable_debug": 1}', '{"typo": true}', '[]'):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    configuration()


if __name__ == "__main__":
    unittest.main()
