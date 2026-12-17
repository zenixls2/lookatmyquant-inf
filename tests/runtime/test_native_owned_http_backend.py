"""Exercise the owned HTTP adapter and scheduler with CPU-only Metal mocks."""
from pathlib import Path
import http.client
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from tests import ROOT


class OwnedHTTPBackendTest(unittest.TestCase):
    def test_transactions(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "owned-http-mock"
            flags = subprocess.check_output(["pkg-config", "--cflags", "json-c"], text=True).split()
            sources = ("native_owned_http_backend.m", "tests/runtime/test_native_owned_http_backend.m",
                       "native_generation.c", "sampling.c")
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror", *flags,
                            *[str(ROOT / source) for source in sources], "-framework", "Foundation",
                            "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_http_greedy_only(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "owned-http-mock"
            tokenizer = ROOT / "native_tokenizer"
            subprocess.run(["cargo", "build", "--release", "--locked",
                            "--manifest-path", str(tokenizer / "Cargo.toml")], check=True)
            flags = subprocess.check_output(["pkg-config", "--cflags", "json-c"], text=True).split()
            sources = ("native_http_server.m", "native_owned_http_backend.m",
                       "tests/runtime/test_native_owned_http_backend.m", "native_generation.c", "sampling.c")
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror", *flags,
                            "-DNATIVE_HTTP_OWNED_TARGET", "-DOWNED_HTTP_MOCK_SERVER",
                            *[str(ROOT / source) for source in sources],
                            str(tokenizer / "target/release/libkv_native_tokenizer.a"),
                            "-framework", "Foundation", "-o", str(exe)], check=True)
            base = Path(directory) / "native_kernel_config.json"
            shutil.copyfile(ROOT / base.name, base)
            shutil.copyfile(ROOT / "native_runtime_config.json",
                            Path(directory) / "native_runtime_config.json")
            override = Path(directory) / "override.json"
            command = [str(exe), "--context=8", "--checkpoint=unused",
                       "--model=mock", "--prefill-width=2", "--port=0"]
            for invalid in ("--unknown=1", "--context=9", "--kernel-config=",
                             "--port", "--checkpoint=other", "--runtime-config="):
                result = subprocess.run([*command, invalid], capture_output=True,
                                        text=True, timeout=5)
                self.assertEqual(result.returncode, 2, result.stderr)
            for invalid in ('[]', '{', '{"UNKNOWN":"1"}',
                            '{"NATIVE_METAL_CONV_PROJECT_SIMD":3}',
                            '{"NATIVE_METAL_CONV_PROJECT_SIMD":"4"}'):
                override.write_text(invalid)
                result = subprocess.run([*command, f"--kernel-config={override}"],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("Listening on", result.stderr)
            override.write_text('{"NATIVE_METAL_CONV_PROJECT_SIMD":"2"}')
            runtime = Path(directory) / "runtime.json"
            for invalid in ('{"typo":true}', '{"ssd_policy":"stream_all"}',
                            '{"ssd_directory":"/archive","ssd_prefetch":"window"}'):
                runtime.write_text(invalid)
                result = subprocess.run([*command, f"--runtime-config={runtime}"],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("Listening on", result.stderr)
            runtime.write_text('{"ssd_directory":""}')
            env = dict(os.environ, NATIVE_METAL_CONV_PROJECT_SIMD="0")
            process = subprocess.Popen([*command, f"--kernel-config={override}",
                                        f"--runtime-config={runtime}"],
                                       stderr=subprocess.PIPE, text=True, env=env)
            try:
                for line in process.stderr:
                    if line.startswith("Listening on "):
                        port = int(line.rsplit(":", 1)[1])
                        break
                else:
                    self.fail("Mock server exited before listening")

                def request(**extra):
                    body = {"model": "mock", "prompt_token_ids": [1, 2, 3],
                            "max_tokens": 5, "eos_token_ids": [5], **extra}
                    with_connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        with_connection.request("POST", "/v1/token/completions", json.dumps(body))
                        response = with_connection.getresponse()
                        return response.status, response.read().decode()
                    finally:
                        with_connection.close()

                for unsupported in ({"temperature": 1}, {"top_p": .9}, {"top_k": 1}):
                    status, body = request(**unsupported)
                    self.assertEqual(status, 400)
                    self.assertIn("greedy", body)
                status, body = request()
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["choices"][0]["token_ids"], [4, 5])
                status, body = request(stream=True, stream_options={"include_usage": True})
                self.assertEqual(status, 200)
                events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
                self.assertEqual(events[-1], "[DONE]")
                chunks = list(map(json.loads, events[:-1]))
                self.assertEqual([e["choices"][0]["token_ids"][0] for e in chunks[:2]], [4, 5])
                self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
                self.assertEqual(chunks[-1]["usage"]["total_tokens"], 5)
            finally:
                process.terminate()
                self.assertEqual(process.wait(timeout=5), 0)
                process.stderr.close()
