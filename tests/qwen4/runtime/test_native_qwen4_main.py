"""Exercise the real CLI, substituting only a deterministic decoder."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


class StandaloneCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.binary = cls.dir / 'screen'
        mock = cls.dir / 'model.c'
        mock.write_text(r'''
#include "native_qwen4_model.h"
#include <string.h>
#include <stdlib.h>
#include <time.h>
static unsigned steps,expected;
int test_clock(clockid_t id,struct timespec *t) {
    if (id!=CLOCK_MONOTONIC || (steps && steps!=64 && steps!=expected)) return -1;
    *t=(struct timespec){steps,0};
    return 0;
}
struct native_qwen4_model { unsigned pos; };
native_qwen4_model *native_qwen4_model_open_with_router(const char *r,const char *s,unsigned n,const char *mode) {
    if (strcmp(mode,getenv("FAST")?"fast":"stock")) return NULL;
    expected=getenv("LONG_RUN")?191:79;
    return n==expected+1 && !strcmp(r,"model") && !strcmp(s,"shaders")
        ? calloc(1,sizeof(native_qwen4_model)) : NULL;
}
int native_qwen4_model_step(native_qwen4_model *m,unsigned p,uint32_t x,uint32_t *id,float *logits) {
    if (p!=m->pos++ || x!=(p<64?p:100+p-1) || p==expected || (logits && p!=63)) return 0;
    steps++;
    if (getenv("ELIDE") && p<63) return !id && !logits;
    if (!id) return 0;
    *id=p+100;
    if (logits) {
        memset(logits,0,248320*sizeof(float));
        logits[getenv("BAD_PICK")?0:*id]=1;
    }
    return p!=73 || !getenv("FAIL_STEP");
}
int native_qwen4_model_close(native_qwen4_model *m) {
    int complete=m && m->pos==expected;
    free(m);
    return complete && !getenv("FAIL_DRAIN");
}
''')
        cls.tail = cls.dir / 'tail'
        cls.profile = cls.dir / 'profile'
        for binary, flags in ((cls.binary, []), (cls.tail, ['-DNATIVE_QWEN4_T1_REDUCE_TAIL=1']),
                              (cls.profile, ['-DNATIVE_QWEN4_PROFILE=1'])):
            subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-Dclock_gettime=test_clock',
                            *flags, '-I.', mock, 'native_qwen4_main.m', '-o', binary], check=True)

    def invoke(self, name, data, *args, binary=None, with_logits=True, **env):
        prompt = self.dir / 'prompt'
        prompt.write_bytes(data)
        report, logits = self.dir / name, self.dir / (name+'.bin')
        cmd = [binary or self.binary, *args, 'model', 'shaders', prompt, report]
        if with_logits:
            cmd.append(logits)
        result = subprocess.run(cmd, env=env, capture_output=True)
        return result.returncode, report, logits

    def test_elide_known_only(self):
        data = struct.pack('<64I', *range(64))
        status, report, _ = self.invoke('elide', data, '--elide-prefill', ELIDE='1')
        self.assertEqual(status, 0)
        record = json.loads(report.read_text())
        self.assertTrue(record['elide_prefill'])
        self.assertEqual(record['prompt_seconds'], 64)
        self.assertEqual(record['decode_seconds'], 15)
        self.assertEqual(record['output_ids'], list(range(163, 179)))

    def test_prompt_to_greedy_and_first_logits(self):
        data = struct.pack('<64I', *range(64))
        status, report, logits = self.invoke('ok', data)
        self.assertEqual(status, 0)
        record = json.loads(report.read_text())
        self.assertIs(record['reduce_tail'], False)
        self.assertIs(record['profile_enabled'], False)
        self.assertEqual(record['output_ids'], list(range(163, 179)))
        self.assertEqual(record['measured_decode_tokens'], 15)
        self.assertEqual(record['decode_seconds'], 15)
        self.assertEqual(logits.stat().st_size, 248320*4)
        self.assertEqual(struct.unpack_from('<f', logits.read_bytes(), 163*4), (1.,))
        self.assertNotEqual(self.invoke('ok', data)[0], 0)

    def test_explicit_tokens_and_compiled_flags(self):
        data = struct.pack('<64I', *range(64))
        for count in (16, 128):
            for binary in (self.tail, self.profile):
                with self.subTest(count=count, binary=binary):
                    env = {'LONG_RUN': '1'} if count == 128 else {}
                    status, report, logits = self.invoke(
                        f'{binary.name}-{count}', data, '--tokens', str(count),
                        binary=binary, with_logits=binary == self.tail, **env)
                    self.assertEqual(status, 0)
                    record = json.loads(report.read_text())
                    self.assertIs(record['reduce_tail'], binary == self.tail)
                    self.assertIs(record['profile_enabled'], binary == self.profile)
                    self.assertEqual(record['output_ids'], list(range(163, 163+count)))
                    self.assertEqual(record['measured_decode_tokens'], count-1)
                    self.assertEqual(record['decode_seconds'], count-1)
                    self.assertEqual(logits.exists(), binary == self.tail)

    def test_router_mode(self):
        data = struct.pack('<64I', *range(64))
        for i, options in enumerate([(), ('--router-mode', 'stock'),
                                     ('--router-mode=fast', '--tokens', '16'),
                                     ('--tokens', '16', '--router-mode', 'fast')]):
            mode = 'stock' if i < 2 else 'fast'
            env = {} if i < 2 else {'FAST': '1'}
            status, report, _ = self.invoke(f'router{i}', data, *options, **env)
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(report.read_text())['router_mode'], mode)
        for options in [('--router-mode',), ('--router-mode=',), ('--router-mode', 'FAST'),
                        ('--router-mode', 'auto'), ('--router-mode=fast', '--router-mode=stock')]:
            status, report, logits = self.invoke('bad_router', data, *options)
            self.assertEqual(status, 2)
            self.assertFalse(report.exists() or logits.exists())

    def test_invalid_tokens(self):
        data = struct.pack('<64I', *range(64))
        for value in (None, '', '0', '-1', '17', '016', '128x', ' 16', '4294967312'):
            with self.subTest(value=value):
                args = () if value is None else (value,)
                status, report, logits = self.invoke('invalid', data, '--tokens', *args)
                self.assertEqual(status, 2)
                self.assertFalse(report.exists() or logits.exists())

    def test_no_report_on_failure(self):
        data = struct.pack('<64I', *range(64))
        for key in ('BAD_PICK', 'FAIL_STEP', 'FAIL_DRAIN', 'short', 'long', 'range'):
            payload = {'short': data[:-1], 'long': data+b'x',
                       'range': struct.pack('<I', 248320)+data[4:]}.get(key, data)
            status, report, logits = self.invoke(key, payload, **{key: '1'})
            self.assertNotEqual(status, 0)
            self.assertFalse(report.exists() or logits.exists())
