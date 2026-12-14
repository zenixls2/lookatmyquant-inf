"""CPU-only. Set QWEN4_SPLIT_MODEL to also check installed metadata and file sizes."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


DRIVER = r'''
#include "native_qwen4_index.h"
#include <assert.h>
#include <fcntl.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 3);
    int installed = !strcmp(argv[2], "installed");
    size_t layers = installed ? 40 : 2;
    native_qwen4_index *s = native_qwen4_index_open(argv[1], layers);
    if (!strcmp(argv[2], "reject")) {
        assert(!s);
        return 0;
    }
    assert(s);
    uint32_t gu = 99, dn = 98;
    assert(!native_qwen4_index_rotation_masks(NULL, 0, &gu, &dn));
    assert(!native_qwen4_index_rotation_masks(s, layers, &gu, &dn));
    assert(!native_qwen4_index_rotation_masks(s, 0, NULL, &dn));
    assert(!native_qwen4_index_rotation_masks(s, 0, &gu, NULL));
    assert(!native_qwen4_index_rotation_masks(s, 0, &gu, &gu));
    assert(gu == 99 && dn == 98);
    if (!strcmp(argv[2], "missing")) {
        assert(!native_qwen4_index_rotation_masks(s, 1, &gu, &dn));
        assert(gu == 99 && dn == 98);
        native_qwen4_index_destroy(s);
        return 0;
    }
    const native_qwen4_archive *a = native_qwen4_index_archive(s);
    assert(a->files == layers && a->count == (installed ? 8895 : 4));
    native_qwen4_expert e;
    size_t count = 0;
    for (unsigned l = 0; l < layers; ++l) {
        assert(native_qwen4_index_rotation_masks(s, l, &gu, &dn));
        if (installed || l == 0) assert(!gu && !dn);
        else assert(gu == (1u<<5) && dn == ((1u<<4) | (1u<<6)));
        for (unsigned i = 0; i < 256; ++i) {
            if (!native_qwen4_index_lookup(s, l, i, &e)) continue;
            assert(e.key == count++);
            native_qwen4_cold_record r = a->records[e.key];
            assert(r.file == l && !(r.offset % 4096));
            assert(e.gu.codes.offset == 0 && !e.gu.s_in_bits.bytes);
            assert(e.dn.s_out_bits.offset + e.dn.s_out_bits.bytes == r.bytes);
        }
    }
    assert(count == a->count);
    if (installed) {
        native_qwen4_index_destroy(s);
        return 0;
    }
    assert(!native_qwen4_index_lookup(s, 0, 1, &e));
    assert(!native_qwen4_index_lookup(s, 2, 0, &e));
    assert(!native_qwen4_index_lookup(s, 0, 256, &e));
    assert(native_qwen4_index_lookup(s, 1, 255, &e) && e.key == 3);
    assert(e.gu.rtr_bits == 3 && e.dn.rtr_bits == 4);
    assert(e.gu.scales.offset == 786432 && e.gu.s_out_bits.offset == 788480);
    assert(e.dn.codes.offset == 788608 && e.dn.codes.bytes == 524288);
    assert(e.dn.s_in_bits.offset == 1316992 && e.dn.s_in_bits.bytes == 64);
    int fd = a->fds[1];
    assert((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
    native_qwen4_cold *store = native_qwen4_cold_create(
        a->fds, a->files, a->records, a->count, 2*1024*1024, 1);
    assert(store);
    native_qwen4_index_destroy(s);
    assert(fcntl(fd, F_GETFD) == -1);
    native_qwen4_cold_view view;
    assert(native_qwen4_cold_submit(store, &e.key, 1));
    assert(native_qwen4_cold_wait(store, &view, 1));
    assert(!memcmp((const char *)view.data + e.dn.codes.offset, "test", 4));
    native_qwen4_cold_destroy(store);
}
'''


def record(offset, gu, dn):
    parts = []

    def add(side, name, dtype, shape, size):
        parts.append(dict(side=side, name=name, dtype=dtype, shape=shape, nbytes=size))

    add('gu', 'codes', 'int32', [1024, gu * 64], gu * 262144)
    add('gu', 'scales', 'float16', [1024], 2048)
    add('gu', 's_out_bits', 'uint8', [128], 128)
    add('dn', 'codes', 'int32', [2048, dn * 16], dn * 131072)
    add('dn', 'scales', 'float16', [2048], 4096)
    add('dn', 's_in_bits', 'uint8', [64], 64)
    add('dn', 's_out_bits', 'uint8', [256], 256)
    return dict(offset=offset, gu_fmt=f'rtr{gu}', dn_fmt=f'rtr{dn}', parts=parts,
                nbytes=sum(p['nbytes'] for p in parts))


class IndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / 'index'
        subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                        '-framework', 'Foundation', 'native_qwen4_index.m',
                        'native_qwen4_cold.c', '-x', 'c', '-', '-o', cls.exe],
                       input=DRIVER, text=True, check=True, cwd=Path(__file__).resolve().parent)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for layer in range(2):
            self.meta = self.root / f'layer_{layer:02}_meta.json'
            self.bin = self.root / f'layer_{layer:02}_cold.bin'
            first = record(0, 2, 3)
            second = record((first['nbytes'] + 4095) & ~4095, 3, 4)
            with self.bin.open('wb') as f:
                f.truncate(second['offset'] + ((second['nbytes'] + 4095) & ~4095))
                f.seek(second['offset'] + 788608)
                f.write(b'test' if layer else b'xxxx')
            experts = dict(num_experts=256, hidden_size=2048, intermediate_size=512,
                           cold_count=2, hot_count=254, cold_file=self.bin.name,
                           cold_index={'255': second, '0': first},
                           gu_formats={'rtr2': {}, 'rtr3': {'out_rot': False}} if layer else ['rtr2'],
                           dn_formats={'rtr2': {'out_rot': False}, 'rtr3': {'out_rot': True},
                                       'rtr4': {'out_rot': False}} if layer else {'rtr3': {}})
            self.text = json.dumps(dict(layer_idx=layer, is_split=True, experts=experts))
            self.meta.write_text(self.text)

    def test_reader_ownership_and_mapping(self):
        subprocess.run([self.exe, self.root, 'valid'], check=True)

    def test_invalid(self):
        for old, new in [
            ('"255":', '"0255":'), ('"255":', '"256":'), ('"255":', '"255": {}, "255":'),
            ('"offset": 0', '"offset": 1, "off\\u0073et": 0'),
            ('"offset": 925696', '"offset": 0'), ('"offset": 0', '"offset": false'),
            ('"offset": 0', '"offset": 0.0'), ('"offset": 0', '"offset": -1'),
            ('"offset": 0', '"offset": 18446744073709551616'),
            ('"nbytes": 924096', '"nbytes": 924097'), ('"nbytes": 64', '"nbytes": 65'),
            ('[1024, 192]', '[1024, 18446744073709551615]'), ('[1024, 192]', '[192, 1024]'),
            ('"rtr3"', '"rtr4"'), ('"rtr4"', '"lm5"'), ('"int32"', '"float32"'),
            ('"s_in_bits"', '"s_out_bits"'), ('"parts": [', '"parts": [null,'),
            ('"cold_count": 2', '"cold_count": 3'), ('"layer_idx": 1', '"layer_idx": true'),
            ('"out_rot": false', '"out_rot": true, "out_rot": false'),
            (self.bin.name, '../' + self.bin.name), (self.bin.name, str(self.bin)),
            (self.bin.name, 'layer_00_cold.bin'), ('"experts": {', '"experts": null, "x": {'),
        ]:
            with self.subTest(old=old, new=new):
                self.assertIn(old, self.text)
                self.meta.write_text(self.text.replace(old, new, 1))
                subprocess.run([self.exe, self.root, 'reject'], check=True)

    def test_rotation_metadata(self):
        for key, value in [
            ('gu_formats', None), ('gu_formats', 1), ('gu_formats', ['rtr2', 'rtr2']),
            ('gu_formats', {'rtr4': {}}), ('dn_formats', ['unknown']),
            ('dn_formats', [None]), ('dn_formats', {'rtr3': False}),
            ('dn_formats', {'rtr2': None}), ('dn_formats', {'rtr4': []}),
            *[('gu_formats', {'rtr3': {'out_rot': bad}})
              for bad in (None, 0, 1, 'false', [], {})],
        ]:
            with self.subTest(key=key, value=value):
                meta = json.loads(self.text)
                meta['experts'][key] = value
                self.meta.write_text(json.dumps(meta))
                subprocess.run([self.exe, self.root, 'reject'], check=True)
        meta = json.loads(self.text)
        for key, mode in [('gu_formats', 'reject'), ('dn_formats', 'missing')]:
            del meta['experts'][key]
            self.meta.write_text(json.dumps(meta))
            subprocess.run([self.exe, self.root, mode], check=True)

    def test_files(self):
        for path in (self.meta, self.bin):
            target = path.rename(self.root / 'other')
            path.symlink_to(target)
            subprocess.run([self.exe, self.root, 'reject'], check=True)
            target.replace(path)
        self.bin.write_bytes(b'')
        subprocess.run([self.exe, self.root, 'reject'], check=True)

    @unittest.skipUnless(os.getenv('QWEN4_SPLIT_MODEL'), 'optional metadata check')
    def test_installed_metadata_only(self):
        subprocess.run([self.exe, os.environ['QWEN4_SPLIT_MODEL'], 'installed'], check=True)


if __name__ == '__main__':
    unittest.main()
