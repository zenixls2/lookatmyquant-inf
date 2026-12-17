"""CPU-only routing tests. Audit every plan pread against the index whitelist."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.experts import test_native_qwen4_hot_index as fixtures


DRIVER = r'''
#include "native_qwen4_hot_plan.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const native_qwen4_hot_layer *layer;
static size_t reads;
static int inject;
static int within(native_qwen4_part part,size_t offset,size_t n) {
    return offset>=part.offset && offset-part.offset<=part.bytes &&
           n<=part.bytes-(offset-part.offset);
}
static ssize_t audited(int fd,void *buf,size_t n,off_t offset) {
    assert(fd==layer->fd && offset>=0 && n && n<=1024);
    int ok=0;
    for (unsigned dn=0;dn<2;++dn) {
        const native_qwen4_hot_side *s=dn ? &layer->dn : &layer->gu;
        ok|=within(s->fmt,offset,n) || within(s->hot_slot,offset,n);
        for (unsigned k=0;k<3;++k) ok|=within(s->formats[k].eids,offset,n);
    }
    assert(ok);
    if (inject==1) { inject=2; errno=EINTR; return -1; }
    if (inject==2 && n>17) n=17;
    if (inject==3) return 0;
    ssize_t result=pread(fd,buf,n,offset);
    if (result>0) reads+=result;
    return result;
}
#define pread audited
#include "native_qwen4_hot_plan.c"
#undef pread

static void check_side(const native_qwen4_hot_copy *c,native_qwen4_binding b,unsigned dn) {
    assert(b.format_id>=4 && b.format_id<=(dn?6u:5u));
    assert(c[0].slab_offset==4*b.code_word && c[1].slab_offset==2*b.scale_half);
    assert(c[0].bytes==(b.format_id-2)*(dn?131072:262144));
    assert(c[1].bytes==(dn?4096:2048));
    assert((b.code_word+c[0].bytes/4)*2==b.scale_half);
    if (dn) assert(b.s_in_bits.offset==c[2].slab_offset && b.s_in_bits.bytes==64);
    else assert(!b.s_in_bits.offset && !b.s_in_bits.bytes);
    assert(b.s_out_bits.offset==c[2+dn].slab_offset && b.s_out_bits.bytes==(dn?256:128));
}

int main(int argc,char **argv) {
    assert(argc==3);
    int installed=!strcmp(argv[2],"installed");
    unsigned layers=installed ? 40 : 1;
    native_qwen4_hot_index *idx=native_qwen4_hot_index_open(argv[1],layers);
    assert(idx && !native_qwen4_hot_plan_create(idx,layers));
    size_t total=0,bytes=0;
    for (unsigned i=0;i<layers;++i) {
        layer=native_qwen4_hot_index_layer(idx,i);
        reads=0;
        native_qwen4_hot_plan *p=native_qwen4_hot_plan_create(idx,i);
        if (!strcmp(argv[2],"reject")) {
            assert(!p && errno==EINVAL);
            native_qwen4_hot_index_destroy(idx);
            return 0;
        }
        assert(p && p->count==layer->count && p->fd==layer->fd);
        assert(reads==2560+8*p->count && reads<=4608);
        assert(p->gu_s_in.offset==layer->gu_s_in.offset && p->gu_s_in.bytes==2048);
        assert(p->gu_disabled==layer->gu.disabled && p->dn_disabled==layer->dn.disabled);
        assert(p->copy_count==7*p->count && p->copy_count<=NATIVE_QWEN4_HOT_MAX_COPIES);
        size_t cursor=0;
        for (size_t j=0;j<p->copy_count;++j) {
            native_qwen4_hot_copy c=p->copies[j];
            assert(c.slab_offset==cursor && !(cursor%64));
            assert(c.file_offset>=layer->data_offset && c.file_offset+c.bytes<=layer->file_bytes);
            cursor+=c.bytes;
        }
        assert(cursor==p->slab_bytes && cursor<=NATIVE_QWEN4_HOT_MAX_BYTES);
        total+=p->count;
        bytes+=cursor;
        unsigned pos=0;
        for (unsigned e=0;e<256;++e) {
            native_qwen4_route_job job={.token=99};
            int rc=native_qwen4_hot_plan_job(p,e,31,4,&job);
            if (!layer->hot[e]) { assert(rc==ENOENT && job.token==99); continue; }
            assert(!rc && job.token==3 && job.scatter==31);
            check_side(p->copies+pos,job.gu,0);
            check_side(p->copies+pos+3,job.dn,1);
            if (!installed) {
                unsigned rank=pos/7;
                assert(p->copies[pos].file_offset==layer->gu.formats[1].weights.codes.offset+
                       (253-rank)*786432);
                assert(p->copies[pos+3].file_offset==layer->dn.formats[2].weights.codes.offset+
                       ((rank+253)%254)*524288);
            }
            native_qwen4_route_job again;
            assert(!native_qwen4_hot_plan_job(p,e,6,1,&again));
            assert(!again.token && again.scatter==6 && again.gu.code_word==job.gu.code_word);
            pos+=7;
        }
        assert(pos==p->copy_count);
        native_qwen4_route_job out={.scatter=55};
        assert(native_qwen4_hot_plan_job(p,256,0,1,&out)==EINVAL);
        assert(native_qwen4_hot_plan_job(p,0,8,1,&out)==EINVAL);
        assert(native_qwen4_hot_plan_job(p,0,0,5,&out)==EINVAL && out.scatter==55);
        if (!installed) {
            inject=1;
            native_qwen4_hot_plan *q=native_qwen4_hot_plan_create(idx,i);
            assert(q && !memcmp(q,p,sizeof(*p)));
            native_qwen4_hot_plan_destroy(q);
            inject=3;
            assert(!native_qwen4_hot_plan_create(idx,i) && errno==EIO);
        }
        native_qwen4_hot_plan_destroy(p);
    }
    if (installed) {
        assert(total==1345);
        printf("%zu experts, %zu slab bytes, %zu routing bytes\n",total,bytes,2560*layers+8*total);
    }
    native_qwen4_hot_index_destroy(idx);
}
'''


class HotPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / 'plan'
        subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                        '-framework', 'Foundation', 'native_qwen4_index.m',
                        'native_qwen4_hot_index.m', '-x', 'c', '-', '-o', cls.exe],
                       input=DRIVER, text=True, check=True, cwd=ROOT)

    def fixture(self):
        # Reuse the sparse header fixture; populate only the routing arrays.
        f = fixtures.HotIndexTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.write()
        self.file = f.file
        with f.file.open('rb', buffering=0) as stream:
            base = 8 + int.from_bytes(stream.read(8), 'little')
        self.offsets = {k[4:]: base+t['data_offsets'][0] for k, t in f.h.items()
                        if k.endswith(('.fmt', '.hot_slot', '.eids'))}
        hot = [i for i in range(256) if i not in (1, 254)]
        for side, codec, order in [('gu', 2, hot[::-1]), ('dn', 3, hot[1:]+hot[:1])]:
            fmt = [codec]*256
            fmt[1] = fmt[254] = 1
            slots = [-1]*256
            for j, e in enumerate(order):
                slots[e] = j
            self.put(side+'.fmt', 0, fmt)
            self.put(side+'.hot_slot', 0, slots)
            self.put(f'{side}.rtr{codec+1}.eids', 0, order)

    def put(self, name, slot, values):
        code = 'B' if name.endswith('.fmt') else 'i'
        with self.file.open('r+b', buffering=0) as stream:
            stream.seek(self.offsets[name]+slot*struct.calcsize(code))
            stream.write(struct.pack('<'+code*len(values), *values))

    def test_permutation_and_io(self):
        self.fixture()
        subprocess.run([self.exe, self.file.parent, 'valid'], check=True)

    def test_invalid_maps(self):
        for name, i, value in [
            ('gu.fmt', 0, 3), ('dn.fmt', 0, 0), ('dn.fmt', 1, 255),
            ('gu.fmt', 0, 1), ('gu.hot_slot', 1, 0), ('dn.hot_slot', 254, -2),
            ('gu.hot_slot', 0, -1), ('gu.hot_slot', 0, 254), ('dn.hot_slot', 0, 0),
            ('gu.rtr3.eids', 0, 1), ('dn.rtr4.eids', 0, 256),
            ('gu.rtr3.eids', 1, 255), ('dn.rtr4.eids', 0, -1),
        ]:
            with self.subTest(name=name, slot=i, value=value):
                self.fixture()
                self.put(name, i, [value])
                subprocess.run([self.exe, self.file.parent, 'reject'], check=True)

    @unittest.skipUnless(os.getenv('QWEN4_SPLIT_MODEL'), 'optional installed split checkpoint')
    def test_installed(self):
        subprocess.run([self.exe, os.environ['QWEN4_SPLIT_MODEL'], 'installed'], check=True)


if __name__ == '__main__':
    unittest.main()
