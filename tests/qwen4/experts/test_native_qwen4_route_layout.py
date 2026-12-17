"""CPU-only split index -> route plan -> simulated stage callback ranges."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.experts.test_native_qwen4_index import record


DRIVER = r'''
#include "native_qwen4_route_layout.h"
#include <assert.h>
#include <errno.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    native_qwen4_index *index = native_qwen4_index_open(argv[1], 1);
    assert(index);
    const native_qwen4_archive *a = native_qwen4_index_archive(index);
    const size_t stride = (a->records[1].bytes + 4095) & ~(size_t)4095;
    native_qwen4_cold_stats stats = {.slots=2, .slot_bytes=stride, .slab_bytes=2*stride};
    uint32_t ids[32];
    uint8_t hot[32];
    for (unsigned i=0; i<32; ++i) {
        ids[i] = i%8 == 7 ? 1 : i%2 ? 255 : 0;
        hot[i] = ids[i] == 1;
    }
    native_qwen4_route_layout l;
    #define KEYS(layer,n,rows) native_qwen4_route_keys(index,layer,ids,hot,n,rows,&stats,&l)
    assert(KEYS(1,8,1)==EINVAL && KEYS(0,8,0)==EINVAL && KEYS(0,40,5)==EINVAL);
    assert(KEYS(0,7,1)==EINVAL);
    ids[7]=256;
    assert(KEYS(0,8,1)==EINVAL);
    ids[7]=1;
    hot[7]=2;
    assert(KEYS(0,8,1)==EINVAL);
    hot[7]=0;
    assert(KEYS(0,8,1)==ENOENT);
    hot[7]=1;
    for (unsigned rows=1; rows<=4; ++rows) assert(!KEYS(0,rows*8,rows));
    for (unsigned i=0; i<32; ++i)
        assert(l.keys[i] == (hot[i] ? UINT32_MAX : i%2));

    native_qwen4_route_plan p;
    assert(native_qwen4_plan_routes(l.keys,32,4,a->count,stats.slots,&p));
    assert(p.unique==2 && p.batches==1 && p.job_offset[1]==28);
    /* Slab slots need not match record order. */
    native_qwen4_stage_range ranges[]={{stride,a->records[0].bytes},{0,a->records[1].bytes}};
    native_qwen4_route_job out[8];
    unsigned seen[32]={0};
    for (size_t first=0; first<28; first+=8) {
        size_t n=first==24 ? 4 : 8;
        assert(!native_qwen4_route_bind(&l,ranges,2,p.jobs+first,n,out));
        for (size_t i=0; i<n; ++i) {
            unsigned j=out[i].scatter;
            assert(j==p.jobs[first+i].scatter && out[i].token==j/8);
            ++seen[j];
            native_qwen4_binding gu=out[i].gu, dn=out[i].dn;
            size_t base=j%2 ? 0 : stride;
            size_t gu_scale=base+(2+j%2)*262144;
            size_t dn_code=gu_scale+2048+128;
            size_t dn_scale=dn_code+(3+j%2)*131072;
            assert(gu.format_id==4+j%2 && dn.format_id==5+j%2);
            assert(gu.code_word==base/4 && gu.scale_half==gu_scale/2);
            assert(!gu.s_in_bits.offset && !gu.s_in_bits.bytes);
            assert(gu.s_out_bits.offset==gu_scale+2048 && gu.s_out_bits.bytes==128);
            assert(dn.code_word==dn_code/4 && dn.scale_half==dn_scale/2);
            assert(dn.s_in_bits.offset==dn_scale+4096 && dn.s_in_bits.bytes==64);
            assert(dn.s_out_bits.offset==dn_scale+4160 && dn.s_out_bits.bytes==256);
        }
    }
    for (unsigned i=0; i<32; ++i) assert(seen[i]==!hot[i]);

    #define BIND(v,n) native_qwen4_route_bind(&l,ranges,v,p.jobs,n,out)
    native_qwen4_route_job saved[8];
    memcpy(saved,out,sizeof(out));
    assert(BIND(1,2)==EINVAL && BIND(2,9)==EINVAL && BIND(2,0)==EINVAL);
    p.jobs[1].view=0;
    assert(BIND(2,2)==EINVAL);
    p.jobs[1].view=1;
    p.jobs[1].scatter=255;
    assert(BIND(2,2)==EINVAL);
    p.jobs[1].scatter=1;
    ranges[1].bytes--;
    assert(BIND(2,2)==EINVAL);
    ranges[1].bytes++;
    ranges[1].offset=1;
    assert(BIND(2,2)==EINVAL);
    ranges[1].offset=stride;
    assert(BIND(2,2)==EINVAL);
    ranges[1].offset=UINT64_MAX-4095;
    assert(BIND(2,2)==EOVERFLOW);
    ranges[1].offset=0;
    l.entries[1].gu.rtr_bits=4;
    assert(BIND(2,2)==EINVAL);
    l.entries[1].gu.rtr_bits=3;
    l.entries[1].dn.scales.offset=SIZE_MAX;
    assert(BIND(2,2)==EINVAL);
    assert(!KEYS(0,32,4));
    l.slab_bytes=SIZE_MAX;
    ranges[1].offset=((1ULL<<33)/stride+1)*stride;
    assert(BIND(2,2)==EOVERFLOW);
    ranges[1].offset=((1ULL<<34)/stride+1)*stride;
    assert(BIND(2,2)==EOVERFLOW);
    assert(!memcmp(saved,out,sizeof(out)));
    stats.slots=1;
    assert(KEYS(0,32,4)==EINVAL);
    stats.slab_bytes=stride;
    ranges[0].offset=0;
    assert(!KEYS(0,32,4));
    assert(l.plan.batches==2);
    assert(!native_qwen4_route_bind(&l,ranges,1,l.plan.jobs,8,out));
    ranges[0]=(native_qwen4_stage_range){0,a->records[1].bytes};
    assert(!native_qwen4_route_bind(&l,ranges,1,l.plan.jobs+l.plan.job_offset[1],8,out));
    assert(out[0].scatter==1 && out[0].gu.format_id==5);
    memset(hot,1,sizeof(hot));
    assert(!KEYS(0,32,4) && !l.plan.batches && BIND(1,1)==EINVAL);
    native_qwen4_index_destroy(index);
}
'''


class RouteLayoutTest(unittest.TestCase):
    def test_synthetic_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = record(0, 2, 3)
            second = record((first['nbytes']+4095) & ~4095, 3, 4)
            blob = root/'layer_00_cold.bin'
            with blob.open('wb') as f:
                f.truncate(second['offset'] + ((second['nbytes']+4095) & ~4095))
            experts = dict(num_experts=256, hidden_size=2048, intermediate_size=512,
                           cold_count=2, hot_count=254, cold_file=blob.name,
                           cold_index={'0': first, '255': second})
            (root/'layer_00_meta.json').write_text(json.dumps(
                dict(layer_idx=0, is_split=True, experts=experts)))
            exe = root/'layout'
            subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            '-framework', 'Foundation', 'native_qwen4_index.m',
                            'native_qwen4_routes.c', 'native_qwen4_route_layout.c',
                            '-x', 'c', '-', '-o', exe], input=DRIVER, text=True,
                           check=True, cwd=ROOT)
            subprocess.run([exe, root], check=True, timeout=30)
