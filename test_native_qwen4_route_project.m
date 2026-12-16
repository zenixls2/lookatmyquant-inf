/* Reuse the project test's CPU-only device/encoder and binding assertions. */
#define main project_mock_original_main
#include "test_native_qwen4_project.m"
#undef main
#include "native_qwen4_route_project.h"
#include <errno.h>
#include <string.h>

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=256;
        void *dev=(__bridge void *)d;
        native_qwen4_project *gu=native_qwen4_project_create(dev,
            "// qwen4_project_v1 2048 48\n",NULL,0);
        native_qwen4_project *dn=native_qwen4_project_create(dev,
            "// qwen4_project_v1 512 112\n",NULL,0);
        assert(gu && dn);
        __attribute__((objc_precise_lifetime)) Mock *keep[22];
        void *raw[22];
        uint32_t words[2][5][8]={0};
        native_qwen4_project_slot slots[2];
        for (unsigned i=0; i<22; ++i) {
            Mock *b=[Mock new];
            keep[i]=b;
            raw[i]=(__bridge void *)b;
            b.device=d;
            b.length=4*1024*1024;
            if (i<10) {
                slots[i/5].buffers[i%5]=raw[i];
                b.contents=words[i/5][i%5];
                b.length=i%5==4 ? 16 : 32;
            }
        }
        native_qwen4_project_arena arena={0};
        #define INIT() native_qwen4_project_arena_init(&arena,slots,2)
        keep[9].contents=words[0][0]+1;
        assert(INIT()==EINVAL);
        keep[9].contents=words[1][4];
        keep[8].storageMode=MTLStorageModePrivate;
        assert(INIT()==EINVAL);
        keep[8].storageMode=MTLStorageModeShared;
        keep[8].length=31;
        assert(INIT()==EINVAL);
        keep[8].length=32;
        assert(!INIT());

        native_qwen4_route_job jobs[3]={
            {.token=3,.scatter=31,.gu={4,0,262144,{0},{0}},.dn={5,131616,459840,{0},{0}}},
            {.token=0,.scatter=2,.gu={5,524288,1441792,{0},{0}},.dn={6,721440,1705024,{0},{0}}},
            {.token=1,.scatter=10,.gu={4,0,262144,{0},{0}},.dn={5,131616,459840,{0},{0}}}
        };
        void *expected[16]={raw[10],raw[11],raw[11],raw[0],raw[1],raw[2],
            raw[12],raw[13],raw[14],raw[15],raw[16],raw[17],raw[18],
            raw[3],raw[4],raw[19]};
        d.expected=expected;
        #define RUN(p,side,n) native_qwen4_route_project(&arena,p,side,dev,jobs,n, \
            expected[0],raw[11],raw+12,expected[15],160)
        #define GU() RUN(gu,NATIVE_QWEN4_GU,3)
        assert(RUN(gu,NATIVE_QWEN4_GU,9)==EINVAL);
        assert(RUN(gu,2,3)==EINVAL);
        jobs[0].scatter=32;
        assert(GU()==EINVAL);
        jobs[0].scatter=31;
        jobs[0].token=0;
        assert(GU()==EINVAL);
        jobs[0].token=3;
        jobs[2].scatter=31; jobs[2].token=3;
        assert(GU()==EINVAL);
        jobs[2].scatter=10; jobs[2].token=1;
        jobs[0].gu.format_id=6;
        assert(GU()==EINVAL);
        jobs[0].gu.format_id=4;
        jobs[0].gu.code_word=UINT32_MAX;
        assert(GU()==EINVAL);
        jobs[0].gu.code_word=0;
        keep[11].length=1024;
        assert(GU()==EINVAL);
        keep[11].length=4*1024*1024;
        keep[10].length=3*4096-1;
        assert(GU()==EIO);
        keep[10].length++;
        assert(RUN(dn,NATIVE_QWEN4_GU,3)==EIO);
        assert(!arena.used && !d.starts);
        assert(!GU() && arena.used==1 && d.ends==1);
        uint32_t first[5][8]={{4,5,4},{0,524288,0},{262144,1441792,262144},
                              {0,1,2},{1024,3,1,160}};
        assert(!memcmp(first,words[0],sizeof(first)));
        d.bindings=0;
        expected[0]=raw[20];
        expected[15]=raw[21];
        for (unsigned i=0;i<5;++i) expected[i<3 ? 3+i : 10+i]=raw[5+i];
        assert(!RUN(dn,NATIVE_QWEN4_DN,3) && arena.used==2 && d.ends==2);
        uint32_t second[5][8]={{5,6,5},{131616,721440,131616},{459840,1705024,459840},
                               {0,1,2},{2048,3,1,160}};
        assert(GU()==ENOSPC && d.starts==2);
        assert(!memcmp(first,words[0],sizeof(first)));
        assert(!memcmp(second,words[1],sizeof(second)));
        native_qwen4_project_after_fence(&arena);
        d.bindings=0;
        for (unsigned i=0;i<5;++i) expected[i<3 ? 3+i : 10+i]=raw[i];
        assert(!RUN(dn,NATIVE_QWEN4_DN,1) && arena.used==1 && d.ends==3);
        assert(words[0][4][0]==2048 && words[0][4][1]==1);
        native_qwen4_project_destroy(gu);
        native_qwen4_project_destroy(dn);
    }
    return 0;
}
