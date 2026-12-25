#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_cold_encode.h"
#include <assert.h>
#include <errno.h>

// Only Metal is mocked. Every encoder and arena operation is real.
@interface Mock : NSObject {
@public
    void *path[8], *slab, *tables[2];
    uint32_t words[8];
}
@property(nonatomic,weak) Mock *device;
@property(nonatomic,copy) NSString *name;
@property BOOL fused;
@property NSUInteger length, count, starts, ends, fail, bindings;
@property MTLStorageMode storageMode;
@property uint64_t gpuAddress;
@property void *contents;
@end

@implementation Mock
// Index in the unfused reference sequence. Fused stage 2 also writes stage 3's output.
- (NSUInteger)stage { return _ends+(_fused && _ends>2); }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && err);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    Mock *p=[Mock new];
    p.device=self;
    p.name=name;
    return p;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn && err);
    return fn;
}
- (id)computeCommandEncoder {
    _bindings=0;
    assert(++_starts<=7 && _starts==_ends+1);
    return _starts==_fail ? nil : self;
}
- (void)setComputePipelineState:(Mock *)p {
    NSString *names[]={@"qwen4_project",@"qwen4_rotate",@"qwen4_swiglu",
        @"qwen4_rotate",@"qwen4_project",@"qwen4_rotate",@"qwen4_scatter"};
    if (_fused) names[2]=@"qwen4_swiglu_dn";
    assert([p.name isEqualToString:names[self.stage]]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(!o && i==_bindings++);
    void *ptr=(__bridge void *)b;
    const unsigned last[]={15,2,1,2,15,2,1};
    NSUInteger stage=self.stage;
    if (!i) assert(ptr==path[stage]);
    else if (_fused && stage==2) assert(i<=2 && ptr==(i==1 ? slab : path[4]));
    else if (i==last[stage]) assert(ptr==path[stage+1]);
    else if (i<=2) assert(ptr==slab);
    else if (i>=6 && i<=12) assert(ptr==tables[stage==4]);
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==_bindings++);
    NSUInteger stage=self.stage;
    if (stage==6) {
        assert(n==4*_count);
        for (unsigned j=0;j<_count;++j) assert(((const uint32_t *)bytes)[j]==31-j);
    } else if (i==3) {
        assert(n==8*_count);
        for (unsigned j=0;j<_count;++j)
            assert(((const uint64_t *)bytes)[j]==(stage==2 || stage==3 ? 64*(j+1) : UINT64_MAX));
    } else {
        assert(i==4 && n==4);
        assert(*(const uint32_t *)bytes==(stage==1 ? 0u : stage==3 ? 1u : 2u));
    }
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    const unsigned expected[]={16,5,_fused ? 4 : 2,5,16,5,3};
    NSUInteger stage=self.stage;
    assert(_bindings==expected[stage] && t.width==256);
    assert(g.width==(stage==0 || stage==4 ? 160 : stage==2 && !_fused ? 2*_count : _count));
}
- (void)endEncoding { ++_ends; }
@end

int main(int argc, const char **argv) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.fused=argc==2 && !strcmp(argv[1],"fused");
        const unsigned steps=d.fused ? 6 : 7;
        d.device=d;
        void *dev=(__bridge void *)d;
        Mock *b[26];
        native_qwen4_project_slot slots[3];
        for (unsigned i=0;i<26;++i) {
            b[i]=[Mock new];
            b[i].device=d;
            b[i].gpuAddress=(i+1)*2097152;
            b[i].length=i<11 ? 1048576 : 32;
            b[i].storageMode=i<11 ? MTLStorageModePrivate : MTLStorageModeShared;
            b[i].contents=b[i]->words;
            void *ptr=(__bridge void *)b[i];
            if (i<8) d->path[i]=ptr;
            else if (i==8) d->slab=ptr;
            else if (i<11) d->tables[i-9]=ptr;
            else slots[(i-11)/5].buffers[(i-11)%5]=ptr;
        }
        native_qwen4_project_arena a;
        assert(!native_qwen4_project_arena_init(&a,slots,3));
        native_qwen4_cold_chain c={
            .gu=native_qwen4_project_create(dev,"// qwen4_project_v1 2048 16\n",NULL,0),
            .dn=native_qwen4_project_create(dev,"// qwen4_project_v1 512 64\n",NULL,0),
            .rotate=native_qwen4_rotate_create(dev,"rotate",NULL,0),
            .swiglu=native_qwen4_swiglu_create(dev,"swiglu",NULL,0),
            .scatter=native_qwen4_scatter_create(dev,"scatter",NULL,0),.groups=160};
        for (unsigned i=0;i<7;++i) {
            c.gu_luts[i]=d->tables[0];
            c.dn_luts[i]=d->tables[1];
        }
        void **p=d->path;
        native_qwen4_cold_scratch s={p[1],p[2],p[3],p[4],p[5],p[6]};
        native_qwen4_route_job jobs[8];
        for (unsigned j=0;j<8;++j)
            jobs[j]=(native_qwen4_route_job){.token=3,.scatter=31-j,
                .gu={.format_id=4,.scale_half=262144,.s_out_bits={128,128}},
                .dn={.format_id=6,.scale_half=262144,.s_in_bits={64*(j+1),64},.s_out_bits={256,256}}};
#define RUN() native_qwen4_cold_encode(&c,&a,dev,jobs,d.count,4,p[0],d->slab,&s,p[7],16,64)
        d.count=8;
        a.used=2;
        assert(RUN()==ENOSPC && a.used==2);
        a.used=SIZE_MAX;
        assert(RUN()==ENOSPC);
        a.used=1;
        for (unsigned i=0;i<8;++i) {
            b[i].length=1;
            assert(RUN()==EINVAL);
            b[i].length=1048576;
        }
        // Early GU writer overlaps a later LUT, then metadata of a prior dispatch.
        b[1].gpuAddress=b[10].gpuAddress-2;
        assert(RUN()==EINVAL);
        b[1].gpuAddress=b[11].gpuAddress;
        assert(RUN()==EINVAL);
        b[1].gpuAddress=4194304;
        b[21].gpuAddress=b[11].gpuAddress;
        assert(RUN()==EINVAL);
        b[21].gpuAddress=22*2097152;
        b[7].storageMode=MTLStorageModeShared;
        b[7].contents=b[21].contents;
        assert(RUN()==EINVAL && !d.starts && a.used==1);
        b[7].storageMode=MTLStorageModePrivate;
        for (unsigned fail=1;fail<=steps;++fail) {
            d.starts=d.ends=0;
            d.fail=fail;
            assert(RUN()==EIO && d.starts==fail && d.ends==fail-1);
            assert(a.used==1+(fail>1)+(fail>steps-2));
            // Mock command discarded; simulate completed prior reader.
            native_qwen4_project_after_fence(&a);
            a.used=1;
        }
        d.fail=0;
        for (unsigned n=1;n<=8;++n) {
            d.starts=d.ends=0;
            d.count=n;
            assert(!RUN() && d.ends==steps && a.used==3);
            assert(b[20]->words[0]==1024 && b[20]->words[1]==n && b[20]->words[2]==1);
            assert(b[25]->words[0]==2048 && b[25]->words[1]==n && b[25]->words[2]==1);
            native_qwen4_project_after_fence(&a);
            a.used=1;
        }
        if (d.fused) {
            native_qwen4_part invalid[]={{0,0},{64,63},{1048576-63,64}};
            for (unsigned i=0;i<3;++i) {
                jobs[7].dn.s_in_bits=invalid[i];
                d.starts=d.ends=0;
                assert(RUN()==EIO && d.starts==2 && a.used==2);
                native_qwen4_project_after_fence(&a);
                a.used=1;
            }
        }
        native_qwen4_project_destroy(c.gu);
        native_qwen4_project_destroy(c.dn);
        native_qwen4_rotate_destroy(c.rotate);
        native_qwen4_swiglu_destroy(c.swiglu);
        native_qwen4_scatter_destroy(c.scatter);
    }
}
