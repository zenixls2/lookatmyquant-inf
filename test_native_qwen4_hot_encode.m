// Share the synthetic index, audited pread and real plan/store implementation.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#define main unused_store_test
#include "test_native_qwen4_hot_store.m"
#undef main
#pragma clang diagnostic pop
#include "native_qwen4_hot_encode.h"

static Buffer *untracked;
static void *gpu_alias;
static uint64_t alias_address;
@implementation Buffer (Encoding)
- (uint64_t)gpuAddress {
    return (__bridge void *)self==gpu_alias ? alias_address : (uintptr_t)self.contents;
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return self==untracked ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
}
@end

@interface Command : NSObject {
@public
    unsigned ends,fail;
    uint32_t seen,tokens[8];
    void *input,*packed,*routes,*signs,*slab;
}
@property(strong) Device *device;
@property(copy) NSString *name;
@property MTLCommandBufferStatus status;
@end
@implementation Command
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (id)computeCommandEncoder { return ends+1==fail ? nil : self; }
- (void)setComputePipelineState:(Command *)p {
    NSString *names[]={@"qwen4_gu_input",@"qwen4_project",@"qwen4_rotate",@"qwen4_swiglu",
        @"qwen4_rotate",@"qwen4_project",@"qwen4_rotate",@"qwen4_scatter"};
    assert([p.name isEqual:names[ends%8]]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    void *ptr=(__bridge void *)b;
    assert(!o);
    if (ends%8==0) assert(ptr==(i==0?input:i==1?signs:packed));
    if (ends%8==1 && !i) assert(ptr==packed);
    if ((ends%8==1 || ends%8==5) && (i==1 || i==2)) assert(ptr==slab);
    if (ends%8==7 && i==1) assert(ptr==routes);
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)n atIndex:(NSUInteger)i {
    const uint32_t *p=bytes;
    if (ends%8==0) {
        assert(i==3 && n<=16);
        memset(tokens,255,sizeof(tokens));
        for (unsigned j=0;j<n/4;++j)
            for (unsigned k=0;k<8;++k)
                if (p[j]&(256u<<k)) tokens[k]=p[j]&255;
    } else if (ends%8==7) {
        assert(i==2 && n && n<=32);
        for (unsigned j=0;j<n/4;++j) {
            assert(p[j]<32 && tokens[j]==p[j]/8 && !(seen&(1u<<p[j])));
            assert((1u<<p[j])>seen);
            seen|=1u<<p[j];
        }
    } else if (i==3) {
        uint64_t expected=ends%8==2 ? UINT64_MAX : ends%8==4 ? SLAB-320 : SLAB-256;
        for (unsigned j=0;j<n/8;++j) assert(((const uint64_t *)bytes)[j]==expected);
    }
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width && t.width==256);
}
- (void)endEncoding { ++ends; }
@end

@implementation Device (Pipelines)
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && err);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    Command *p=[Command new];
    p.device=self;
    p.name=name;
    return p;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(err);
    return fn;
}
@end

int main(void) {
    @autoreleasepool {
        Device *d=[Device new];
        d.maxBufferLength=SLAB;
        void *dev=(__bridge void *)d;
        native_qwen4_hot_index idx={0};
        FILE *files[]={fixture(idx.layers,0),fixture(idx.layers+1,1)};
        idx.layers[0].dn.disabled=0;
        native_qwen4_hot_store *store=native_qwen4_hot_store_create(dev,&idx,2,TOTAL);
        assert(store);
        fclose(files[0]);
        fclose(files[1]);
        const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(store,0);
        const native_qwen4_hot_view *other=native_qwen4_hot_store_layer(store,1);
        native_qwen4_gu_input *gu=native_qwen4_gu_input_create(dev,"gu",NULL,0);
        native_qwen4_cold_chain c={
            .gu=native_qwen4_project_create(dev,"// qwen4_project_v1 2048 16\n",NULL,0),
            .dn=native_qwen4_project_create(dev,"// qwen4_project_v1 512 16\n",NULL,0),
            .rotate=native_qwen4_rotate_create(dev,"rotate",NULL,0),
            .swiglu=native_qwen4_swiglu_create(dev,"swiglu",NULL,0),
            .scatter=native_qwen4_scatter_create(dev,"scatter",NULL,0),.groups=160};
        Buffer * __attribute__((objc_precise_lifetime)) keep[50];
        void *p[10];
        native_qwen4_project_slot slots[8];
        for (unsigned i=0;i<50;++i) {
            keep[i]=[d newBufferWithLength:i<10?262144:32
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            void *ptr=(__bridge void *)keep[i];
            if (i<10) p[i]=ptr;
            else slots[(i-10)/5].buffers[i%5]=ptr;
        }
        for (unsigned i=0;i<7;++i) c.gu_luts[i]=c.dn_luts[i]=p[9];
        native_qwen4_project_arena a;
        assert(!native_qwen4_project_arena_init(&a,slots,8));
        native_qwen4_cold_scratch s={p[2],p[3],p[4],p[5],p[6],p[7]};
        size_t before=reads,allocated=allocations;
        uint32_t ids[32]={0},mask=123;
        unsigned layer=0,rows=4;
        Command *cmd;
#define RESET() do { cmd=[Command new]; cmd.device=d; cmd->input=p[0]; cmd->packed=p[1]; \
    cmd->routes=p[8]; cmd->signs=v->gu_s_in; cmd->slab=v->slab; \
    native_qwen4_project_after_fence(&a); mask=123; } while (0)
#define RUN() native_qwen4_hot_encode(store,layer,ids,rows*8,rows,gu,&c,&a, \
    (__bridge void *)cmd,p[0],p[1],&s,p[8],&mask)
        RESET();
        a.used=8;
        assert(!RUN() && !mask && !cmd->ends && a.used==8);
        RESET();
        for (unsigned i=0;i<32;++i) ids[i]=9;
        a.used=1;
        assert(RUN()==ENOSPC);
        a.used=0;
        ids[31]=256;
        assert(RUN()==EINVAL);
        ids[31]=9;
        layer=1; // fixture deliberately has an invalid DN mask
        assert(RUN()==EINVAL);
        layer=0;
        cmd.status=MTLCommandBufferStatusCommitted;
        assert(RUN()==EINVAL);
        cmd.status=MTLCommandBufferStatusNotEnqueued;
        untracked=keep[1];
        assert(RUN()==EINVAL);
        untracked=nil;
        s.mid=p[0];
        assert(RUN()==EINVAL);
        s.mid=p[4];
        p[1]=v->slab;
        assert(RUN()==EINVAL);
        p[1]=cmd->packed;
        gpu_alias=p[8];
        alias_address=(uintptr_t)[(__bridge Buffer *)other->slab contents]+16;
        assert(RUN()==EINVAL);
        gpu_alias=slots[7].buffers[4];
        alias_address=(uintptr_t)[(__bridge Buffer *)v->gu_s_in contents]+4;
        assert(RUN()==EINVAL);
        alias_address=(uintptr_t)keep[0].contents;
        assert(RUN()==EINVAL && !a.used && mask==123 && !cmd->ends);
        gpu_alias=NULL;
        for (unsigned fail=1;fail<=32;++fail) {
            RESET();
            cmd->fail=fail;
            int rc=RUN();
            if (rc!=EIO || cmd->ends!=fail-1)
                fprintf(stderr,"fail=%u rc=%d ends=%u\n",fail,rc,cmd->ends);
            assert(rc==EIO && mask==123 && cmd->ends==fail-1);
            assert(a.used==2*((fail-1)/8)+((fail-1)%8>=2)+((fail-1)%8>=6));
        }
        for (rows=1;rows<=4;++rows) {
            uint32_t full=UINT32_MAX>>(32-8*rows);
            uint32_t cases[]={full,0x80000001u&full,0xb55aa55bu&full,0};
            for (unsigned k=0;k<4;++k) {
                RESET();
                for (unsigned j=0;j<32;++j) ids[j]=(cases[k]&(1u<<j))?9:10;
                unsigned chunks=(__builtin_popcount(cases[k])+7)/8;
                assert(!RUN() && mask==cases[k] && cmd->seen==mask);
                assert(cmd->ends==8*chunks && a.used==2*chunks);
            }
        }
        assert(reads==before && allocations==allocated);
        native_qwen4_hot_store_destroy(store);
        native_qwen4_gu_input_destroy(gu);
        native_qwen4_project_destroy(c.gu);
        native_qwen4_project_destroy(c.dn);
        native_qwen4_rotate_destroy(c.rotate);
        native_qwen4_swiglu_destroy(c.swiglu);
        native_qwen4_scatter_destroy(c.scatter);
    }
}
