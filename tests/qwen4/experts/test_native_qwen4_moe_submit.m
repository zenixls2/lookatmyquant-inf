// Real synthetic-file hot store; replace only the index accessors and Metal.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#define main unused_store_test
#include "test_native_qwen4_hot_store.m"
#undef main
#pragma clang diagnostic pop
#include "native_qwen4_moe_submit.h"

struct native_qwen4_index { native_qwen4_archive archive; };
static int mismatch,conflict;
const native_qwen4_archive *native_qwen4_index_archive(const native_qwen4_index *idx) {
    return &idx->archive;
}
int native_qwen4_index_rotation_masks(const native_qwen4_index *idx,uint32_t layer,
                                     uint32_t *gu,uint32_t *dn) {
    if (layer>=idx->archive.files) return 0;
    *gu=mismatch?0:16;
    *dn=16;
    return 1;
}
int native_qwen4_index_lookup(const native_qwen4_index *idx,uint32_t layer,
                             uint32_t e,native_qwen4_expert *out) {
    if (layer>=idx->archive.files || (e==9+layer && !conflict) || e==255) return 0;
    *out=(native_qwen4_expert){
        .key=layer,
        .gu={2,{0,524288},{524288,2048},{0,0},{526336,128}},
        .dn={2,{526464,262144},{788608,4096},{792704,64},{792768,256}}};
    return 1;
}

enum { HOT=1,COLD,REDUCE };
#ifndef NATIVE_QWEN4_T1_REDUCE_TAIL
#define NATIVE_QWEN4_T1_REDUCE_TAIL 0
#endif
static unsigned commits[4],waits[4],fail_kind,error_kind,busy_kind,encoded_reduce;
static uint32_t expected,full,seen;
static void *signs,*slab,*stage,*reduction[4],*alias_ptr;
static native_qwen4_project_arena *arenas[3];
static int first_fd=-1;
static BOOL verify_stage;

@implementation Buffer (Address)
- (uint64_t)gpuAddress {
    return (__bridge void *)self==alias_ptr ?
        (uintptr_t)[(__bridge Buffer *)signs contents]+8 : (uintptr_t)self.contents;
}
@end

@interface Mock : Device
@property(nonatomic,weak) Mock *device;
@property(copy) NSString *name;
@property unsigned kind,ends;
@property BOOL committed;
@property BOOL tail;
@property uint32_t scatter;
@end
@implementation Mock
- (Buffer *)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)options {
    Buffer *b=[super newBufferWithLength:n options:options|MTLResourceHazardTrackingModeTracked];
    if (options==MTLResourceStorageModeShared) {
        free(b.contents);
        void *mem;
        assert(!posix_memalign(&mem,4096,n));
        b.contents=mem;
        stage=(__bridge void *)b;
    }
    return b;
}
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
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err { return fn; }
- (id)commandBuffer {
    Mock *cb=[Mock new];
    cb.device=self;
    return cb;
}
- (id)computeCommandEncoder {
    assert(!_committed);
    if (fail_kind==REDUCE && _ends==8) return nil;
    if (_kind && _kind==fail_kind && _ends==5) return nil;
    return self;
}
- (void)setComputePipelineState:(Mock *)p {
    if ([p.name isEqual:@"qwen4_reduce"]) {
        if (NATIVE_QWEN4_T1_REDUCE_TAIL && full==255) {
            assert(_kind==(expected==full?HOT:COLD) && _ends==8);
            assert(!_tail && (seen|_scatter)==full && arenas[_kind]->used);
            _tail=YES;
            ++encoded_reduce;
            return;
        }
        assert((!error_kind || error_kind==REDUCE) &&
               (!busy_kind || busy_kind==REDUCE) && !fail_kind && seen==full);
        assert(!arenas[HOT]->used && !arenas[COLD]->used);
        assert(commits[HOT]==waits[HOT] && commits[COLD]==waits[COLD]);
        _kind=REDUCE;
        ++encoded_reduce;
    }
}
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    void *ptr=(__bridge void *)b;
    assert(!o);
    if (_kind==REDUCE || _tail) { assert(i<4 && ptr==reduction[i]); return; }
    if (_ends%8==0 && i==1) assert(ptr==signs);
    if (_ends%8==1 && i==1) {
        assert(ptr==slab || ptr==stage);
        _kind=ptr==slab ? HOT : COLD;
        if (_kind==COLD && expected) {
            assert(commits[HOT]==1 && !waits[HOT] && arenas[HOT]->used);
            if (verify_stage) {
                assert(*(uint8_t *)[b contents]==73);
                verify_stage=NO;
            }
        }
    }
    if (_ends%8==7 && i==1) assert(ptr==reduction[0]);
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_ends%8==7) {
        assert(i==2 && n<=32);
        for (unsigned j=0;j<n/4;++j) {
            uint32_t bit=1u<<((const uint32_t *)p)[j];
            assert(!(_scatter&bit));
            _scatter|=bit;
        }
    }
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width && t.width==256);
}
- (void)endEncoding { ++_ends; }
- (void)commit {
    assert(!_committed && _kind);
    if (_kind!=REDUCE) {
        assert(_ends%8==_tail && arenas[_kind]->used==_ends/4);
        assert(!(seen&_scatter) && _scatter==(_kind==HOT?expected:full^expected));
        seen|=_scatter;
        if (_kind==HOT && first_fd>=0) {
            // First cold miss must observe a byte written at hot commit.
            assert(pwrite(first_fd,"\111",1,0)==1);
            first_fd=-1;
            verify_stage=YES;
        }
    }
    ++commits[_kind];
    _committed=YES;
}
- (void)waitUntilCompleted {
    assert(_committed && (_kind==REDUCE || arenas[_kind]->used));
#if NATIVE_QWEN4_PROFILE
    // An empty mock wait can start and finish within one timer tick.
    [NSThread sleepForTimeInterval:0.000001];
#endif
    ++waits[_kind];
}
- (MTLCommandBufferStatus)status {
    if (!_committed) return MTLCommandBufferStatusNotEnqueued;
    if (_kind==busy_kind) return MTLCommandBufferStatusScheduled;
    if (_kind==error_kind) return MTLCommandBufferStatusError;
    return MTLCommandBufferStatusCompleted;
}
@end

static void reset(void) {
    seen=encoded_reduce=error_kind=fail_kind=busy_kind=0;
    memset(commits,0,sizeof(commits));
    memset(waits,0,sizeof(waits));
}

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        d.maxBufferLength=1<<22;
        void *dev=(__bridge void *)d;
        native_qwen4_hot_index hi={0};
        FILE *hot[2],*cold[2];
        int fds[2];
        for (unsigned i=0;i<2;++i) {
            hot[i]=fixture(&hi.layers[i],i);
            hi.layers[i].dn.disabled=16;
        }
        native_qwen4_hot_store *store=native_qwen4_hot_store_create(dev,&hi,2,TOTAL);
        assert(store);
        for (unsigned i=0;i<2;++i) {
            fclose(hot[i]);
            cold[i]=tmpfile();
            assert(cold[i]);
            fds[i]=fileno(cold[i]);
            assert(!ftruncate(fds[i],SLAB));
        }
        native_qwen4_cold_record records[]={{0,0,SLAB},{1,0,SLAB}};
        native_qwen4_index idx={{fds,2,records,2}};
        native_qwen4_moe_submitter *s=native_qwen4_moe_submit_create(dev,&idx,store,1<<20,1);
        assert(s);
        native_qwen4_project_slot slots[16];
        Buffer * __attribute__((objc_precise_lifetime)) keep[93];
        void *p[13];
        for (unsigned i=0;i<93;++i) {
            keep[i]=[d newBufferWithLength:i<13?262144:32
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            void *ptr=(__bridge void *)keep[i];
            if (i<13) p[i]=ptr;
            else slots[(i-13)/5].buffers[(i-13)%5]=ptr;
        }
        native_qwen4_project_arena h,c;
        assert(!native_qwen4_project_arena_init(&h,slots,8));
        assert(!native_qwen4_project_arena_init(&c,slots+8,8));
        arenas[HOT]=&h;
        arenas[COLD]=&c;
        native_qwen4_cold_chain chain={
            .gu=native_qwen4_project_create(dev,"// qwen4_project_v1 2048 16\n",NULL,0),
            .dn=native_qwen4_project_create(dev,"// qwen4_project_v1 512 16\n",NULL,0),
            .rotate=native_qwen4_rotate_create(dev,"rotate",NULL,0),
            .swiglu=native_qwen4_swiglu_create(dev,"swiglu",NULL,0),
            .scatter=native_qwen4_scatter_create(dev,"scatter",NULL,0),.groups=160};
        for (unsigned i=0;i<7;++i) chain.gu_luts[i]=chain.dn_luts[i]=p[12];
        native_qwen4_moe_batch b={&chain,native_qwen4_gu_input_create(dev,"gu",NULL,0),
            native_qwen4_reduce_create(dev,"reduce",NULL,0),&h,&c,
            {p[0],p[1],p[2],p[3],p[4],p[5]},p[6],p[7],p[8],p[9],p[10],p[11]};
        reduction[0]=b.routes;
        reduction[1]=b.top_w;
        reduction[2]=b.shared;
        reduction[3]=b.output;
        uint32_t ids[32];
        unsigned rows=4,layer=0;
#define RUN() native_qwen4_moe_submit_run(s,layer,ids,8*rows,rows,&b)
        first_fd=fds[0];
        for (layer=0;layer<2;++layer) {
            const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(store,layer);
            signs=v->gu_s_in;
            slab=v->slab;
            for (rows=1;rows<=4;++rows) {
                full=UINT32_MAX>>(32-rows*8);
                uint32_t cases[]={0xaaaaaaaa&full,0xaaaaaaaa&full,0,full,1};
                for (unsigned k=0;k<5;++k) {
                    reset();
                    expected=cases[k];
                    for (unsigned j=0;j<32;++j) ids[j]=(expected&(1u<<j))?9+layer:0;
                    assert(RUN() && !verify_stage && !h.used && !c.used);
                    unsigned separate=!(NATIVE_QWEN4_T1_REDUCE_TAIL && rows==1);
                    assert(encoded_reduce==1 && commits[REDUCE]==separate && waits[REDUCE]==separate);
                    assert(commits[HOT]==!!expected && commits[COLD]==(expected!=full));
                    assert(commits[HOT]==waits[HOT] && commits[COLD]==waits[COLD]);
                    if (!separate) {
                        reset();
                        fail_kind=REDUCE;
                        assert(!RUN() && errno==EIO && !h.used && !c.used);
                        assert(!commits[COLD] && !commits[REDUCE]);
                        assert(commits[HOT]==(expected && expected!=full) && waits[HOT]==commits[HOT]);
                        reset();
                        busy_kind=expected==full?HOT:COLD;
                        assert(!RUN() && errno==EBUSY && arenas[busy_kind]->used);
                        busy_kind=0;
                        assert(native_qwen4_moe_submit_drain(s) && !h.used && !c.used);
                        assert(encoded_reduce==1 && !commits[REDUCE]);
                        reset();
                        error_kind=expected?HOT:COLD;
                        assert(!RUN() && errno==EIO && !h.used && !c.used);
                        assert(!commits[REDUCE] && encoded_reduce==1);
                    }
                }
            }
        }
        rows=4;
        reset();
        assert(!RUN() && errno==EINVAL);
        layer=1;
        mismatch=1; assert(!RUN()); mismatch=0;
        conflict=1; assert(!RUN() && !h.used); conflict=0;
        ids[31]=255; assert(!RUN() && errno==ENOENT && !h.used); ids[31]=0;
        b.shared=b.gu_in; assert(!RUN()); b.shared=p[9];
        b.output=slab; assert(!RUN()); b.output=p[11];
        b.cold=&h; assert(!RUN()); b.cold=&c;
        alias_ptr=slots[15].buffers[4]; assert(!RUN()); alias_ptr=NULL;
        c.capacity=7; assert(!RUN() && errno==ENOSPC && !h.used); c.capacity=8;
        assert(!commits[HOT] && !commits[COLD] && !encoded_reduce);
        for (unsigned kind=HOT;kind<=COLD;++kind) {
            reset();
            fail_kind=kind;
            assert(!RUN() && errno==EIO && !encoded_reduce && !h.used && !c.used);
            assert(commits[HOT]==(kind==COLD) && waits[HOT]==commits[HOT]);
            reset();
            error_kind=kind;
            assert(!RUN() && errno==EIO && !encoded_reduce && !h.used && !c.used);
            assert(waits[HOT]==1 && waits[COLD]==1);
            reset();
            busy_kind=kind;
            assert(!RUN() && errno==EBUSY && !encoded_reduce && arenas[kind]->used);
            assert(!RUN() && errno==EBUSY && commits[kind]==1);
            assert(!native_qwen4_moe_submit_destroy(s) && arenas[kind]->used);
            busy_kind=0;
            assert(native_qwen4_moe_submit_drain(s) && !c.used && !h.used && commits[kind]==1);
        }
        reset();
        error_kind=REDUCE;
        assert(!RUN() && errno==EIO && waits[REDUCE]==1);
        reset();
        busy_kind=REDUCE;
        assert(!RUN() && errno==EBUSY && commits[REDUCE]==1);
        assert(!native_qwen4_moe_submit_destroy(s) && commits[REDUCE]==1);
        busy_kind=0;
        assert(native_qwen4_moe_submit_drain(s) && waits[REDUCE]==3);
        reset();
        assert(RUN());
        // Evicted layer zero now misses with a truncated cold record.
        reset();
        layer=0;
        ids[0]=9;
        signs=native_qwen4_hot_store_layer(store,0)->gu_s_in;
        slab=native_qwen4_hot_store_layer(store,0)->slab;
        assert(!ftruncate(fds[0],SLAB-1));
        assert(!RUN() && errno==EIO && !encoded_reduce && !commits[COLD]);
        assert(commits[HOT]==1 && waits[HOT]==1 && !h.used && !c.used);
        assert(native_qwen4_moe_submit_destroy(s));
        native_qwen4_hot_store_destroy(store);
        native_qwen4_reduce_destroy(b.reduce);
        native_qwen4_gu_input_destroy(b.gu_input);
        native_qwen4_project_destroy(chain.gu);
        native_qwen4_project_destroy(chain.dn);
        native_qwen4_rotate_destroy(chain.rotate);
        native_qwen4_swiglu_destroy(chain.swiglu);
        native_qwen4_scatter_destroy(chain.scatter);
        for (unsigned i=0;i<2;++i) fclose(cold[i]);
    }
}
