#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_cold_submit.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <unistd.h>

@interface Mock : NSObject
@property(nonatomic,weak) Mock *device;
@property(nonatomic,copy) NSString *name;
@property NSUInteger length, commands, commits, waits, ends, fail;
@property uint64_t gpuAddress;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus result;
@property void *contents;
@property native_qwen4_project_arena *arena;
@property BOOL committed;
@property uint32_t scatter;
@end

@implementation Mock
- (void)dealloc { free(_contents); }
- (NSUInteger)maxBufferLength { return 1<<24; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)options {
    assert(options==MTLResourceStorageModeShared);
    Mock *b=[Mock new];
    b.device=self;
    b.hazardTrackingMode=MTLHazardTrackingModeTracked;
    b.length=n;
    void *mem;
    assert(!posix_memalign(&mem,4096,n));
    b.contents=mem;
    b.gpuAddress=(uintptr_t)mem;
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
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn && err);
    return fn;
}
- (id)commandBuffer {
    assert(!_arena->used);
    ++_commands;
    Mock *cb=[Mock new];
    cb.device=self;
    return cb;
}
- (id)computeCommandEncoder {
    assert(!_committed);
    return _ends+1==_device.fail ? nil : self;
}
- (void)setComputePipelineState:(Mock *)p {
    NSString *names[]={@"qwen4_gu_input",@"qwen4_project",@"qwen4_rotate",
        @"qwen4_swiglu",@"qwen4_rotate",@"qwen4_project",@"qwen4_rotate",@"qwen4_scatter"};
    assert([p.name isEqualToString:names[_ends%8]]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i { assert(b && !o && i<16); }
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(n && p);
    if (_ends%8==7) {
        assert(i==2 && n<=32);
        for (size_t j=0;j<n/4;++j) {
            uint32_t bit=1u<<((const uint32_t *)p)[j];
            assert(!(_scatter & bit));
            _scatter|=bit;
        }
    }
    if ((_ends%8==2 || _ends%8==6) && i==3)
        assert(*(const uint64_t *)p==UINT64_MAX);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width && t.width==256);
}
- (void)endEncoding { ++_ends; }
- (void)commit {
    assert(!_committed && _ends && !(_ends%8) && _device.arena->used==_ends/4);
    _committed=YES;
    _device.commits++;
    _device.scatter|=_scatter;
}
- (void)waitUntilCompleted {
    assert(_committed && _device.arena->used==_ends/4);
    _device.waits++;
}
- (MTLCommandBufferStatus)status {
    assert(_device.arena->used);
    return _device.result;
}
@end

enum { bytes=524288+2048+128+262144+4096+64+256 };
static void plan(native_qwen4_route_layout *l,size_t rows,unsigned keys) {
    for (unsigned i=0;i<rows*8;++i) {
        l->keys[i]=keys ? i%keys : UINT32_MAX;
        l->entries[i]=(native_qwen4_expert){
            .key=l->keys[i],
            .gu={2,{0,524288},{524288,2048},{0,0},{526336,128}},
            .dn={2,{526464,262144},{788608,4096},{792704,64},{792768,256}}};
    }
    assert(native_qwen4_plan_routes(l->keys,rows*8,rows,2,1,&l->plan));
}

static void check_reuse(native_qwen4_cold_submitter *s,Mock *d,native_qwen4_cold_batch *b) {
    native_qwen4_cold_stats stats;
    assert(native_qwen4_cold_submit_stats(s,&stats) && stats.slots==1);
    native_qwen4_route_layout l={.slot_bytes=stats.slot_bytes,.slab_bytes=stats.slab_bytes};
    NSUInteger commands=d.commands, commits=d.commits, waits=d.waits;
    plan(&l,4,0);
    d.scatter=0;
    for (unsigned i=0;i<3;++i) {
        assert(native_qwen4_cold_submit_run(s,&l,4,b));
        assert(native_qwen4_cold_submit_stats(s,&stats));
        assert(!stats.hits && !stats.misses && !stats.read_bytes);
        assert(d.commands==commands && d.commits==commits && d.waits==waits);
        assert(!d.scatter && !b->arena->used);
    }

    // Expert 0 is hot; only expert 1 should occupy the single cache slot.
    plan(&l,4,2);
    for (unsigned i=0;i<32;i+=2) {
        l.keys[i]=UINT32_MAX;
        l.entries[i]=(native_qwen4_expert){0};
    }
    assert(native_qwen4_plan_routes(l.keys,32,4,2,stats.slots,&l.plan));
    for (unsigned i=0;i<3;++i) {
        d.scatter=0;
        assert(native_qwen4_cold_submit_run(s,&l,4,b));
        assert(native_qwen4_cold_submit_stats(s,&stats));
        assert(stats.misses==1 && stats.hits==i && stats.read_bytes==bytes);
        assert(d.commands==commands+i+1 && d.commits==commits+i+1 && d.waits==waits+i+1);
        assert(d.scatter==0xaaaaaaaa && !b->arena->used);
    }
}

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        d.result=MTLCommandBufferStatusCompleted;
        void *dev=(__bridge void *)d;
        FILE *f=tmpfile();
        assert(f);
        int fd=fileno(f);
        assert(!ftruncate(fd,2*bytes));
        native_qwen4_cold_record records[]={{0,0,bytes},{0,bytes,bytes}};
        native_qwen4_archive archive={&fd,1,records,2};
        native_qwen4_cold_submitter *s=native_qwen4_cold_submit_create(dev,&archive,1<<20,1);
        assert(s);
        native_qwen4_cold_submitter *reuse=native_qwen4_cold_submit_create(dev,&archive,1<<20,1);
        assert(reuse);
        fclose(f);
        native_qwen4_cold_stats stats;
        assert(native_qwen4_cold_submit_stats(s,&stats) && stats.slots==1);
        native_qwen4_route_layout l={.slot_bytes=stats.slot_bytes,.slab_bytes=stats.slab_bytes};
        plan(&l,4,0);
        assert(native_qwen4_cold_submit_run(s,&l,4,NULL) && !d.commands);
        assert(!native_qwen4_cold_submit_run(s,&l,0,NULL));
        assert(!native_qwen4_cold_submit_run(s,&l,5,NULL));
        native_qwen4_project_slot slots[8];
        Mock *buf[51];
        void *p[11];
        for (unsigned i=0;i<51;++i) {
            buf[i]=[d newBufferWithLength:i<11?262144:32 options:MTLResourceStorageModeShared];
            void *ptr=(__bridge void *)buf[i];
            if (i<11) p[i]=ptr;
            else slots[(i-11)/5].buffers[(i-11)%5]=ptr;
        }
        native_qwen4_project_arena a;
        assert(!native_qwen4_project_arena_init(&a,slots,8));
        d.arena=&a;
        native_qwen4_cold_chain c={
            .gu=native_qwen4_project_create(dev,"// qwen4_project_v1 2048 16\n",NULL,0),
            .dn=native_qwen4_project_create(dev,"// qwen4_project_v1 512 16\n",NULL,0),
            .rotate=native_qwen4_rotate_create(dev,"rotate",NULL,0),
            .swiglu=native_qwen4_swiglu_create(dev,"swiglu",NULL,0),
            .scatter=native_qwen4_scatter_create(dev,"scatter",NULL,0),.groups=160};
        for (unsigned i=0;i<7;++i) c.gu_luts[i]=c.dn_luts[i]=p[10];
        native_qwen4_cold_batch b={&c,native_qwen4_gu_input_create(dev,"gu",NULL,0),
            &a,{p[3],p[4],p[5],p[6],p[7],p[8]},p[0],p[1],p[2],p[9],16,16};
#define RUN(rows) native_qwen4_cold_submit_run(s,&l,rows,&b)
        plan(&l,4,1);
        a.used=1; assert(!RUN(4) && errno==EBUSY && a.used==1); a.used=0;
        b.x=p[9]; assert(!RUN(4)); b.x=p[0];
        b.signs=slots[7].buffers[4]; assert(!RUN(4)); b.signs=p[1];
        b.gu_in=p[10]; assert(!RUN(4)); b.gu_in=p[2];
        buf[0].gpuAddress=buf[5].gpuAddress+4; assert(!RUN(4));
        buf[0].gpuAddress=(uintptr_t)buf[0].contents;
        buf[4].hazardTrackingMode=MTLHazardTrackingModeUntracked;
        assert(!RUN(4) && !d.commands);
        buf[4].hazardTrackingMode=MTLHazardTrackingModeTracked;
        d.fail=12; // second chunk, after its GU projection consumed a slot
        assert(!RUN(4) && errno==EIO && !a.used && !d.commits && !d.waits);
        d.fail=0;
        a.capacity=3;
        assert(!RUN(4) && errno==ENOSPC && !a.used && !d.commits);
        a.capacity=8;
        assert(RUN(4) && !a.used && d.commands==3 && d.commits==1 && d.waits==1);
        assert(d.scatter==UINT32_MAX);
        plan(&l,3,2);
        d.scatter=0;
        assert(RUN(3) && d.scatter==0xffffff && d.commits==3 && d.waits==3);
        d.result=MTLCommandBufferStatusError;
        assert(!RUN(3) && errno==EIO && !a.used && d.commits==4 && d.waits==4);
        d.result=MTLCommandBufferStatusCompleted;
        plan(&l,1,1);
        assert(RUN(1) && d.commits==5 && d.waits==5);
        d.result=MTLCommandBufferStatusScheduled;
        assert(!RUN(1) && errno==EBUSY && a.used==2 && d.commits==6);
        assert(!native_qwen4_cold_submit_destroy(s) && a.used==2 && d.commits==6);
        d.result=MTLCommandBufferStatusCompleted;
        assert(native_qwen4_cold_submit_destroy(s) && !a.used && d.commits==6 && d.waits==8);
        check_reuse(reuse,d,&b);
        assert(native_qwen4_cold_submit_destroy(reuse));
        native_qwen4_gu_input_destroy(b.gu_input);
        native_qwen4_project_destroy(c.gu);
        native_qwen4_project_destroy(c.dn);
        native_qwen4_rotate_destroy(c.rotate);
        native_qwen4_swiglu_destroy(c.swiglu);
        native_qwen4_scatter_destroy(c.scatter);
        assert(buf[50].length==32);
    }
}
