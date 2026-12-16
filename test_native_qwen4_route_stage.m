#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_route_stage.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int live;
@interface MockBuffer : NSObject
@property void *contents;
@property NSUInteger length;
@end
@implementation MockBuffer
- (void)dealloc { free(_contents); --live; }
@end

@interface MockDevice : NSObject
@end
@implementation MockDevice
- (NSUInteger)maxBufferLength { return 8192; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)options {
    assert(n==8192 && options==MTLResourceStorageModeShared);
    void *ptr=NULL;
    assert(!posix_memalign(&ptr,4096,n));
    MockBuffer *buffer=[MockBuffer new];
    ++live;
    buffer.contents=ptr;
    buffer.length=n;
    return buffer;
}
@end

typedef struct {
    native_qwen4_route_stage *owner;
    const uint32_t *keys;
    unsigned chunks, fences, pending, seen[32];
    const char *payload[32];
    char expected[32];
    int emit_error, fence_error;
} Probe;

static int emit(void *ctx,void *buffer,const native_qwen4_stage_range *ranges,
                size_t views,const native_qwen4_projection *jobs,size_t count) {
    Probe *p=ctx;
    assert(!native_qwen4_route_stage_destroy(p->owner) && errno==EBUSY);
    assert(count && count<=8 && views && views<=2);
    MockBuffer *host=(__bridge MockBuffer *)buffer;
    ++p->chunks;
    for (size_t i=0;i<count;++i) {
        unsigned j=jobs[i].scatter;
        assert(j<32 && jobs[i].view<views && p->pending<32);
        native_qwen4_stage_range r=ranges[jobs[i].view];
        assert(r.bytes==1 && r.offset<host.length);
        ++p->seen[j];
        p->payload[p->pending]=(char *)host.contents+r.offset;
        p->expected[p->pending++]='a'+p->keys[j];
    }
    return p->emit_error;
}

static int fence(void *ctx) {
    Probe *p=ctx;
    assert(live==1 && p->pending);
    assert(!native_qwen4_route_stage_run(p->owner,p->keys,8,1) && errno==EBUSY);
    /* Defer consumption until now, including repeated failed fence attempts. */
    for (unsigned i=0;i<p->pending;++i) assert(*p->payload[i]==p->expected[i]);
    if (p->fence_error) return p->fence_error;
    p->pending=0;
    ++p->fences;
    return 0;
}

int main(void) {
    @autoreleasepool {
        FILE *file=tmpfile();
        assert(file);
        int fd=fileno(file);
        assert(write(fd,"abcdef",6)==6);
        native_qwen4_cold_record records[6];
        for (unsigned i=0;i<6;++i) records[i]=(native_qwen4_cold_record){0,i,1};
        Probe p={0};
        @autoreleasepool {
            MockDevice *device=[MockDevice new];
            p.owner=native_qwen4_route_stage_create((__bridge void *)device,&fd,1,
                records,6,8192,2,emit,fence,&p);
        }
        native_qwen4_route_stage *s=p.owner;
        assert(s && live==1);
        uint32_t keys[32];
        p.keys=keys;
        for (unsigned i=0;i<32;++i) keys[i]=UINT32_MAX;
        assert(native_qwen4_route_stage_run(s,keys,32,4));
        keys[31]=6;
        assert(!native_qwen4_route_stage_run(s,keys,32,4) && errno==EINVAL);
        native_qwen4_cold_stats stats;
        assert(native_qwen4_route_stage_stats(s,&stats) && !stats.read_bytes);
        assert(!p.chunks && !p.fences);

        /* 24 jobs on two views, then seven on two new views, one hot. */
        for (unsigned i=0;i<32;++i) keys[i]=i%8<6 ? i%2 : 2+i%2;
        keys[31]=UINT32_MAX;
        assert(native_qwen4_route_stage_run(s,keys,32,4));
        assert(p.chunks==4 && p.fences==2 && !p.pending);
        for (unsigned i=0;i<32;++i) assert(p.seen[i]==(i<31));
        assert(native_qwen4_route_stage_stats(s,&stats));
        assert(stats.read_bytes==4 && stats.misses==4 && !stats.hits);

        for (unsigned i=0;i<8;++i) keys[i]=5;
        assert(!ftruncate(fd,5));
        assert(!native_qwen4_route_stage_run(s,keys,8,1) && errno==EIO);
        assert(p.chunks==4 && p.fences==2);
        assert(pwrite(fd,"f",1,5)==1);
        assert(native_qwen4_route_stage_run(s,keys,8,1));
        assert(p.chunks==5 && p.fences==3);
        assert(native_qwen4_route_stage_stats(s,&stats) && stats.read_bytes==5);

        p.emit_error=ECANCELED;
        assert(!native_qwen4_route_stage_run(s,keys,8,1) && errno==ECANCELED);
        assert(p.fences==4 && !p.pending);
        p.fence_error=EAGAIN;
        assert(!native_qwen4_route_stage_run(s,keys,8,1) && errno==EAGAIN);
        p.emit_error=0;
        for (unsigned i=0;i<8;++i) keys[i]=i%2;
        assert(!native_qwen4_route_stage_run(s,keys,8,1) && errno==EAGAIN);
        assert(!native_qwen4_route_stage_destroy(s) && errno==EAGAIN);
        assert(live==1 && p.chunks==7 && p.pending==8);
        assert(native_qwen4_route_stage_stats(s,&stats) && stats.read_bytes==5);
        p.fence_error=0;
        assert(native_qwen4_route_stage_run(s,keys,8,1));
        assert(p.fences==6 && !p.pending);
        p.fence_error=EAGAIN;
        assert(!native_qwen4_route_stage_run(s,keys,8,1) && errno==EAGAIN);
        p.fence_error=0;
        assert(native_qwen4_route_stage_destroy(s));
        assert(p.fences==7 && !p.pending);
        assert(!fclose(file));
    }
    assert(!live);
}
