#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_stage.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int live_buffers;

@interface HostBuffer : NSObject
@property void *contents;
@property NSUInteger length;
@end
@implementation HostBuffer
- (void)dealloc {
    free(_contents);
    --live_buffers;
}
@end

@interface HostDevice : NSObject
@property NSUInteger maxBufferLength, requested;
@property BOOL shortBuffer;
@end
@implementation HostDevice
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    assert(options==MTLResourceStorageModeShared);
    _requested=length;
    HostBuffer *buffer=[HostBuffer new];
    ++live_buffers;
    void *memory=NULL;
    assert(!posix_memalign(&memory,4096,length));
    buffer.contents=memory;
    buffer.length=length-_shortBuffer;
    return buffer;
}
@end

int main(void) {
    @autoreleasepool {
        FILE *file=tmpfile();
        assert(file);
        int fd=fileno(file);
        assert(write(fd,"abcdefghij",10)==10);
        native_qwen4_cold_record records[]={{0,0,3},{0,3,5},{0,8,2}};
        __attribute__((objc_precise_lifetime)) HostDevice *device=[HostDevice new];
        void *dev=(__bridge void *)device;
        device.maxBufferLength=8192;
        assert(!native_qwen4_stage_create(dev,&fd,1,records,3,4095,1) && errno==ENOSPC);
        assert(!native_qwen4_stage_create(dev,&fd,1,records,3,SIZE_MAX,1) && errno==ENOSPC);
        native_qwen4_cold_record invalid={0,1,SIZE_MAX};
        assert(!native_qwen4_stage_create(dev,&fd,1,&invalid,1,SIZE_MAX,1));
        assert(!device.requested);
        @autoreleasepool {
            device.shortBuffer=YES;
            assert(!native_qwen4_stage_create(dev,&fd,1,records,3,8192,1));
            device.shortBuffer=NO;
            invalid.bytes=10; /* past EOF, rejected by cold store after allocation */
            assert(!native_qwen4_stage_create(dev,&fd,1,&invalid,1,8192,1));
        }
        assert(!live_buffers);

        native_qwen4_stage *s;
        @autoreleasepool {
            s=native_qwen4_stage_create(dev,&fd,1,records,3,10000,2);
        }
        assert(s && device.requested==8192 && live_buffers==1);
        uint32_t keys[]={1,0,1,0,0,1,1,0,2};
        native_qwen4_stage_range ranges[8];
        assert(!native_qwen4_stage_submit(s,keys,9) && errno==EINVAL);
        assert(!native_qwen4_stage_submit(s,keys+6,3) && errno==ENOSPC);
        assert(native_qwen4_stage_submit(s,keys,8));
        assert(!native_qwen4_stage_submit(s,keys,1) && errno==EBUSY);
        assert(!native_qwen4_stage_wait(s,ranges,7) && errno==EINVAL);
        assert(native_qwen4_stage_wait(s,ranges,8));
        HostBuffer *buffer=(__bridge HostBuffer *)native_qwen4_stage_buffer(s);
        for (unsigned i=0;i<8;++i) {
            uint32_t key=keys[i];
            assert(ranges[i].offset==ranges[1-key].offset);
            assert(ranges[i].offset==0 || ranges[i].offset==4096);
            assert(ranges[i].bytes==records[key].bytes);
            assert(!memcmp((char *)buffer.contents+ranges[i].offset,
                           key?"defgh":"abc",ranges[i].bytes));
        }
        buffer=nil;
        native_qwen4_cold_stats stats;
        assert(native_qwen4_stage_stats(s,&stats));
        assert(stats.read_bytes==8 && stats.slots==2 && stats.slab_bytes==8192);

        /* Simulate a short read, then reuse the stage after the failed wait. */
        assert(!ftruncate(fd,8));
        ranges[0].bytes=99;
        assert(native_qwen4_stage_submit(s,keys+8,1));
        assert(!native_qwen4_stage_wait(s,ranges,1) && errno==EIO);
        assert(ranges[0].bytes==99);
        assert(!fclose(file));
        assert(native_qwen4_stage_submit(s,keys,2));
        assert(native_qwen4_stage_wait(s,ranges,2));
        native_qwen4_stage_destroy(s);
    }
    assert(!live_buffers);
    return 0;
}
