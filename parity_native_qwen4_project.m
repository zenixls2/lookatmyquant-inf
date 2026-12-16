// Test-only bridge. The supervised Python worker supplies validated fixture
// bytes and receives eight direct and eight routed outputs, including poison.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_route_project.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>

static int finish_slot(native_qwen4_project_arena *arena, id<MTLCommandBuffer> cb) {
    if (arena->used!=1 || cb.status!=MTLCommandBufferStatusCompleted) return 0;
    native_qwen4_project_after_fence(arena);
    return arena->used==0;
}

int project_fixture(const char *source, const void *const data[14],
                    const size_t sizes[14], unsigned rows, void *results) {
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue=[device newCommandQueue];
        if (!queue || (rows!=1024 && rows!=2048)) return 0;
        const size_t bytes=8*rows*sizeof(float);
        id<MTLBuffer> output=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> routed=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!output.contents || !routed.contents) return 0;
        native_qwen4_project_arena arena;
        native_qwen4_project_slot slot;
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> metadata[5];
        for (unsigned i=0;i<5;++i) {
            metadata[i]=[device newBufferWithLength:i==4?16:32 options:MTLResourceStorageModeShared];
            slot.buffers[i]=(__bridge void *)metadata[i];
        }
        if (native_qwen4_project_arena_init(&arena,&slot,1)) return 0;
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> buffers[15];
        void *inputs[15];
        for (unsigned i=0;i<15;++i) {
            if (i==2) buffers[i]=buffers[1]; // one packed slab for both offset tables
            else if (i==14) buffers[i]=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            else buffers[i]=[device newBufferWithBytes:data[i] length:sizes[i]
                                               options:MTLResourceStorageModeShared];
            if (!buffers[i]) return 0;
            inputs[i]=(__bridge void *)buffers[i];
        }
        native_qwen4_side side=rows==1024?NATIVE_QWEN4_GU:NATIVE_QWEN4_DN;
        native_qwen4_route_job jobs[8]={0};
        const uint32_t *fids=buffers[3].contents, *codes=buffers[4].contents,
                       *scales=buffers[5].contents;
        if (sizes[3]!=32 || sizes[4]!=32 || sizes[5]!=32 || !fids || !codes || !scales) return 0;
        for (unsigned i=0;i<8;++i) {
            jobs[i].scatter=i;
            native_qwen4_binding *binding=side==NATIVE_QWEN4_GU?&jobs[i].gu:&jobs[i].dn;
            binding->format_id=fids[i];
            binding->code_word=codes[i];
            binding->scale_half=scales[i];
        }
        char error[2048]={0};
        native_qwen4_project *p=native_qwen4_project_create(
            (__bridge void *)device,source,error,sizeof(error));
        if (!p) { fprintf(stderr,"Projection creation failed: %s\n",error); return 0; }
        unsigned completed=0;
        for (unsigned routes=1;routes<=8;++routes) {
            uint32_t meta[]={rows,routes,1,160};
            memcpy(buffers[14].contents,meta,sizeof(meta));
            memset(output.contents,0xff,bytes);
            memset(routed.contents,0xff,bytes);
            id<MTLCommandBuffer> cb=[queue commandBuffer];
            if (!native_qwen4_project_encode(p,(__bridge void *)cb,inputs,
                                             (__bridge void *)output,160)) break;
            // A second reservation before the fence must fail without wrapping.
            int reserved=1;
            for (unsigned attempt=0;attempt<2;++attempt) {
                int rc=native_qwen4_route_project(&arena,p,side,(__bridge void *)cb,
                    jobs,routes,inputs[0],inputs[1],inputs+6,(__bridge void *)routed,160);
                if (rc!=(attempt?ENOSPC:0) || arena.used!=1) { reserved=0; break; }
            }
            if (!reserved) break;
            [cb commit];
            [cb waitUntilCompleted];
            if (!finish_slot(&arena,cb)) {
                NSLog(@"Projection failed: %@",cb.error);
                break;
            }
            memcpy((unsigned char *)results+completed*bytes,output.contents,bytes);
            memcpy((unsigned char *)results+(8+completed)*bytes,routed.contents,bytes);
            ++completed;
        }
        native_qwen4_project_destroy(p);
        return completed==8;
    }
}
