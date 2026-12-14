// Test-only bridge. The guarded worker supplies two validated projection
// shaders, three native shaders, one packed slab and a job descriptor table.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_cold_encode.h"
#include <stdio.h>
#include <string.h>

int cold_fixture(const char *const sources[5], const void *const data[16],
    const size_t sizes[16], const uint32_t records[8][9], unsigned count,
    uint32_t gu_mask, uint32_t dn_mask, void *result, size_t capacity) {
    @autoreleasepool {
        if (count!=1 && count!=8) return 0;
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue=[dev newCommandQueue];
        if (!queue) return 0;
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> inputs[16], meta[10], out[7];
        native_qwen4_cold_chain c={.groups=160};
        for (unsigned i=0;i<16;++i) {
            inputs[i]=[dev newBufferWithBytes:data[i] length:sizes[i]
                options:MTLResourceStorageModeShared];
            if (!inputs[i]) return 0;
            if (i>=2) (i<9?c.gu_luts:c.dn_luts)[(i-2)%7]=(__bridge void *)inputs[i];
        }
        native_qwen4_project_slot slots[2];
        native_qwen4_project_arena arena;
        for (unsigned i=0;i<10;++i) {
            meta[i]=[dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
            slots[i/5].buffers[i%5]=(__bridge void *)meta[i];
        }
        if (native_qwen4_project_arena_init(&arena,slots,2)) return 0;
        // Poison all inactive packed rows and unlisted scatter destinations.
        const size_t strides[]={4096,2048,1024,1024,8192,8192,8192};
        void *p[7];
        size_t total=0;
        for (unsigned i=0;i<7;++i) {
            size_t bytes=8*strides[i];
            out[i]=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!out[i].contents) return 0;
            memset(out[i].contents,0xff,bytes);
            p[i]=(__bridge void *)out[i];
            total+=bytes;
        }
        if (!result || capacity!=total) return 0;
        native_qwen4_cold_scratch scratch={p[0],p[1],p[2],p[3],p[4],p[5]};
        native_qwen4_route_job jobs[8]={0};
        for (unsigned i=0;i<count;++i) {
            const uint32_t *r=records[i];
            jobs[i].scatter=(3*i+5)%8;
            jobs[i].gu=(native_qwen4_binding){r[0],r[1],r[2],{0,0},{r[3],128}};
            jobs[i].dn=(native_qwen4_binding){r[4],r[5],r[6],{r[7],64},{r[8],256}};
        }
        char error[2048]={0};
        void *device=(__bridge void *)dev;
        c.gu=native_qwen4_project_create(device,sources[0],error,sizeof(error));
        c.dn=native_qwen4_project_create(device,sources[1],error,sizeof(error));
        c.rotate=native_qwen4_rotate_create(device,sources[2],error,sizeof(error));
        c.swiglu=native_qwen4_swiglu_create(device,sources[3],error,sizeof(error));
        c.scatter=native_qwen4_scatter_create(device,sources[4],error,sizeof(error));
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        int rc=native_qwen4_cold_encode(&c,&arena,(__bridge void *)cb,jobs,count,1,
            (__bridge void *)inputs[0],(__bridge void *)inputs[1],&scratch,p[6],gu_mask,dn_mask);
        int ok=0;
        if (!rc && arena.used==2) {
            [cb commit];
            [cb waitUntilCompleted];
            native_qwen4_project_after_fence(&arena);
            if (cb.status==MTLCommandBufferStatusCompleted) {
                unsigned char *dst=result;
                for (unsigned i=0;i<7;++i) {
                    memcpy(dst,out[i].contents,out[i].length);
                    dst+=out[i].length;
                }
                ok=1;
            } else NSLog(@"Cold command failed: %@",cb.error);
        } else fprintf(stderr,"Cold encoding failed (%d): %s\n",rc,error);
        native_qwen4_project_destroy(c.gu);
        native_qwen4_project_destroy(c.dn);
        native_qwen4_rotate_destroy(c.rotate);
        native_qwen4_swiglu_destroy(c.swiglu);
        native_qwen4_scatter_destroy(c.scatter);
        return ok;
    }
}
