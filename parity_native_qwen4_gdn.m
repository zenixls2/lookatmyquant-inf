#import <Metal/Metal.h>
#include "native_qwen4_gdn_chain.h"
#include <string.h>

extern int native_qwen4_gdn_snapshot(native_qwen4_gdn_cache *,void **);

/* Test fixture only. All recurrent layers see identical synthetic inputs.
 * Layer 0 writes the FP32 reference path; others exercise the fused BF16
 * store. Compare histories before publishing or discarding the token. */
static int replay(id<MTLDevice> device,native_qwen4_gdn_chain *c,
                  void **arrays,const int *accept) {
    id<MTLCommandQueue> queue=[device newCommandQueue];
    if (!queue) return 0;
    const size_t lengths[]={32768,16384,128,128,131072,128,128,512,
                            32768,16384,16384,8192};
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> buffers[12];
    void *args[12];
    for (unsigned i=0;i<12;i++) {
        buffers[i]=[device newBufferWithLength:lengths[i]
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!buffers[i].contents) return 0;
        args[i]=(__bridge void *)buffers[i];
    }
    native_qwen4_gdn_inputs inputs={args[0],args[1],args[2],args[3],
                                   args[4],args[5],args[6],args[7]};
    c->normalized=args[8]; c->y=args[9];
    uint64_t pos=0;
    for (unsigned t=0;t<5;t++) @autoreleasepool {
        void **row=arrays+16*t;
        for (unsigned i=0;i<8;i++) memcpy(buffers[i].contents,row[i],lengths[i]);
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        if (!cb) return 0;
        for (unsigned layer=0;layer<40;layer++) {
            if (layer%4==3) continue;
            if (!(layer?native_qwen4_gdn_chain_bf16_encode:native_qwen4_gdn_chain_encode)
                (c,(__bridge void *)cb,pos,layer,&inputs,args[layer?11:10])) return 0;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted ||
            !native_qwen4_gdn_snapshot(c->cache,row)) return 0;
        for (unsigned i=8;i<12;i++)
            memcpy(row[i==11?15:i+2],buffers[i].contents,lengths[i]);
        if (!native_qwen4_gdn_cache_finish(c->cache,pos,accept[t])) return 0;
        pos+=accept[t];
    }
    return pos==4;
}

int qwen4_gdn_parity(const char *pre,const char *step,const char *post,
                     void **arrays,const int *accept) {
    if (!pre || !step || !post || !arrays || !accept) return 0;
    for (unsigned i=0;i<80;i++) if (!arrays[i]) return 0;
    for (unsigned t=0;t<5;t++) if (accept[t]!=(t!=2)) return 0;
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        if (!device) return 0;
        void *d=(__bridge void *)device;
        native_qwen4_gdn_chain c={0};
        c.pre=native_qwen4_gdn_pre_create(d,pre,NULL,0);
        c.step=native_qwen4_gdn_step_create(d,step,NULL,0);
        c.post=native_qwen4_gdn_post_create(d,post,NULL,0);
        if (c.pre && c.step && c.post)
            c.cache=native_qwen4_gdn_cache_create(d,native_qwen4_gdn_cache_bytes());
        int ok=c.cache && replay(device,&c,arrays,accept);
        native_qwen4_gdn_cache_destroy(c.cache);
        native_qwen4_gdn_pre_destroy(c.pre);
        native_qwen4_gdn_step_destroy(c.step);
        native_qwen4_gdn_post_destroy(c.post);
        return ok;
    }
}
