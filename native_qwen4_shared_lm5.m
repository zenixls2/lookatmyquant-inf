#import "native_qwen4_lm5.h"
#include "native_qwen4_shared_lm5.h"
#include <stdio.h>
#include <stdlib.h>

struct native_qwen4_shared_lm5 {
    __strong NativeQwen4LM5 *leaf;
    __strong id<MTLDevice> device;
    native_qwen4_gu_input *rotation;
};

native_qwen4_shared_lm5 *native_qwen4_shared_lm5_create(void *library,
    native_qwen4_gu_input *rotation,char *error,size_t error_bytes) {
    @autoreleasepool {
        id<MTLLibrary> lib=(__bridge id<MTLLibrary>)library;
        NSError *failure=nil;
        NativeQwen4LM5 *leaf=lib.device && rotation ?
            [[NativeQwen4LM5 alloc] initWithSharedUpLibrary:lib error:&failure] : nil;
        if (!leaf) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "Missing shared LM5 library or GU rotation");
            return NULL;
        }
        native_qwen4_shared_lm5 *s=calloc(1,sizeof(*s));
        if (s) {
            s->leaf=leaf;
            s->device=lib.device;
            s->rotation=rotation;
        }
        return s;
    }
}

void native_qwen4_shared_lm5_destroy(native_qwen4_shared_lm5 *s) {
    if (!s) return;
    s->leaf=nil;
    s->device=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_lm5_encode(native_qwen4_shared_lm5 *s,void *command,
    const native_qwen4_shared_projection_view *p,void *x,void *rotated,
    void *raw,size_t raw_offset) {
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (!s || !p || p->format!=NATIVE_QWEN4_SHARED_LM5 || p->m!=512 || p->n!=2048 ||
        p->lora_rank!=16 || p->row_scale || p->outer || p->s_blk || p->block_scales ||
        (raw_offset!=0 && raw_offset!=512) || cb.device!=s->device ||
        cb.status>MTLCommandBufferStatusEnqueued) return 0;
    // First five are NativeQwen4LM5 bindings. Validate all before recording
    // the first encoder, including the rotation's inputs and both writes.
    void *handles[]={rotated,p->codes,p->lut,p->scales,raw,x,p->s_in};
    size_t bytes[]={4096,512*320*4,128,1024,4*(raw_offset+512),4096,2048};
    id<MTLBuffer> buffers[7];
    uint64_t gpu[7]={0},host[7]={0};
    for (unsigned i=0;i<7;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)handles[i];
        BOOL weight=i==QLM5_CODES || i==QLM5_LEVELS || i==QLM5_SCALES || i==6;
        if (!b || b.device!=s->device || b.hazardTrackingMode!=MTLHazardTrackingModeTracked ||
            b.length<bytes[i] || (weight && b.length!=bytes[i])) return 0;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        for (unsigned j=0;j<i;++j)
            if (b==buffers[j] || overlap(host[i],host[j],bytes[i],bytes[j]) ||
                overlap(gpu[i],gpu[j],bytes[i],bytes[j])) return 0;
        buffers[i]=b;
    }
    if (!native_qwen4_shared_input_encode(s->rotation,command,2048,0,x,p->s_in,rotated))
        return 0;
    const NSUInteger offsets[QLM5_COUNT]={[QLM5_Y]=4*raw_offset};
    return [s->leaf encode:cb buffers:buffers offsets:offsets count:QLM5_COUNT];
}

int native_qwen4_shared_lm5_special(void *context,void *command,
    const native_qwen4_shared_projection_view *up,void *x,void *raw) {
    const native_qwen4_shared_lm5_context *ctx=context;
    return ctx && native_qwen4_shared_lm5_encode(ctx->stage,command,up,x,ctx->rotated,raw,0);
}
