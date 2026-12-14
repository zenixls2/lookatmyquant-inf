#import <Metal/Metal.h>
#include "native_qwen4_shared_chain.h"

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_chain_encode(void *context,void *command,
    uint32_t layer,void *x,void *shared) {
    const native_qwen4_shared_chain *s=context;
    if (!s || !command || s->layers>40 || layer>=s->layers || !s->shared_gate_w ||
        !s->encode_gu || !s->encode_dn || !s->swiglu || !s->gate) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=cb.device;
    if (!dev) return 0;
    void *w=s->shared_gate_w[layer];
    void *args[]={x,s->gu,s->mid,s->down,w,shared};
    const size_t bytes[]={4096,2048,1024,4096,4096,4096};
    size_t lengths[6];
    uint64_t gpu[6]={0},host[6]={0};
    for (unsigned i=0;i<6;++i) {
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if (!b || b.device!=dev || b.length<bytes[i] ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        lengths[i]=b.length;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (args[i]==args[j] || overlap(host[i],host[j],lengths[i],lengths[j]) ||
                overlap(gpu[i],gpu[j],lengths[i],lengths[j])) return 0;
    }
    return s->encode_gu(s->project_context,command,layer,x,s->gu)==1 &&
           native_qwen4_swiglu_encode(s->swiglu,command,s->gu,s->mid,1) &&
           s->encode_dn(s->project_context,command,layer,s->mid,s->down)==1 &&
           native_qwen4_shared_gate_encode(s->gate,command,x,w,s->down,shared);
}
