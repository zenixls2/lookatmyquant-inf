#import <Metal/Metal.h>
#include "native_qwen4_hc_block.h"

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_hc_block_encode(void *context,void *command,unsigned layer,
    void *hidden,void *x,void *hyper,void *inj) {
    const native_qwen4_hc_block *b=context;
    if (!b || !command || layer>=40 || !b->mix || !b->down_project || !b->up_project)
        return 0;
    const int fused=b->down_rows==260;
    if (fused ? (b->inject_weight || b->raw) :
        (b->down_rows!=256 || !b->inject_weight || !b->raw)) return 0;

    /* Validate across stages: e.g. up must not clobber saved hyper or
     * the injection tail of down, even though no dispatch binds both. */
    const struct { void *ptr; size_t elements; } args[]={
        {hidden,8192},{hyper,8192},{x,2048},{inj,4},{b->weight,8192},
        {b->norm,8192},{b->down,b->down_rows},{b->mix_w,256},{b->up,8192},
        {b->inject_weight,4*8192},{b->raw,4}
    };
    enum { count=sizeof(args)/sizeof(*args) };
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=cb.device;
    if (!dev) return 0;
    uint64_t host[count]={0},gpu[count]={0};
    size_t bytes[count];
    for (unsigned i=0;i<count-(fused ? 2 : 0);++i) {
        id<MTLBuffer> buf=(__bridge id<MTLBuffer>)args[i].ptr;
        if (!buf || buf.device!=dev || buf.hazardTrackingMode!=MTLHazardTrackingModeTracked)
            return 0;
        bytes[i]=buf.length;
        if (bytes[i]<2*args[i].elements) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=buf.gpuAddress;
        if (buf.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)buf.contents;
            if (!host[i]) return 0;
        } else if (buf.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (args[i].ptr==args[j].ptr || overlap(host[i],host[j],bytes[i],bytes[j]) ||
                overlap(gpu[i],gpu[j],bytes[i],bytes[j])) return 0;
    }

    id<MTLBlitCommandEncoder> copy=[cb blitCommandEncoder];
    if (!copy) return 0;
    [copy copyFromBuffer:(__bridge id<MTLBuffer>)hidden sourceOffset:0
        toBuffer:(__bridge id<MTLBuffer>)hyper destinationOffset:0 size:8192*2];
    [copy endEncoding];

    return native_qwen4_hc_mix_norm_encode(b->mix,command,hyper,b->weight,b->norm) &&
        b->down_project(b->project_context,command,layer,b->norm,b->down,b->down_rows) &&
        native_qwen4_hc_mix_activate_encode(b->mix,command,b->down,b->mix_w) &&
        b->up_project(b->project_context,command,layer,b->mix_w,b->up,8192) &&
        native_qwen4_hc_mix_finish_encode(b->mix,command,b->norm,b->up,x) &&
        (fused || native_qwen4_hc_mix_dense_encode(b->mix,command,
            NATIVE_QWEN4_HC_BLOCK_INJECT,b->norm,b->inject_weight,b->raw)) &&
        native_qwen4_hc_mix_inject_encode(b->mix,command,fused ? b->down : b->raw,
                                         fused ? 256 : 0,inj);
}
