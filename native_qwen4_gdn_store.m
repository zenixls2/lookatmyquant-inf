#import <Metal/Metal.h>
#include "native_qwen4_gdn_store.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_gdn_store.m with -fobjc-arc"
#endif

enum { Layers=40, Projection=32*2048*2, Conv=8192*4, Stage=(Conv+32+32+128)*2 };
struct native_qwen4_gdn_store {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLCommandBuffer> command;
    __strong id<MTLBuffer> staging[Layers];
    __strong id<MTLBuffer> resident[Layers][6];
    native_qwen4_gdn_view views[Layers];
    BOOL ready;
};

static int read_part(int fd,native_qwen4_part p,void *dst,size_t bytes) {
    if (p.bytes!=bytes) return EINVAL;
    for (size_t i=0;i<bytes;) {
        ssize_t n=pread(fd,(uint8_t *)dst+i,bytes-i,p.offset+i);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return n ? errno : EIO;
        i+=(size_t)n;
    }
    return 0;
}

static int allocate(id<MTLDevice> dev,size_t bytes,id<MTLBuffer> __strong *out) {
    id<MTLBuffer> b=[dev newBufferWithLength:bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (!b) return ENOMEM;
    if (b.device!=dev || b.length!=bytes || !b.contents ||
        b.storageMode!=MTLStorageModeShared ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return EINVAL;
    *out=b;
    return 0;
}

static int load(native_qwen4_gdn_store *s,id<MTLDevice> dev,
                const native_qwen4_gdn_layer *l,unsigned i) {
    if (!l) return EINVAL;
    const size_t sizes[]={Projection,Projection,Conv*4,32*4,32*4,128*4};
    id<MTLBuffer> __strong *b=s->resident[i];
    for (unsigned j=0;j<6;++j) {
        int rc=allocate(dev,sizes[j],&b[j]);
        if (rc) return rc;
    }
    int rc=allocate(dev,Stage,&s->staging[i]);
    int fd=l->steering_fd;
    if (!rc) rc=read_part(fd,l->in_proj_a,b[0].contents,Projection);
    if (!rc) rc=read_part(fd,l->in_proj_b,b[1].contents,Projection);
    uint16_t *src=s->staging[i].contents;
    if (!rc) rc=read_part(fd,l->conv1d,src,Conv*2);
    if (!rc) rc=read_part(fd,l->A_log,src+Conv,32*2);
    if (!rc) rc=read_part(fd,l->dt_bias,src+Conv+32,32*2);
    if (!rc) rc=read_part(fd,l->gdn_norm_w,src+Conv+64,128*2);
    if (rc) return rc;
    s->views[i]=(native_qwen4_gdn_view){
        (__bridge void *)b[0],(__bridge void *)b[1],(__bridge void *)b[2],
        (__bridge void *)b[3],(__bridge void *)b[4],(__bridge void *)b[5]};
    return 0;
}

static void release_setup(native_qwen4_gdn_store *s) {
    s->command=nil;
    s->pipeline=nil;
    for (unsigned i=0;i<Layers;++i) s->staging[i]=nil;
}

void native_qwen4_gdn_store_destroy(native_qwen4_gdn_store *s) {
    if (!s) return;
    release_setup(s);
    for (unsigned i=0;i<Layers;++i)
        for (unsigned j=0;j<6;++j) s->resident[i][j]=nil;
    free(s);
}

native_qwen4_gdn_store *native_qwen4_gdn_store_create(void *device,
    const native_qwen4_gdn_index *index,size_t budget,const char *source,
    char *error,size_t error_bytes) {
    if (!device || !index || !source || !*source) { errno=EINVAL; return NULL; }
    id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
    if (budget<NATIVE_QWEN4_GDN_SETUP_BYTES || dev.maxBufferLength<Projection) {
        errno=EFBIG;
        return NULL;
    }
    @autoreleasepool {
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text) { errno=EINVAL; return NULL; }
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_gdn_store"];
        id<MTLComputePipelineState> p=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!p || p.device!=dev || p.maxTotalThreadsPerThreadgroup<128) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String ?:
                         "unsupported GDN store pipeline");
            errno=EINVAL;
            return NULL;
        }
        native_qwen4_gdn_store *s=calloc(1,sizeof(*s));
        if (!s) return NULL;
        s->pipeline=p;
        for (unsigned i=0;i<Layers;++i) {
            if (i%4==3) continue;
            int rc=load(s,dev,native_qwen4_gdn_index_layer(index,i),i);
            if (rc) {
                native_qwen4_gdn_store_destroy(s);
                errno=rc;
                return NULL;
            }
        }
        return s;
    }
}

int native_qwen4_gdn_store_encode(native_qwen4_gdn_store *s,void *command) {
    if (!s || !command || s->command || s->ready) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=s->pipeline.device || cb.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<Layers;++i) {
        if (!s->staging[i]) continue;
        [e setBuffer:s->staging[i] offset:0 atIndex:0];
        for (unsigned j=1;j<=4;++j)
            [e setBuffer:s->resident[i][j+1] offset:0 atIndex:j];
        [e dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    [e endEncoding];
    s->command=cb;
    return 1;
}

int native_qwen4_gdn_store_finish(native_qwen4_gdn_store *s) {
    if (!s || !s->command || s->command.status!=MTLCommandBufferStatusCompleted) return 0;
    release_setup(s);
    s->ready=YES;
    return 1;
}

const native_qwen4_gdn_view *native_qwen4_gdn_store_layer(
    const native_qwen4_gdn_store *s,uint32_t layer) {
    return s && s->ready && layer<Layers && layer%4!=3 ? &s->views[layer] : NULL;
}

int native_qwen4_gdn_store_bind(const native_qwen4_gdn_store *s,
    native_qwen4_attn_block *block,native_qwen4_gdn_inputs *inputs) {
    if (!block || !inputs) return 0;
    const native_qwen4_gdn_view *v=native_qwen4_gdn_store_layer(s,block->layer);
    if (!v) return 0;
    inputs->conv=v->conv;
    inputs->a_exp_neg=v->a_exp_neg;
    inputs->dt_bias=v->dt_bias;
    inputs->norm=v->norm;
    block->wa=v->wa;
    block->wb=v->wb;
    block->linear=inputs;
    return 1;
}
