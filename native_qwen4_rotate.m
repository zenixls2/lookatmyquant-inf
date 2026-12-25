#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_rotate.h"
#include "native_qwen4_project_gather.h"
#include <stdio.h>
#include <stdlib.h>
#include "lamq_metal.h"
#include "lamq_shader_source.h"

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_rotate.m with -fobjc-arc"
#endif

struct native_qwen4_rotate {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLComputePipelineState> device_mv;
};

native_qwen4_rotate *native_qwen4_rotate_create(void *device, const char *source,
    char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=lamq_shader_source(source);
        if (!text) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=lamq_safe_options(YES);
        if (!opts) return NULL;
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_rotate"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup<256) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:
                         "unsupported rotation pipeline");
            return NULL;
        }
        id<MTLComputePipelineState> device_mv=nil;
        if (q4_device_mv_enabled()) {
            opts.preprocessorMacros=@{@"Q4_DEVICE_ROTATE":@1};
            device_mv=lamq_compile_kernel(dev,text,opts,
                (LamqKernel){@"qwen4_rotate_device",256,0},error,error_bytes);
            if (!device_mv) return NULL;
        }
        native_qwen4_rotate *s=calloc(1,sizeof(*s));
        if (s) {
            s->pipeline=pipeline;
            s->device_mv=device_mv;
        }
        return s;
    }
}

void native_qwen4_rotate_destroy(native_qwen4_rotate *s) {
    if (!s) return;
    s->pipeline=nil;
    s->device_mv=nil;
    free(s);
}

static int overlap(uint64_t a, uint64_t b, size_t na, size_t nb) {
    return a<b ? b-a<na : a-b<nb;
}

int q4_rotate_device(native_qwen4_rotate *s,void *command,native_qwen4_rotation mode,
    void *ids,void *signs,void *input,void *slab,void *output) {
    if (!s || !s->device_mv || !command || (unsigned)mode>NATIVE_QWEN4_DN_OUT) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    const size_t in[]={4096,1024,8192}, out[]={2048,1024,8192};
    const size_t start=Q4_SIGN_BYTES+2*Q4_MAP_BYTES;
    void *args[]={input,slab,output,ids,signs};
    size_t bytes[]={8*in[mode],1,8*out[mode],8*sizeof(uint32_t),start+3*Q4_ROTATE_MAP_BYTES};
    if (cb.device!=s->device_mv.device || !lamq_validate_buffers(cb.device,args,bytes,5)) return 0;
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->device_mv];
    lamq_bind(enc,args,4);
    [enc setBuffer:(__bridge id<MTLBuffer>)signs offset:start+mode*Q4_ROTATE_MAP_BYTES atIndex:4];
    uint32_t op=mode;
    [enc setBytes:&op length:sizeof(op) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    return 1;
}

int native_qwen4_rotate_encode(native_qwen4_rotate *s, void *command,
    native_qwen4_rotation mode, const native_qwen4_route_job *jobs, size_t count,
    uint32_t disabled, void *input, void *slab, void *output) {
    if (!s || !command || !jobs || !count || count>NATIVE_QWEN4_TOPK ||
        (unsigned)mode>NATIVE_QWEN4_DN_OUT) return 0;
    const int gu=mode==NATIVE_QWEN4_GU_OUT, forward=mode==NATIVE_QWEN4_DN_IN;
    const unsigned width=gu ? 1024 : forward ? 512 : 2048;
    const unsigned formats=gu ? 0x30u : 0x70u;
    if ((disabled & ~formats) || (forward && disabled)) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->pipeline.device;
    if (cb.device!=dev) return 0;
    id<MTLBuffer> b[]={(__bridge id<MTLBuffer>)input,(__bridge id<MTLBuffer>)slab,
                       (__bridge id<MTLBuffer>)output};
    size_t bytes[]={count*width*(forward ? 2 : 4),b[1].length,
                    count*width*(mode==NATIVE_QWEN4_DN_OUT ? 4 : 2)};
    for (unsigned i=0;i<3;++i)
        if (!b[i] || b[i].device!=dev || !bytes[i] || b[i].length<bytes[i]) return 0;
    for (unsigned i=0;i<2;++i) {
        if (b[i]==b[2]) return 0;
        if (@available(macOS 13.0,*)) {
            uint64_t a=b[i].gpuAddress, o=b[2].gpuAddress;
            if (a && o && overlap(a,o,bytes[i],bytes[2])) return 0;
        }
        if (b[i].storageMode==MTLStorageModeShared && b[2].storageMode==MTLStorageModeShared &&
            overlap((uintptr_t)b[i].contents,(uintptr_t)b[2].contents,bytes[i],bytes[2]))
            return 0;
    }
    uint64_t offsets[NATIVE_QWEN4_TOPK];
    uint32_t seen=0, op=mode;
    for (size_t i=0;i<count;++i) {
        unsigned j=jobs[i].scatter;
        if (j>=NATIVE_QWEN4_ROUTES || jobs[i].token!=j/NATIVE_QWEN4_TOPK ||
            (seen & (1u<<j))) return 0;
        seen|=1u<<j;
        const native_qwen4_binding *side=gu ? &jobs[i].gu : &jobs[i].dn;
        unsigned f=side->format_id;
        if (f>=32 || !(formats & (1u<<f))) return 0;
        native_qwen4_part part=forward ? side->s_in_bits : side->s_out_bits;
        if (!forward && !part.bytes && !part.offset) {
            offsets[i]=UINT64_MAX;
            continue;
        }
        if (part.bytes!=width/8 || part.offset>bytes[1] ||
            part.bytes>bytes[1]-part.offset) return 0;
        offsets[i]=(disabled & (1u<<f)) ? UINT64_MAX : part.offset;
    }
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<3;++i) [encoder setBuffer:b[i] offset:0 atIndex:i];
    [encoder setBytes:offsets length:count*sizeof(*offsets) atIndex:3];
    [encoder setBytes:&op length:sizeof(op) atIndex:4];
    [encoder dispatchThreadgroups:MTLSizeMake(count,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    return 1;
}
