#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_project.h"
#include "native_qwen4_project_gather.h"
#include "native_qwen4_project_gather_shader.h"
#include <stdatomic.h>
#include "lamq_metal.h"
#include <stdio.h>
#include <stdlib.h>
#if !__has_feature(objc_arc)
#error "Compile native_qwen4_project.m with -fobjc-arc"
#endif

struct native_qwen4_project {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLComputePipelineState> gather,device_mv;
    unsigned columns, formats;
};

native_qwen4_project *native_qwen4_project_create(void *device,
    const char *source, char *error, size_t error_bytes) {
    @autoreleasepool {
        unsigned columns, formats;
        char end;
        if (!device || !source ||
            sscanf(source,"// qwen4_project_v1 %4u %6u%c",&columns,&formats,&end)!=3 ||
            end!='\n' || (columns!=512 && columns!=2048) ||
            !formats || (formats & ~0x3f07fu)) {
            if (error && error_bytes) snprintf(error,error_bytes,"invalid projection descriptor");
            return NULL;
        }
        NSString *text=[NSString stringWithUTF8String:source];
        BOOL routed=formats==(columns==512?112u:48u);
        BOOL pairs=routed && q4_gather_enabled(1);
        BOOL gather=pairs || (routed && q4_gather_enabled(0));
        BOOL deviceIDs=routed && q4_device_mv_enabled();
        if ((gather || deviceIDs) && !(text=q4_gather_source(text,columns,gather,pairs,deviceIDs))) {
            if (error && error_bytes) snprintf(error,error_bytes,"unsupported gather decoder source");
            return NULL;
        }
        if (!text) return NULL;
        NSError *failure=nil;
        MTLCompileOptions *options=lamq_safe_options(NO);
        id<MTLLibrary> library=[(__bridge id<MTLDevice>)device
            newLibraryWithSource:text options:options error:&failure];
        id<MTLFunction> function=[library newFunctionWithName:@"qwen4_project"];
        id<MTLComputePipelineState> pipeline=function?
            [(__bridge id<MTLDevice>)device newComputePipelineStateWithFunction:function error:&failure]:nil;
        if (!pipeline || pipeline.threadExecutionWidth!=32 ||
            pipeline.maxTotalThreadsPerThreadgroup<256) {
            if (error && error_bytes)
                snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:"unsupported pipeline");
            return NULL;
        }
        id<MTLComputePipelineState> extra[2]={nil,nil};
        for (unsigned i=0;i<2;++i) {
            if (!(i?deviceIDs:gather)) continue;
            function=[library newFunctionWithName:i?@"qwen4_device_mv":@"qwen4_gather"];
            id<MTLComputePipelineState> indexed=function?
                [pipeline.device newComputePipelineStateWithFunction:function error:&failure]:nil;
            if (!indexed || indexed.threadExecutionWidth!=32 || indexed.maxTotalThreadsPerThreadgroup<256) {
                if (error && error_bytes)
                    snprintf(error,error_bytes,"%s",failure.localizedDescription.UTF8String?:"unsupported gather pipeline");
                return NULL;
            }
            extra[i]=indexed;
        }
        native_qwen4_project *p=calloc(1,sizeof(*p));
        if (p) {
            p->pipeline=pipeline;
            p->gather=extra[0];
            p->device_mv=extra[1];
            p->columns=columns;
            p->formats=formats;
        }
        return p;
    }
}

void native_qwen4_project_destroy(native_qwen4_project *p) {
    if (!p) return;
    p->pipeline=nil;
    p->gather=nil;
    p->device_mv=nil;
    free(p);
}

static int encode_gather(native_qwen4_project *p,void *command,int dn,id<MTLBuffer> ids,
    const uint32_t *packets,unsigned n,void *x,void *slab,void *signs,
    void *const luts[7],void *output) {
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLBuffer> map=(__bridge id<MTLBuffer>)signs;
    id<MTLComputePipelineState> pipeline=ids?p->device_mv:p->gather;
    if (!pipeline || pipeline.device!=cb.device || p->columns!=(dn?512u:2048u) ||
        map.length<Q4_SIGN_BYTES+2*Q4_MAP_BYTES ||
        [(__bridge id<MTLBuffer>)luts[4] length]<65536 ||
        [(__bridge id<MTLBuffer>)luts[5] length]<131072 ||
        (dn && [(__bridge id<MTLBuffer>)luts[6] length]<8192)) return 0;
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)slab offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)slab offset:0 atIndex:2];
    [enc setBuffer:map offset:Q4_SIGN_BYTES+dn*Q4_MAP_BYTES atIndex:3];
    if (ids) [enc setBuffer:ids offset:0 atIndex:4];
    else [enc setBytes:packets length:n*sizeof(*packets) atIndex:4];
    for (unsigned j=3;j<7;++j)
        [enc setBuffer:(__bridge id<MTLBuffer>)luts[j] offset:0 atIndex:6+j];
    [enc setBuffer:(__bridge id<MTLBuffer>)output offset:0 atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(dn?32:16,n,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    return 1;
}

int q4_project_device(native_qwen4_project *p,void *command,int dn,void *ids,
    void *x,void *slab,void *signs,void *const luts[7],void *output) {
    if (!p || !p->device_mv || !command || (unsigned)dn>1 || !ids || !luts) return 0;
    void *buffers[]={ids,x,slab,signs,output,luts[3],luts[4],luts[5],luts[6]};
    for (unsigned i=0;i<9;++i)
        if ([(__bridge id<MTLBuffer>)buffers[i] device]!=p->device_mv.device) return 0;
    if ([(__bridge id<MTLBuffer>)ids length]<8*sizeof(uint32_t) ||
        [(__bridge id<MTLBuffer>)x length]<8*2*p->columns ||
        [(__bridge id<MTLBuffer>)output length]<8*4*(dn?2048u:1024u)) return 0;
    return encode_gather(p,command,dn,(__bridge id<MTLBuffer>)ids,NULL,8,x,slab,signs,luts,output);
}

int q4_project_gather(native_qwen4_project *p,void *command,int dn,int grouped,
    const uint32_t *ids,size_t count,void *x,void *slab,void *signs,
    void *const luts[7],void *output) {
    if (!count || count>8) return 0;
    uint32_t packets[8];
    unsigned n=0;
    for (unsigned i=0;i<count;) {
        unsigned a=i++,b=255;
        if (ids[a]>=256) return 0;
        if (grouped && i<count && ids[i]==ids[a]) b=i++;
        packets[n++]=ids[a] | (a<<8) | (b<<16);
    }
    if (!encode_gather(p,command,dn,nil,packets,n,x,slab,signs,luts,output)) return 0;
    static atomic_bool reported[2];
    if (!atomic_exchange(&reported[!!grouped],1))
        fprintf(stderr,"%s resident projection encoded (routes=%zu packets=%u)\n",
                grouped?"NATIVE_QWEN4_GATHER_QMM=1":"NATIVE_QWEN4_GATHER_QMV=1",count,n);
    return 1;
}

static const uint32_t *shared_words(id<MTLBuffer> buffer) {
    return buffer.storageMode==MTLStorageModeShared ? buffer.contents : NULL;
}

static int valid_buffers(native_qwen4_project *p, id<MTLBuffer> const b[15],
    id<MTLBuffer> out, unsigned groups) {
    const uint32_t *meta=shared_words(b[14]), *ids=shared_words(b[13]);
    const uint32_t *fid=shared_words(b[3]), *codes=shared_words(b[4]), *scales=shared_words(b[5]);
    if (!meta || !ids || !fid || !codes || !scales) return 0;
    size_t rows=meta[0], routes=meta[1], divisor=meta[2];
    if (rows!=(p->columns==2048?1024:2048) || !routes || routes>8 ||
        !divisor || meta[3]!=groups || b[13].length<4*routes ||
        b[0].length<2*p->columns*(1+(routes-1)/divisor) ||
        out.length<4*routes*rows) return 0;

    // HT tables are staged unconditionally. Periodic mixes replace vector
    // RTR tables with one 4096-half scalar table per compiled RTR format.
    for (unsigned i=0;i<3;++i)
        if ((p->formats & (1u<<i)) && b[6+i].length<4096) return 0;
    if (p->formats & 0x3f000u) {
        if (b[12].length<8192u*__builtin_popcount(p->formats & ~7u)) return 0;
    } else {
        const size_t bytes[]={131072,65536,131072,8192};
        for (unsigned i=0;i<4;++i)
            if ((p->formats & (8u<<i)) && b[9+i].length<bytes[i]) return 0;
    }
    // Quarter-bits per weight, indexed by the pinned internal format ID.
    const unsigned rate[]={4,8,12,4,8,12,16,0,0,0,0,0,6,9,10,11,14,20};
    for (size_t i=0;i<routes;++i) {
        size_t e=ids[i];
        if (e==UINT32_MAX) continue;
        if (e>=b[3].length/4 || e>=b[4].length/4 || e>=b[5].length/4) return 0;
        unsigned f=fid[e];
        if (f>=sizeof(rate)/sizeof(*rate) || !(p->formats & (1u<<f))) return 0;
        size_t words=rows*p->columns*rate[f]/128;
        if (codes[e]+words>b[1].length/4 || scales[e]+rows>b[2].length/2) return 0;
    }
    return 1;
}

int native_qwen4_project_encode(native_qwen4_project *p, void *command,
    void *const inputs[15], void *output, unsigned groups) {
    // Shader increments a uint block index by groups, then multiplies by 16.
    if (!p || !command || !inputs || !output || !groups || groups>UINT32_MAX/16-256) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLBuffer> out=(__bridge id<MTLBuffer>)output;
    id<MTLDevice> device=p->pipeline.device;
    if (cb.device!=device || out.device!=device) return 0;
    id<MTLBuffer> b[15];
    const size_t minimum[]={2,4,2,4,4,4,2,2,2,2,2,2,2,4,16};
    for (unsigned i=0;i<15;++i) {
        b[i]=(__bridge id<MTLBuffer>)inputs[i];
        if (!b[i] || b[i]==out || b[i].device!=device || b[i].length<minimum[i]) return 0;
    }
    if (!valid_buffers(p,b,out,groups)) return 0;
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:p->pipeline];
    for (unsigned i=0;i<15;++i)
        [encoder setBuffer:b[i] offset:0 atIndex:i];
    [encoder setBuffer:out offset:0 atIndex:15];
    [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    return 1;
}
