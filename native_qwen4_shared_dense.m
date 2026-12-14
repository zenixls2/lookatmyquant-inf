#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_dense.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_shared_dense.m with -fobjc-arc"
#endif

struct native_qwen4_shared_dense {
    __strong id<MTLComputePipelineState> pipeline;
    unsigned columns, rows, formats, count, threads;
};

static int descriptor(const char *source, unsigned *columns, unsigned *formats,
                      unsigned *count, unsigned *rows) {
    if (!source) return 0;
    char header[64];
    if (sscanf(source,"// qwen4_attn_v1 %4u %4u %4u",columns,rows,formats)==3) {
        if (!((*columns==2048 && (*rows==512 || *rows==4096 || *rows==8192)) ||
              (*columns==4096 && *rows==2048))) return 0;
        *count=1;
        snprintf(header,sizeof(header),"// qwen4_attn_v1 %u %u %u\n",*columns,*rows,*formats);
    } else {
        if (sscanf(source,"// qwen4_shared_v1 %4u %4u %1u",columns,formats,count)!=3 ||
            (*columns!=512 && *columns!=2048) || !*count || *count>(*columns==2048?2u:1u))
            return 0;
        *rows=*columns==2048?512:2048;
        snprintf(header,sizeof(header),"// qwen4_shared_v1 %u %u %u\n",*columns,*formats,*count);
    }
    const unsigned allowed=(1u<<5)|(1u<<6)|(1u<<10)|(1u<<11);
    if (!*formats || (*formats & ~allowed) ||
        (unsigned)__builtin_popcount(*formats)>*count) return 0;
    return !strncmp(source,header,strlen(header));
}

native_qwen4_shared_dense *native_qwen4_shared_dense_create(void *device,
    const char *source, char *error, size_t error_bytes) {
    @autoreleasepool {
        unsigned columns, formats, count, rows;
        NSString *text=device && descriptor(source,&columns,&formats,&count,&rows) ?
            [NSString stringWithUTF8String:source] : nil;
        if (!text) {
            if (error && error_bytes) snprintf(error,error_bytes,"invalid shared dense descriptor");
            return NULL;
        }
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else {
            if (error && error_bytes) snprintf(error,error_bytes,"Metal 3.1 required");
            return NULL;
        }
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_shared"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        unsigned threads=rows*count>3072?256:128;
        if (pipeline.device!=dev || pipeline.threadExecutionWidth!=32 ||
            pipeline.maxTotalThreadsPerThreadgroup<threads) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "unsupported shared dense pipeline");
            return NULL;
        }
        native_qwen4_shared_dense *s=calloc(1,sizeof(*s));
        if (s) {
            s->pipeline=pipeline;
            s->columns=columns;
            s->rows=rows;
            s->threads=threads;
            s->formats=formats;
            s->count=count;
        }
        return s;
    }
}

void native_qwen4_shared_dense_destroy(native_qwen4_shared_dense *s) {
    if (!s) return;
    s->pipeline=nil;
    free(s);
}

static int valid_layout(native_qwen4_shared_dense *s, id<MTLBuffer> const b[14]) {
    const unsigned rows=s->rows, total=rows*s->count;
    const uint32_t expected_meta[]={total,s->count,160};
    if (b[4].storageMode!=MTLStorageModeShared || b[12].storageMode!=MTLStorageModeShared ||
        b[4].length<32*s->count || b[12].length<sizeof(expected_meta) ||
        memcmp(b[12].contents,expected_meta,sizeof(expected_meta))) return 0;
    uint32_t dims[16];
    memcpy(dims,b[4].contents,32*s->count);
    unsigned words=0, levels=0, mask=0;
    for (unsigned i=0;i<s->count;++i) {
        const uint32_t *d=dims+8*i;
        unsigned fid=d[0];
        if (fid>11 || !(s->formats & (1u<<fid))) return 0;
        mask|=1u<<fid;
        unsigned bits=fid==5?3:fid==6?4:fid==10?6:8;
        unsigned wpr=s->columns*bits/32;
        if (d[1]!=rows || d[2]!=wpr || d[3]!=words || d[4]!=i*rows ||
            d[5]!=levels || d[6]!=i*rows || d[7]!=i) return 0;
        words+=rows*wpr;
        levels+=fid==10?64:fid==11?256:0;
    }
    return mask==s->formats && b[0].length>=2*s->columns*s->count &&
        b[1].length>=4*(words+4) && b[2].length>=2*total &&
        b[3].length>=2*(levels?levels:512) && b[13].length>=4*total &&
        (!(mask & (1u<<5)) || b[10].length>=8192) &&
        (!(mask & (1u<<6)) || b[11].length>=8192);
}

static int overlaps(uint64_t a, uint64_t b, size_t n, size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_shared_dense_encode(native_qwen4_shared_dense *s,
    void *command, void *const inputs[13], void *output) {
    if (!s || !command || !inputs || !output) return 0;
    id<MTLDevice> dev=s->pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev || cb.status>MTLCommandBufferStatusEnqueued) return 0;
    id<MTLBuffer> b[14];
    uint64_t gpu[14]={0}, host[14]={0};
    for (unsigned i=0;i<14;++i) {
        b[i]=(__bridge id<MTLBuffer>)(i==13?output:inputs[i]);
        if (!b[i] || b[i].device!=dev || b[i].length<2 ||
            b[i].hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=b[i].gpuAddress;
        if (b[i].storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b[i].contents;
            if (!host[i]) return 0;
        } else if (b[i].storageMode!=MTLStorageModePrivate) return 0;
    }
    for (unsigned i=0;i<13;++i)
        if (b[i]==b[13] || overlaps(gpu[i],gpu[13],b[i].length,b[13].length) ||
            overlaps(host[i],host[13],b[i].length,b[13].length)) return 0;
    if (!valid_layout(s,b)) return 0;
    id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:s->pipeline];
    for (unsigned i=0;i<14;++i) [encoder setBuffer:b[i] offset:0 atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(160,1,1) threadsPerThreadgroup:MTLSizeMake(s->threads,1,1)];
    [encoder endEncoding];
    return 1;
}
