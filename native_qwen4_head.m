#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_head.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_head.m with -fobjc-arc"
#endif

enum { PackedBytes=190833318, LutBytes=67528, ScratchBytes=11*4096, Threads=256 };
_Static_assert(PackedBytes+LutBytes+ScratchBytes==NATIVE_QWEN4_HEAD_BYTES,"head budget");
struct native_qwen4_head {
    __strong id<MTLComputePipelineState> pipeline, prepare;
    __strong id<MTLBuffer> packed, luts, scratch;
    uint32_t lanes;
};

// Verify the exact bytes bound to Metal, including headers, row maps and
// payloads. The fixed offsets in qwen4_head.metal are valid only for this pack.
static int load(int dir,const char *name,void *dst,size_t bytes,const char *sha) {
    int fd=openat(dir,name,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    if (fd<0) return errno;
    struct stat st;
    int rc=fstat(fd,&st) ? errno : 0;
    if (!rc && (!S_ISREG(st.st_mode) || st.st_size!=(off_t)bytes)) rc=EINVAL;
    for (size_t pos=0;!rc && pos<bytes;) {
        ssize_t n=pread(fd,(uint8_t *)dst+pos,bytes-pos,pos);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) rc=n ? errno : EIO;
        else pos+=(size_t)n;
    }
    close(fd);
    if (rc) return rc;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(dst,(CC_LONG)bytes,digest);
    char hex[2*sizeof(digest)+1];
    for (size_t i=0;i<sizeof(digest);++i) snprintf(hex+2*i,3,"%02x",digest[i]);
    return strcmp(hex,sha) ? EINVAL : 0;
}

static id<MTLBuffer> allocate(id<MTLDevice> dev,size_t bytes) {
    id<MTLBuffer> b=[dev newBufferWithLength:bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (b.device!=dev || b.length!=bytes || b.storageMode!=MTLStorageModeShared ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked || !b.contents) return nil;
    return b;
}

static int weights(native_qwen4_head *s,id<MTLDevice> dev,const char *root) {
    int dir=open(root,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (dir<0) return errno;
    char meta[920];
    int rc=load(dir,"head_meta.json",meta,sizeof(meta),
        "8579f9f17e4002d18c861b93bfae94659b04d345b9b6fd1241682f96c7923de8");
    if (!rc) {
        s->luts=allocate(dev,LutBytes);
        rc=s->luts ? load(dir,"luts.safetensors",s->luts.contents,LutBytes,
            "5b8d2e822e8591983aa987b8727449f2824f452ccec63f72b72d153bc77996e1") : ENOMEM;
    }
    if (!rc) {
        s->packed=allocate(dev,PackedBytes);
        rc=s->packed ? load(dir,"head_packed.safetensors",s->packed.contents,PackedBytes,
            "a5167cbf7be68cb629fd4d80102283770c380d105d2967cc3d2e95e7992b9483") : ENOMEM;
    }
    close(dir);
    return rc;
}

void native_qwen4_head_destroy(native_qwen4_head *s) {
    if (!s) return;
    s->packed=nil;
    s->luts=nil;
    s->pipeline=nil;
    s->prepare=nil;
    s->scratch=nil;
    free(s);
}

native_qwen4_head *native_qwen4_head_create(void *device,const char *root,
    size_t budget,const char *source,char *error,size_t error_bytes) {
    @autoreleasepool {
        if (!device || !root || !*root || !source || !*source) { errno=EINVAL; return NULL; }
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        if (budget<NATIVE_QWEN4_HEAD_BYTES || dev.maxBufferLength<PackedBytes) {
            errno=EFBIG;
            return NULL;
        }
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) { errno=EINVAL; return NULL; }
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else { errno=ENOTSUP; return NULL; }
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_head"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        fn=[lib newFunctionWithName:@"qwen4_head_prepare"];
        id<MTLComputePipelineState> prepare=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (pipeline.device!=dev || pipeline.maxTotalThreadsPerThreadgroup<Threads ||
            prepare.device!=dev || prepare.maxTotalThreadsPerThreadgroup<Threads ||
            pipeline.threadExecutionWidth!=32 || prepare.threadExecutionWidth!=32) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "unsupported head pipeline");
            errno=ENOTSUP;
            return NULL;
        }
        native_qwen4_head *s=calloc(1,sizeof(*s));
        if (!s) return NULL;
        s->pipeline=pipeline;
        s->prepare=prepare;
        s->lanes=[dev supportsFamily:(MTLGPUFamily)1010] ? 8 : 16; // Apple10 (M5)
        int rc=weights(s,dev,root);
        if (!rc && !(s->scratch=allocate(dev,ScratchBytes))) rc=ENOMEM;
        if (!rc) return s;
        if (error && error_bytes) snprintf(error,error_bytes,"Qwen4 head: %s",strerror(rc));
        native_qwen4_head_destroy(s);
        errno=rc;
        return NULL;
    }
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_head_encode(void *context,void *command,void *mixed,void *packed) {
    native_qwen4_head *s=context;
    if (!s || !command || !mixed || !packed) return 0;
    id<MTLDevice> dev=s->pipeline.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev || cb.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    id<MTLBuffer> args[]={s->packed,s->luts,s->scratch,(__bridge id<MTLBuffer>)mixed,
                          (__bridge id<MTLBuffer>)packed};
    const size_t sizes[]={PackedBytes,LutBytes,ScratchBytes,4096,248320*4};
    uint64_t gpu[5]={0},host[5]={0};
    for (unsigned i=0;i<5;++i) {
        id<MTLBuffer> b=args[i];
        if (b.device!=dev || b.length<sizes[i] ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (b==args[j] || overlap(gpu[i],gpu[j],sizes[i],sizes[j]) ||
                overlap(host[i],host[j],sizes[i],sizes[j])) return 0;
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    for (unsigned i=0;i<5;++i) [e setBuffer:args[i] offset:0 atIndex:i];
    [e setComputePipelineState:s->prepare];
    [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e setComputePipelineState:s->pipeline];
    [e setBytes:&s->lanes length:sizeof(s->lanes) atIndex:5];
    NSUInteger groups=((248320-33)*s->lanes+Threads-1)/Threads;
    [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e endEncoding];
    return 1;
}
