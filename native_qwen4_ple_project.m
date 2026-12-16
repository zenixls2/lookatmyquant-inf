#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_ple_project.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_ple_project.m with -fobjc-arc"
#endif

enum { PackedBytes=8413184, LutBytes=17408, ScratchBytes=8192, Threads=256 };
_Static_assert(PackedBytes+LutBytes+ScratchBytes==NATIVE_QWEN4_PLE_PROJECT_BYTES,"PLE budget");
struct native_qwen4_ple_project {
    __strong id<MTLComputePipelineState> prepare, project;
    __strong id<MTLBuffer> packed, luts, scratch;
    uint32_t evolved;
};

typedef struct { off_t offset; size_t length; } Slice;

// Read only the pinned ranges into owned storage. Hash the exact bytes
// consumed by the shader, so overwrites of the backing files cannot race it.
static int load(int dir,const char *name,off_t size,const Slice *ranges,
                void *dst,size_t bytes,const char *sha) {
    int fd=openat(dir,name,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    if (fd<0) return errno;
    struct stat st;
    int rc=fstat(fd,&st) ? errno : 0;
    if (!rc && (!S_ISREG(st.st_mode) || st.st_size!=size)) rc=EINVAL;
    size_t pos=0;
    for (;!rc && ranges->length;++ranges) {
        if (ranges->length>bytes-pos) { rc=EINVAL; break; }
        for (size_t i=0;i<ranges->length;) {
            ssize_t n=pread(fd,(uint8_t *)dst+pos,ranges->length-i,ranges->offset+i);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) { rc=n ? errno : EIO; break; }
            pos+=(size_t)n;
            i+=(size_t)n;
        }
    }
    close(fd);
    if (rc || pos!=bytes) return rc ? rc : EINVAL;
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

static int weights(native_qwen4_ple_project *s,id<MTLDevice> dev,const char *root) {
    static const Slice tensors[]={{39591204,4194304},{44037412,20480},
                                  {44087604,4096},{58851252,4194304},{0,0}};
    static const Slice tables[]={{968,1024},{18376,16384},{0,0}};
    int dir=open(root,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (dir<0) return errno;
    s->luts=allocate(dev,LutBytes);
    int rc=s->luts ? load(dir,"luts.safetensors",67528,tables,s->luts.contents,LutBytes,
        "8aca24a70f262779297d3d2349c4f5151879dfad92ad9c1b1e0e1fbcd5c2f1ab") : ENOMEM;
    if (!rc) {
        s->packed=allocate(dev,PackedBytes);
        rc=s->packed ? load(dir,"layer_01_packed.safetensors",63045556,tensors,
            s->packed.contents,PackedBytes,
            "7fe94f81e8be622b70c11321a9c886b56e8fc97235811e52d74a42ac47d52d40") : ENOMEM;
    }
    close(dir);
    return rc;
}

void native_qwen4_ple_project_destroy(native_qwen4_ple_project *s) {
    if (!s) return;
    s->prepare=nil;
    s->project=nil;
    s->packed=nil;
    s->luts=nil;
    s->scratch=nil;
    free(s);
}

native_qwen4_ple_project *native_qwen4_ple_project_create(void *device,const char *root,
    size_t budget,const char *source,char *error,size_t error_bytes) {
    @autoreleasepool {
        if (!device || !root || !*root || !source || !*source) { errno=EINVAL; return NULL; }
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        if (budget<NATIVE_QWEN4_PLE_PROJECT_BYTES || dev.maxBufferLength<PackedBytes) {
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
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_ple_project_prepare"];
        id<MTLComputePipelineState> prepare=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        fn=[lib newFunctionWithName:@"qwen4_ple_project"];
        id<MTLComputePipelineState> project=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (prepare.device!=dev || project.device!=dev || project.threadExecutionWidth!=32 ||
            prepare.maxTotalThreadsPerThreadgroup<Threads || project.maxTotalThreadsPerThreadgroup<Threads) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "unsupported PLE pipeline");
            errno=ENOTSUP;
            return NULL;
        }
        native_qwen4_ple_project *s=calloc(1,sizeof(*s));
        if (!s) return NULL;
        s->prepare=prepare;
        s->project=project;
        s->evolved=[dev supportsFamily:(MTLGPUFamily)1010] ? 1 : 0;
        int rc=weights(s,dev,root);
        if (!rc && !(s->scratch=allocate(dev,ScratchBytes))) rc=ENOMEM;
        if (!rc) return s;
        if (error && error_bytes) snprintf(error,error_bytes,"Qwen4 PLE: %s",strerror(rc));
        native_qwen4_ple_project_destroy(s);
        errno=rc;
        return NULL;
    }
}

static int overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_ple_project_encode(void *context,void *command,void *emb,void *key,void *value) {
    native_qwen4_ple_project *s=context;
    if (!s || !command || !emb || !key || !value) return 0;
    id<MTLDevice> dev=s->project.device;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.device!=dev || cb.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    id<MTLBuffer> args[]={s->packed,s->luts,s->scratch,(__bridge id<MTLBuffer>)emb,
                          (__bridge id<MTLBuffer>)key,(__bridge id<MTLBuffer>)value};
    const size_t sizes[]={PackedBytes,LutBytes,ScratchBytes,4096,16384,4096};
    uint64_t gpu[6]={0},host[6]={0};
    for (unsigned i=0;i<6;++i) {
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
    for (unsigned i=0;i<6;++i) [e setBuffer:args[i] offset:0 atIndex:i];
    [e setComputePipelineState:s->prepare];
    [e dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e setComputePipelineState:s->project];
    [e setBytes:&s->evolved length:sizeof(s->evolved) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(640,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e endEncoding];
    return 1;
}
