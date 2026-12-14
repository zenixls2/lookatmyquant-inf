// Synchronous, single-owner parity fixture. The Python bridge serializes
// calls and close; no caller-owned host pointer survives a call.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_router.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    native_qwen4_router *router;
    __strong id<MTLCommandQueue> queue;
    __strong id<MTLCommandBuffer> pending;
    __strong id<MTLBuffer> buffers[6];
} router_fixture;

static const size_t bytes[]={2048*2,256*2048*2,256*4,256*4,8*4,8*4};

static int guarded(void) {
    pid_t parent=getppid();
    const char *pid=getenv("QWEN4_MEMORY_GUARD_PID"),*fd=getenv("QWEN4_LOCK_FD");
    char expected[32];
    snprintf(expected,sizeof(expected),"%d",parent);
    if (parent<=1 || !pid || strcmp(pid,expected) || getsid(0)!=getpid() ||
        !fd || !*fd || strspn(fd,"0123456789")!=strlen(fd)) return 0;
    long n=strtol(fd,NULL,10);
    struct stat a,b;
    NSString *lock=[NSHomeDirectory() stringByAppendingPathComponent:@".qwen4-gpu.lock"];
    return n<=INT_MAX && !fstat((int)n,&a) && S_ISREG(a.st_mode) &&
        !stat(lock.fileSystemRepresentation,&b) && a.st_dev==b.st_dev && a.st_ino==b.st_ino;
}

// Only terminal command status permits overwriting or releasing the arena.
static int fence(router_fixture *f) {
    if (!f->pending) return 0;
    [f->pending waitUntilCompleted];
    MTLCommandBufferStatus status=f->pending.status;
    if (status!=MTLCommandBufferStatusCompleted && status!=MTLCommandBufferStatusError)
        return ETIMEDOUT;
    f->pending=nil;
    return status==MTLCommandBufferStatusCompleted ? 0 : EIO;
}

int router_fixture_destroy(router_fixture *f) {
    @autoreleasepool {
        if (!f) return 1;
        int rc=fence(f);
        if (rc) { errno=rc; return 0; }
        native_qwen4_router_destroy(f->router);
        for (unsigned i=0;i<6;++i) f->buffers[i]=nil;
        f->queue=nil;
        free(f);
        return 1;
    }
}

router_fixture *router_fixture_create(const char *source) {
    @autoreleasepool {
        if (!guarded()) { errno=EPERM; return NULL; }
        if (!source || !*source) { errno=EINVAL; return NULL; }
        router_fixture *f=calloc(1,sizeof(*f));
        if (!f) return NULL;
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        f->queue=[dev newCommandQueue];
        char error[1024]={0};
        if (f->queue)
            f->router=native_qwen4_router_create((__bridge void *)dev,source,error,sizeof(error));
        if (!f->router) {
            if (*error) fprintf(stderr,"Router: %s\n",error);
            router_fixture_destroy(f);
            errno=EIO;
            return NULL;
        }
        for (unsigned i=0;i<6;++i) {
            id<MTLBuffer> b=[dev newBufferWithLength:bytes[i]
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (!b.contents || b.device!=dev || b.length!=bytes[i] ||
                b.storageMode!=MTLStorageModeShared ||
                b.hazardTrackingMode!=MTLHazardTrackingModeTracked) {
                router_fixture_destroy(f);
                errno=ENOMEM;
                return NULL;
            }
            f->buffers[i]=b;
        }
        return f;
    }
}

int router_fixture_run(router_fixture *f, const void *x, const void *gate,
    void *logits, void *probs, void *ids, void *weights, const size_t *sizes) {
    @autoreleasepool {
        if (!guarded()) { errno=EPERM; return 0; }
        if (!f || !x || !gate || !logits || !probs || !ids || !weights ||
            !sizes || memcmp(sizes,bytes,sizeof(bytes))) { errno=EINVAL; return 0; }
        int rc=fence(f);
        if (rc) { errno=rc; return 0; }
        memcpy(f->buffers[0].contents,x,bytes[0]);
        memcpy(f->buffers[1].contents,gate,bytes[1]);
        // Sentinel values expose missing writes even after a successful case.
        for (unsigned i=2;i<6;++i) memset(f->buffers[i].contents,0xff,bytes[i]);
        id<MTLCommandBuffer> cb=[f->queue commandBuffer];
        void *b[6];
        for (unsigned i=0;i<6;++i) b[i]=(__bridge void *)f->buffers[i];
        if (!cb || !native_qwen4_router_encode(f->router,(__bridge void *)cb,
                b[0],b[1],b[2],b[3],b[4],b[5],1)) { errno=EIO; return 0; }
        if (!guarded()) { errno=EPERM; return 0; }
        f->pending=cb;
        [cb commit];
        rc=fence(f);
        if (rc) { errno=rc; return 0; }
        void *out[]={logits,probs,ids,weights};
        for (unsigned i=0;i<4;++i) memcpy(out[i],f->buffers[i+2].contents,bytes[i+2]);
        return 1;
    }
}
