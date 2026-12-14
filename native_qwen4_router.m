#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_router.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_router.m with -fobjc-arc"
#endif

struct native_qwen4_router {
    __strong id<MTLComputePipelineState> dot, softmax;
};

native_qwen4_router *native_qwen4_router_create(void *device, const char *source,
    char *error, size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else return NULL;
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        NSString *names[]={@"qwen4_router_dot",@"qwen4_router_softmax"};
        id<MTLComputePipelineState> ps[2];
        for (unsigned i=0;i<2;++i) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            ps[i]=fn ? [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (!ps[i] || ps[i].threadExecutionWidth!=32 ||
                ps[i].maxTotalThreadsPerThreadgroup<(i ? 64u : 128u)) {
                if (error && error_bytes)
                    snprintf(error,error_bytes,"%s: %s",names[i].UTF8String,
                             failure.localizedDescription.UTF8String ?: "unsupported pipeline");
                return NULL;
            }
        }
        native_qwen4_router *s=calloc(1,sizeof(*s));
        if (s) { s->dot=ps[0]; s->softmax=ps[1]; }
        return s;
    }
}

void native_qwen4_router_destroy(native_qwen4_router *s) {
    if (!s) return;
    s->dot=nil;
    s->softmax=nil;
    free(s);
}

static int overlap(uint64_t a,uint64_t b,size_t na,size_t nb) {
    return a && b && (a<b ? b-a<na : a-b<nb);
}

int native_qwen4_router_encode(native_qwen4_router *s, void *command,
    void *x, void *gate, void *logits, void *probs, void *ids, void *top_w,
    int norm_topk_prob) {
    if (!s || !command || (unsigned)norm_topk_prob>1) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->dot.device;
    if (cb.device!=dev || cb.status!=MTLCommandBufferStatusNotEnqueued) return 0;
    void *args[]={x,gate,logits,probs,ids,top_w};
    const size_t bytes[]={2048*2,256*2048*2,256*4,256*4,8*4,8*4};
    id<MTLBuffer> b[6];
    uint64_t host[6]={0},gpu[6]={0};
    for (unsigned i=0;i<6;++i) {
        b[i]=(__bridge id<MTLBuffer>)args[i];
        if (!b[i] || b[i].device!=dev || b[i].length<bytes[i] ||
            b[i].hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=b[i].gpuAddress;
        if (b[i].storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b[i].contents;
            if (!host[i]) return 0;
        } else if (b[i].storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (b[i]==b[j] || overlap(host[i],host[j],b[i].length,b[j].length) ||
                overlap(gpu[i],gpu[j],b[i].length,b[j].length)) return 0;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:s->dot];
    for (unsigned i=0;i<6;++i) [enc setBuffer:b[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:s->softmax];
    uint32_t normalize=norm_topk_prob;
    [enc setBytes:&normalize length:sizeof(normalize) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [enc endEncoding];
    return 1;
}

#ifdef QWEN4_ROUTER_HOST_TEST
// From this directory: clang -fobjc-arc -DQWEN4_ROUTER_HOST_TEST native_qwen4_router.m
// -framework Foundation -framework Metal -o "$TMPDIR/router-test" (then run it).
#include <assert.h>
#include <math.h>
#define device
#define threadgroup
#include "qwen4_router.metal"
#undef threadgroup
#undef device

@interface RouterMock : NSObject {
@public
    void *expected[6];
}
@property(nonatomic,weak) id device;
@property NSUInteger length, threadExecutionWidth, maxTotalThreadsPerThreadgroup;
@property NSUInteger starts, stage, bound, norm;
@property MTLCommandBufferStatus status;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLStorageMode storageMode;
@property uint64_t gpuAddress;
@property void *contents;
@end

@implementation RouterMock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)err {
    assert(err);
    RouterMock *p=[RouterMock new];
    p.device=self;
    p.threadExecutionWidth=_threadExecutionWidth;
    p.maxTotalThreadsPerThreadgroup=_maxTotalThreadsPerThreadgroup;
    if ([name isEqual:@"qwen4_router_dot"]) p.stage=1;
    else { assert([name isEqual:@"qwen4_router_softmax"]); p.stage=4; }
    return p;
}
- (id)computeCommandEncoder { ++_starts; _stage=_bound=0; return self; }
- (void)setComputePipelineState:(RouterMock *)p { ++_stage; assert(_stage==p.stage); }
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(_stage==1 && !o && i==_bound && i<6 && expected[i]==(__bridge void *)b);
    ++_bound;
}
- (void)setBytes:(const uint32_t *)v length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(_stage==4 && i==6 && n==4 && *v==_norm);
    ++_stage;
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==6 && g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    assert((_stage==1 && g.width==64 && t.width==128) ||
           (_stage==5 && g.width==1 && t.width==64));
    ++_stage;
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    assert(_stage==2 && scope==MTLBarrierScopeBuffers);
    ++_stage;
}
- (void)endEncoding { assert(_stage==6); ++_stage; }
@end

static void test_selection(void) {
    float p[256],w[8];
    uint ids[8];
    for (uint i=0;i<256;++i) p[i]=1.f/256;
    qwen4_router_select(p,ids,w,1);
    for (uint i=0;i<8;++i) assert(ids[i]==i && w[i]==0.125f);
    p[0]=NAN;
    p[255]=0.5f;
    p[17]=p[13]=0.25f;
    p[81]=nextafterf(p[1],1.f);
    const uint expected[]={255,13,17,81,1,2,3,4};
    for (uint norm=0;norm<2;++norm) {
        qwen4_router_select(p,ids,w,norm);
        float sum=0;
        for (uint i=0;i<8;++i) sum+=p[expected[i]];
        for (uint i=0;i<8;++i) {
            assert(ids[i]==expected[i]);
            assert(w[i]==(norm ? p[expected[i]]/sum : p[expected[i]]));
        }
    }
}

int main(void) {
    @autoreleasepool {
        NSTask *compile=[NSTask new];
        compile.executableURL=[NSURL fileURLWithPath:@"/usr/bin/xcrun"];
        compile.arguments=@[@"metal",@"-std=metal3.1",@"-fno-fast-math",@"-Werror",
                            @"-c",@"qwen4_router.metal",@"-o",@"/dev/null"];
        [compile launchAndReturnError:NULL];
        [compile waitUntilExit];
        assert(compile.terminationStatus==0);
        test_selection();
        RouterMock *d=[RouterMock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        d.maxTotalThreadsPerThreadgroup=128;
        assert(!native_qwen4_router_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        native_qwen4_router *s=native_qwen4_router_create(dev,"mock",NULL,0);
        assert(s);
        RouterMock *b[6];
        void **a=d->expected;
        const size_t sizes[]={4096,1048576,1024,1024,32,32};
        for (unsigned i=0;i<6;++i) {
            b[i]=[RouterMock new];
            b[i].device=d;
            b[i].length=sizes[i];
            b[i].gpuAddress=(i+1)*1048576;
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i].storageMode=MTLStorageModePrivate;
            a[i]=(__bridge void *)b[i];
        }
#define RUN(n) native_qwen4_router_encode(s,dev,a[0],a[1],a[2],a[3],a[4],a[5],n)
        assert(!RUN(-1) && !RUN(2));
        d.status=MTLCommandBufferStatusCommitted; assert(!RUN(1)); d.status=0;
        for (unsigned i=0;i<6;++i) {
            --b[i].length; assert(!RUN(1)); ++b[i].length;
            b[i].device=nil; assert(!RUN(1)); b[i].device=d;
            b[i].hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN(1));
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            a[i]=NULL; assert(!RUN(1)); a[i]=(__bridge void *)b[i];
        }
        a[5]=a[4]; assert(!RUN(1)); a[5]=(__bridge void *)b[5];
        b[5].gpuAddress=b[1].gpuAddress+sizes[1]-4;
        assert(!RUN(1));
        b[5].gpuAddress=b[4].gpuAddress+32;
        b[4].storageMode=b[5].storageMode=MTLStorageModeShared;
        static char host[64];
        b[4].contents=host; b[5].contents=host+28;
        assert(!RUN(1) && !d.starts);
        b[5].contents=host+32;
        for (unsigned n=0;n<2;++n) {
            d.norm=n;
            assert(RUN(n) && d.stage==7 && d.starts==n+1);
        }
        native_qwen4_router_destroy(s);
    }
    return 0;
}
#endif
