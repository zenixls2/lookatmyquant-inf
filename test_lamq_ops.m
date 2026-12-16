// Explicit GPU test. The offline mode exports the embedded Inkling shaders.
#import <Metal/Metal.h>
#include "native_qwen4_router.h"
#include "lamq_shader_source.h"
#include "native_router_metal_shader.h"
#include "packed_moe_region_shader.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static id<MTLBuffer> buffer(id<MTLDevice> d, size_t n) {
    id<MTLBuffer> b=[d newBufferWithLength:n options:MTLResourceStorageModeShared |
                                                   MTLResourceHazardTrackingModeTracked];
    assert(b.contents);
    return b;
}

static void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"%@",cb.error);
    assert(cb.status==MTLCommandBufferStatusCompleted);
}

static void check(const float *scores, const float *bias, const uint32_t *ids,
                  const float *weights, unsigned n, float scale, int normalize) {
    int used[256]={0};
    float total=0;
    for (unsigned k=0;k<8;++k) {
        float high=-INFINITY;
        unsigned best=n;
        for (unsigned j=0;j<n;++j) {
            float v=scores[j]+(bias ? bias[j] : 0);
            if (!used[j] && v>high) { high=v; best=j; }
        }
        assert(best<n && ids[k]==best);
        used[best]=1;
        total+=scores[best];
    }
    for (unsigned k=0;k<8;++k) {
        float expected=scores[ids[k]];
        if (normalize) expected=(expected/total)*scale;
        assert(fabsf(weights[k]-expected)<2e-6f);
    }
}

static void qwen(id<MTLCommandQueue> queue, NSString *file) {
    id<MTLDevice> d=queue.device;
    NSString *src=[NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:NULL];
    char error[2048]={0};
    native_qwen4_router *router=native_qwen4_router_create((__bridge void *)d,src.UTF8String,error,sizeof error);
    if (!router) fprintf(stderr,"%s\n",error);
    assert(router);
    size_t sizes[]={4096,256*4096,1024,1024,32,32};
    id<MTLBuffer> b[6];
    void *p[6];
    for (unsigned i=0;i<6;++i) {
        b[i]=buffer(d,sizes[i]);
        p[i]=(__bridge void *)b[i];
    }
    uint16_t *x=b[0].contents,*w=b[1].contents;
    for (unsigned j=0;j<256*2048;++j) w[j]=(j%3==0 ? 0xbd00 : 0x3c00)+(j*73%128);
    for (unsigned t=0;t<8;++t) {
        for (unsigned j=0;j<2048;++j)
            x[j]=t ? (j%5==0 ? 0xbe00 : 0x3d00)+(j*t*17%128) : 0;
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        assert(native_qwen4_router_encode(router,(__bridge void *)cb,p[0],p[1],p[2],p[3],p[4],p[5],t%2));
        finish(cb);
        check(b[3].contents,NULL,b[4].contents,b[5].contents,256,1,t%2);
        for (unsigned j=2;j<6;++j) fwrite(b[j].contents,1,sizes[j],stdout);
    }
    native_qwen4_router_destroy(router);
}

static void inkling(id<MTLCommandQueue> queue) {
    enum { T=4, H=2304, N=128 };
    id<MTLDevice> d=queue.device;
    MTLCompileOptions *opts=[MTLCompileOptions new];
    if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
    NSError *error=nil;
    id<MTLLibrary> lib=[d newLibraryWithSource:@(native_router_metal_source) options:opts error:&error];
    if (!lib) NSLog(@"%@",error);
    assert(lib);
    id<MTLBuffer> x=buffer(d,T*H*4),gate=buffer(d,H*N*2),logits=buffer(d,T*N*2);
    id<MTLBuffer> bias=buffer(d,N*4),ids=buffer(d,T*8*4),weights=buffer(d,T*8*4);
    for (int i=0;i<T*H;++i) ((float *)x.contents)[i]=i<H ? 0 : ((i*61%211)-105)/1000.f;
    for (int i=0;i<N*H;++i) ((__fp16 *)gate.contents)[i]=((i*11%73)-36)/1000.f;
    float *correction=bias.contents,scale=1.75f;
    for (int i=0;i<N;++i) correction[i]=i==2 ? NAN : (i%7==0 ? .25f : 0);
    NSData *first=nil;
    for (NSString *name in @[@"router_logits",@"router_logits_pair"]) {
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        for (NSString *stage in @[name,@"router_top8"]) {
            BOOL dot=[stage isEqual:name];
            id<MTLFunction> fn=[lib newFunctionWithName:stage];
            id<MTLComputePipelineState> p=[d newComputePipelineStateWithFunction:fn error:&error];
            assert(p);
            id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
            [e setComputePipelineState:p];
            [e setBuffer:dot?x:logits offset:0 atIndex:0];
            [e setBuffer:dot?gate:bias offset:0 atIndex:1];
            if (dot) [e setBuffer:logits offset:0 atIndex:2];
            else {
                [e setBytes:&scale length:4 atIndex:2];
                [e setBuffer:ids offset:0 atIndex:3];
                [e setBuffer:weights offset:0 atIndex:4];
            }
            unsigned groups=dot ? ([name hasSuffix:@"pair"] ? N/2 : N) : 1;
            [e dispatchThreadgroups:MTLSizeMake(groups,T,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [e endEncoding];
        }
        finish(cb);
        for (int t=0;t<T;++t) {
            float scores[N];
            for (int j=0;j<N;++j) {
                float v=((__fp16 *)logits.contents)[t*N+j];
                float y=1.f/(1.f+expf(fabsf(v)));
                scores[j]=v<0 ? y : 1.f-y;
            }
            check(scores,correction,(uint32_t *)ids.contents+8*t,(float *)weights.contents+8*t,N,scale,1);
        }
        NSMutableData *data=[NSMutableData data];
        for (id<MTLBuffer> b in @[logits,ids,weights]) [data appendBytes:b.contents length:b.length];
        if (first) assert([data isEqualToData:first]);
        first=data;
        fwrite(data.bytes,1,data.length,stdout);
    }
}

int main(int argc, char **argv) {
    if (argc==1) { puts(native_router_metal_source); return 0; }
    if (argc==2 && !strcmp(argv[1],"--region")) { puts(packed_moe_region_source); return 0; }
    @autoreleasepool {
        if (argc==3 && !strcmp(argv[1],"--expand")) {
            NSString *source=lamq_shader_source(argv[2]);
            if (!source || [source containsString:@"#include \"lamq_"]) return 1;
            puts(source.UTF8String);
            return 0;
        }
        id<MTLCommandQueue> queue=[MTLCreateSystemDefaultDevice() newCommandQueue];
        assert(queue);
        qwen(queue,@(argv[1]));
        inkling(queue);
    }
    return 0;
}
