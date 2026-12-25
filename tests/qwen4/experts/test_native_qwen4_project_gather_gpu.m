// Explicitly guarded device parity runner for the indexed projection alone.
#import <Metal/Metal.h>
#include "native_qwen4_project_gather.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

static id<MTLBuffer> buffer(id<MTLDevice> d,size_t n) {
    id<MTLBuffer> b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
    assert(b.contents);
    memset(b.contents,0,n);
    return b;
}

static void fill_half(id<MTLBuffer> b,unsigned seed) {
    __fp16 *p=b.contents;
    for (size_t i=0;i<b.length/2;++i) {
        seed=1664525u*seed+1013904223u;
        p[i]=((int)(seed>>24)-128)/512.f;
    }
}

#define PTR(b) ((__bridge void *)(b))
static void compare(id<MTLCommandQueue> q,NSString *file,int dn) {
    id<MTLDevice> d=q.device;
    NSString *source=[NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:NULL];
    char error[1024]={0};
    native_qwen4_project *p=native_qwen4_project_create(PTR(d),source.UTF8String,error,sizeof(error));
    if (!p) fprintf(stderr,"%s\n",error);
    assert(p);
    // Include sparse IDs, discontiguous offsets, every RTR width, and a singleton.
    const uint32_t order[]={237,237,6,6,125,125,81};
    const unsigned n=7,rows=dn?2048:1024,columns=dn?512:2048;
    id<MTLBuffer> __attribute__((objc_precise_lifetime)) x=buffer(d,2*columns*n),
        slab=buffer(d,4*1024*1024),table=buffer(d,Q4_SIGN_BYTES+2*Q4_MAP_BYTES),
        lut=buffer(d,131072),formats=buffer(d,1024),codes=buffer(d,1024),
        scales=buffer(d,1024),ids=buffer(d,sizeof(order)),meta=buffer(d,16),
        ref=buffer(d,4*rows*n),out=buffer(d,4*rows*n);
    fill_half(x,42);
    fill_half(lut,123);
    memcpy(ids.contents,order,sizeof(order));
    memcpy(meta.contents,(uint32_t[]){rows,n,1,160},16);
    q4_gather_binding *map=(void *)((uint8_t *)table.contents+Q4_SIGN_BYTES+dn*Q4_MAP_BYTES);
    for (unsigned j=0;j<4;++j) {
        uint32_t e=order[2*j],f=4+j%(dn?3:2),word=j*262144;
        unsigned words=rows*columns*(f-2)/32,scale=2*(word+words);
        map[e]=(q4_gather_binding){f,word,scale};
        ((uint32_t *)formats.contents)[e]=f;
        ((uint32_t *)codes.contents)[e]=word;
        ((uint32_t *)scales.contents)[e]=scale;
        for (unsigned i=0;i<words;++i)
            ((uint32_t *)slab.contents)[word+i]=(i+123*j)*2654435761u;
        for (unsigned i=0;i<rows;++i)
            ((__fp16 *)slab.contents)[scale+i]=(1+i%13)/16.f;
    }
    void *in[]={PTR(x),PTR(slab),PTR(slab),PTR(formats),PTR(codes),PTR(scales),
        PTR(lut),PTR(lut),PTR(lut),PTR(lut),PTR(lut),PTR(lut),PTR(lut),PTR(ids),PTR(meta)};
    for (int grouped=0;grouped<=1;++grouped) {
        if (!q4_gather_enabled(grouped)) continue;
        memset(out.contents,255,out.length);
        id<MTLCommandBuffer> cb=[q commandBuffer];
        assert(native_qwen4_project_encode(p,PTR(cb),in,PTR(ref),160));
        assert(q4_project_gather(p,PTR(cb),dn,grouped,order,n,PTR(x),PTR(slab),PTR(table),
                                 in+6,PTR(out)));
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status==MTLCommandBufferStatusCompleted);
        const float *a=ref.contents,*b=out.contents;
        for (unsigned i=0;i<n*rows;++i) {
            if (!isfinite(a[i]) || memcmp(a+i,b+i,sizeof(float))) {
                fprintf(stderr,"dn=%d grouped=%d element=%u expected=%g got=%g\n",dn,grouped,i,a[i],b[i]);
                abort();
            }
        }
        fprintf(stderr,"dn=%d grouped=%d exact=%u\n",dn,grouped,n*rows);
        // Same seven routes and inputs. Exclude compilation and readback.
        for (const char *arm="ABBABAAB"; *arm; ++arm) @autoreleasepool {
            id<MTLCommandBuffer> batch=[q commandBuffer];
            for (unsigned rep=0;rep<128;++rep) {
                if (*arm=='A') {
                    assert(native_qwen4_project_encode(p,PTR(batch),in,PTR(ref),160));
                } else {
                    assert(q4_project_gather(p,PTR(batch),dn,grouped,order,n,PTR(x),PTR(slab),
                                             PTR(table),in+6,PTR(out)));
                }
            }
            [batch commit];
            [batch waitUntilCompleted];
            assert(batch.status==MTLCommandBufferStatusCompleted);
            assert(!memcmp(ref.contents,out.contents,4*n*rows));
            double us=(batch.GPUEndTime-batch.GPUStartTime)*1e6/128;
            assert(isfinite(us) && us>0);
            fprintf(stderr,"dn=%d arm=%c us=%.6f\n",dn,*arm,us);
        }
    }
    native_qwen4_project_destroy(p);
}

int main(int argc,char **argv) {
    @autoreleasepool {
        const char *guard=getenv("NATIVE_QWEN4_GATHER_GPU_TEST");
        const char *parent=getenv("QWEN4_MEMORY_GUARD_PID");
        if (!parent || atoi(parent)!=getppid()) return 2;
        if (argc!=3 || !guard || strcmp(guard,"1") ||
            !(q4_gather_enabled(0) || q4_gather_enabled(1))) return 2;
        id<MTLCommandQueue> q=[MTLCreateSystemDefaultDevice() newCommandQueue];
        assert(q);
        compare(q,@(argv[1]),0);
        compare(q,@(argv[2]),1);
    }
}
