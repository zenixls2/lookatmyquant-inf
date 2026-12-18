#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_ple_project.h"
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

extern int ple_prepare_row(native_qwen4_ple_project *,void *,void *,void *);
extern int ple_tile_rows(native_qwen4_ple_project *,void *,unsigned,void **,void **,void **);
#define RAW(x) ((__bridge void *)(x))

int main(int argc,char **argv){
  @autoreleasepool {
    assert(argc==3);
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    assert(queue);
    NSData *src=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
    NSString *text=[[NSString alloc] initWithData:src encoding:NSUTF8StringEncoding];
    assert(text.length);
    char error[512]={0};
    native_qwen4_ple_project *project=native_qwen4_ple_project_create(RAW(dev),argv[1],
        NATIVE_QWEN4_PLE_PROJECT_BYTES,text.UTF8String,error,sizeof(error));
    if(!project){fprintf(stderr,"%s\n",error);return 1;}
    __attribute__((objc_precise_lifetime)) NSMutableArray *buffers=[NSMutableArray array];
    void *x[4],*k[4],*v[4],*rot[4],*k0[4],*v0[4];
    void **slots[]={x,k,v,rot,k0,v0};
    size_t bytes[]={4096,16384,4096,8192,16384,4096};
    for(unsigned i=0;i<4;i++)for(unsigned j=0;j<6;j++){
        id<MTLBuffer> b=[dev newBufferWithLength:bytes[j] options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        assert(b.contents);
        [buffers addObject:b];
        slots[j][i]=RAW(b);
    }
    unsigned seed=6767,total=0;
    for(unsigned sample=0;sample<12;sample++)for(unsigned n=2;n<=4;n++) @autoreleasepool {
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        for(unsigned i=0;i<n;i++){
            uint16_t *p=[(__bridge id<MTLBuffer>)x[i] contents];
            for(unsigned j=0;j<2048;j++){
                seed=1664525U*seed+1013904223U;
                float val=((int)(seed>>8)-8388608)*(1.0f/8388608)*(1u<<(sample%4));
                if(!sample)val=(j==i)?1.f:0.f;
                uint32_t bits;memcpy(&bits,&val,4);
                p[j]=bits>>16;
            }
            assert(native_qwen4_ple_project_encode(project,RAW(cb),x[i],k0[i],v0[i]));
            assert(ple_prepare_row(project,RAW(cb),x[i],rot[i]));
        }
        assert(!ple_tile_rows(project,RAW(cb),n,rot,k,k));
        assert(ple_tile_rows(project,RAW(cb),n,rot,k,v));
        [cb commit];[cb waitUntilCompleted];
        assert(cb.status==MTLCommandBufferStatusCompleted);
        for(unsigned i=0;i<n;i++)for(unsigned j=1;j<=2;j++){
            const void *a=[(__bridge id<MTLBuffer>)slots[j][i] contents];
            const void *b=[(__bridge id<MTLBuffer>)slots[j+3][i] contents];
            if(memcmp(a,b,bytes[j])){
                fprintf(stderr,"mismatch sample=%u width=%u row=%u side=%u\n",sample,n,i,j);
                return 2;
            }
            total+=bytes[j]/2;
        }
    }
    native_qwen4_ple_project_destroy(project);
    printf("%u exact BF16 elements\n",total);
    return 0;
  }
}
