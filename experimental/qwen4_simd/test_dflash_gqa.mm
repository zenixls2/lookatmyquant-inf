// Compile with clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

int main() {
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        auto queue=[device newCommandQueue];
        NSError *error=nil;
        auto source=[NSString stringWithContentsOfFile:@"mtp_adaptive/dflash/block.metal"
            encoding:NSUTF8StringEncoding error:&error];
        assert(source);
        auto library=[device newLibraryWithSource:source options:nil error:&error];
        if(!library) NSLog(@"%@",error);
        assert(library);
        auto kernel=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"df_gqa"] error:&error];
        assert(kernel && kernel.threadExecutionWidth==32);
        std::mt19937 rng(172);
        std::uniform_real_distribution<float> sample(-1.f,1.f);
        auto buffer=[&](unsigned count){
            auto b=[device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
            assert(b);
            for(unsigned j=0;j<count;j++) static_cast<float*>(b.contents)[j]=sample(rng);
            return b;
        };
        auto q=buffer(128*128),k=buffer(8*256),v=buffer(8*256),cache=buffer(191*256),out=buffer(128*128);
        auto history=static_cast<uint16_t*>(cache.contents);
        for(unsigned i=0;i<191*512;i++) history[i]=(rng()%2)?0x3f00:0xbf00;
        auto query=static_cast<float*>(q.contents),key=static_cast<float*>(k.contents),
             value=static_cast<float*>(v.contents),actual=static_cast<float*>(out.contents);
        for(unsigned prefix : {64u,127u,190u}){
            auto cb=[queue commandBuffer];
            auto enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:kernel];
            unsigned slot=0;
            for(auto b : {q,k,v,cache,out}) [enc setBuffer:b offset:0 atIndex:slot++];
            [enc setBytes:&prefix length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status==MTLCommandBufferStatusCompleted);
            double worst=0;
            for(unsigned row=0;row<8;row++) for(unsigned head=0;head<16;head++){
                unsigned start=(row*16+head)*128;
                double sum=0,acc[128]={};
                for(unsigned t=0;t<=prefix+row;t++){
                    auto load=[&](unsigned j,bool values)->double {
                        unsigned col=(head/8)*128+j;
                        if(t<prefix) return history[t*512+values*256+col]==0x3f00?.5:-.5;
                        return (values?value:key)[(t-prefix)*256+col];
                    };
                    double dot=0;
                    for(unsigned d=0;d<128;d++) dot+=query[start+d]*load(d,false);
                    double weight=std::exp(dot/std::sqrt(128.));
                    sum+=weight;
                    for(unsigned d=0;d<128;d++) acc[d]+=weight*load(d,true);
                }
                for(unsigned d=0;d<128;d++){
                    double delta=std::abs(actual[start+d]-acc[d]/sum);
                    assert(std::isfinite(delta));
                    worst=std::max(worst,delta);
                }
            }
            printf("prefix %u max absolute error %.9g\n",prefix,worst);
            if(worst>1e-5) return 1;
        }
    }
}
