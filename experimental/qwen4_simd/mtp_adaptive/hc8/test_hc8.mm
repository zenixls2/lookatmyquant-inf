#import <Metal/Metal.h>
#include <random>
#include <cassert>
#include <unistd.h>
#include "lamq_metal.h"
#include "lamq_shader_source.h"

using Buf=id<MTLBuffer>;
int main(int argc,char**argv){
 @autoreleasepool{
    assert(argc==2 && getenv("QWEN4_MEMORY_GUARD_PID") && getppid()==atoi(getenv("QWEN4_MEMORY_GUARD_PID")));
    auto dev=MTLCreateSystemDefaultDevice();
    auto q=[dev newCommandQueue];
    auto text=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nullptr];
    NSError *err=nil;
    auto lib=[dev newLibraryWithSource:lamq_shader_source(text.UTF8String) options:lamq_safe_options(YES) error:&err];
    if(!lib){NSLog(@"%@",err);return 1;}
    auto four=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q4_hc_four"] error:&err];
    auto oct=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q4_hc_oct"] error:&err];
    assert(q && four && oct);
    auto make=[&](size_t n){auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];assert(b);return b;};
    std::mt19937 rng(133);
    for(unsigned n:{8192u,256u})for(unsigned fmt:{0u,4u,5u,6u,8u,12u}) @autoreleasepool {
        unsigned rows=n==8192?256:8192;
        unsigned bits=fmt==12 || fmt==0?4:fmt;
        Buf codes=make(rows*n*bits/8),scales=make(fmt?2*rows:n*rows/16),table=make(16384),post=make(2*rows);
        Buf x[8],ref[8],result[8];
        for(int i=0;i<8;i++){
            x[i]=make(4*n);
            ref[i]=make(2*rows);result[i]=make(2*rows);
        }
        for(unsigned t=0;t<4;t++){
            for(unsigned i=0;i<codes.length/4;i++)((uint32_t*)codes.contents)[i]=t==0?0:t==1?UINT32_MAX:rng();
            for(unsigned i=0;i<4096;i++)((float*)table.contents)[i]=float(int(rng()%8192)-4096)/4096;
            for(unsigned i=0;i<rows;i++){
                ((__fp16*)post.contents)[i]=0.125f+float(rng()%32)*0.01f;
                if(fmt)((__fp16*)scales.contents)[i]=float(i%29+1)/32;
            }
            if(!fmt)for(unsigned i=0;i<scales.length;i++)((uint8_t*)scales.contents)[i]=32+rng()%32;
            for(unsigned i=0;i<8;i++){
                for(unsigned k=0;k<n;k++)((float*)x[i].contents)[k]=float(int(rng()%2048)-1024)/2048;
                memset(ref[i].contents,0xff,rows*2);
                memset(result[i].contents,0x42,rows*2);
            }
            unsigned cfg[]={n,fmt};
            for(unsigned pass=0;pass<4;pass++) @autoreleasepool {
                bool wide=(pass==1 || pass==2)^(t%2==1);
                auto cmd=[q commandBuffer];
                for(int rep=0;rep<8;rep++)for(int j=0;j<8;j+=wide?8:4){
                    auto e=[cmd computeCommandEncoder];
                    if(wide){
                        [e setComputePipelineState:oct];
                        Buf args[]={codes,scales,table,post};
                        for(int i=0;i<4;i++)[e setBuffer:args[i] offset:0 atIndex:i];
                        [e setBytes:cfg length:sizeof cfg atIndex:4];
                        for(int i=0;i<8;i++){
                            [e setBuffer:x[i] offset:0 atIndex:5+i];
                            [e setBuffer:result[i] offset:0 atIndex:13+i];
                        }
                    }else{
                        [e setComputePipelineState:four];
                        Buf args[]={x[j],codes,scales,table,post,ref[j],nil,x[j+1],x[j+2],
                            ref[j+1],ref[j+2],x[j+3],ref[j+3]};
                        for(int i=0;i<13;i++)if(i!=6)[e setBuffer:args[i] offset:0 atIndex:i];
                        [e setBytes:cfg length:sizeof cfg atIndex:6];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    [e endEncoding];
                }
                [cmd commit];[cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                printf("%u %u %u %u %d %.6f\n",n,fmt,t,pass,wide,1e6*(cmd.GPUEndTime-cmd.GPUStartTime)/8);
            }
            for(int i=0;i<8;i++)assert(!memcmp(ref[i].contents,result[i].contents,2*rows));
        }
    }
 }
}
