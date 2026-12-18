#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

static void check(bool ok) { if(!ok)std::abort(); }
using Buffer=id<MTLBuffer>;
using Pipe=id<MTLComputePipelineState>;
struct Batch { unsigned start,rows,capacity; };
struct DraftKV {
    Pipe rotate,project,context,store;
    Buffer taps,fcSign,paley,fcCode,fcScale,lut,hiddenNorm,kvSign,kvCode,kvScale,keyNorm;
    Buffer x,hidden,y,raw,cache;
    unsigned committed=0;
    void encode(id<MTLCommandBuffer> cb,unsigned n,unsigned capacity){
        check(n>0 && n<=8 && committed+n<=capacity);
        Batch b={committed,n,capacity};
        auto dispatch=[&](Pipe p,unsigned gx,unsigned gy,unsigned threads,
                          std::initializer_list<Buffer> resources,int mode=-1){
            auto enc=[cb computeCommandEncoder];
            check(enc!=nil);
            [enc setComputePipelineState:p];
            unsigned i=0;
            for(Buffer buf:resources){[enc setBuffer:buf offset:0 atIndex:i];++i;}
            [enc setBytes:&b length:sizeof(b) atIndex:i];
            if(mode>=0)[enc setBytes:&mode length:4 atIndex:i+1];
            [enc dispatchThreadgroups:MTLSizeMake(gx,gy,1)
                 threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            [enc endEncoding];
        };
        dispatch(rotate,20,n,256,{taps,fcSign,paley,x});
        dispatch(project,512,1,128,{x,fcCode,fcScale,lut,hidden},0);
        dispatch(context,10,n,256,{hidden,hiddenNorm,kvSign,y});
        dispatch(project,640,1,128,{y,kvCode,kvScale,lut,raw},1);
        dispatch(store,10,n,32,{raw,keyNorm,cache});
    }
};

template<class Pipeline,class Allocate>
static DraftKV make_kv(Pipeline pipeline,Allocate buffer,bool replay){
    constexpr unsigned capacity=191, stride=512*sizeof(uint16_t);
    DraftKV d;
    d.rotate=pipeline(@"taps_rotate");d.project=pipeline(@"project");
    d.context=pipeline(@"context_rotate");d.store=pipeline(@"kv_store");
    d.taps=buffer(capacity*10240*2,replay);
    d.fcSign=buffer(10240);d.paley=buffer(20*20*4);d.fcCode=buffer(2048*10240);
    d.fcScale=buffer(2048*4);d.lut=buffer(256*4);d.hiddenNorm=buffer(2048*2);
    d.kvSign=buffer(2048*10);d.kvCode=buffer(2048*2560);d.kvScale=buffer(2560*4);
    d.keyNorm=buffer(128*5*2);
    d.x=buffer(8*10240*4,false);d.hidden=buffer(8*2048*4,false);
    d.y=buffer(10*8*2048*4,false);d.raw=buffer(8*2560*4,false);
    d.cache=buffer(5*capacity*stride,false);
    return d;
}
