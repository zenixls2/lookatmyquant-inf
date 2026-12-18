#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <array>
using Buf=id<MTLBuffer>;
using Pipe=id<MTLComputePipelineState>;
#include "kv.hpp"
struct Matrix {
    unsigned n,m,p;
    Buf signs,h,codes,scales;
};
struct Layer {
    Buf an,mn,qn,kn,ac,mc;
    Matrix attention,q,k,v,o,mlp,gate,up,down;
};
struct Draft {
    Pipe rotate,project,norm,conv,qk,gqa,swiglu;
    Buf lut,cache,finalNorm,embeddings,x,a,b,y,q,k,v,att,delta,gate,up,rotated;
    Layer layers[5];
    void encode(id<MTLCommandBuffer> cb,unsigned pos){
        check(64<=pos && pos<=190);
        auto copy=[cb blitCommandEncoder];
        for(unsigned row=0;row<8;row++){
            NSUInteger offset=row?0:(1+pos-64)*8192;
            [copy copyFromBuffer:embeddings sourceOffset:offset toBuffer:x destinationOffset:row*8192 size:8192];
        }
        [copy endEncoding];
        auto dispatch=[&](Pipe state,std::initializer_list<Buf> bufs,unsigned groups,unsigned width,
                          unsigned height=1,const void *data=nullptr,unsigned size=0,unsigned cacheOffset=0){
            auto e=[cb computeCommandEncoder];
            check(e!=nil);
            [e setComputePipelineState:state];
            unsigned index=0;
            for(Buf value:bufs){
                [e setBuffer:value offset:(value==cache?cacheOffset:0) atIndex:index];
                index++;
            }
            if(size)[e setBytes:data length:size atIndex:index];
            [e dispatchThreadgroups:MTLSizeMake(groups,height,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            [e endEncoding];
        };
        auto linear=[&](const Matrix &mat,Buf src,Buf dst){
            unsigned shape[]={mat.n,mat.p},dims[]={mat.n,mat.m,8,0};
            dispatch(rotate,{src,mat.signs,mat.h,rotated},mat.p,256,8,shape,8);
            dispatch(project,{rotated,mat.codes,mat.scales,lut,dst},mat.m/8,128,1,dims,16);
        };
        unsigned before=0,after=1,query[]={pos,16},key[]={pos,2};
        for(unsigned i=0;i<5;i++){
            auto &l=layers[i];
            dispatch(norm,{x,l.an,a},8,256);
            linear(l.attention,a,delta);
            dispatch(conv,{a,delta,l.ac,b},64,256,1,&before,4);
            linear(l.q,b,q);linear(l.k,b,k);linear(l.v,b,v);
            dispatch(qk,{q,l.qn},128,32,1,query,8);
            dispatch(qk,{k,l.kn},16,32,1,key,8);
            dispatch(gqa,{q,k,v,cache,att},128,128,1,&pos,4,i*191*512*2);
            linear(l.o,att,y);
            dispatch(conv,{y,delta,l.ac,x},64,256,1,&after,4);
            dispatch(norm,{x,l.mn,a},8,256);
            linear(l.mlp,a,delta);
            dispatch(conv,{a,delta,l.mc,b},64,256,1,&before,4);
            linear(l.gate,b,gate);linear(l.up,b,up);
            dispatch(swiglu,{gate,up},192,256);
            linear(l.down,gate,y);
            dispatch(conv,{y,delta,l.mc,x},64,256,1,&after,4);
        }
        dispatch(norm,{x,finalNorm,a},8,256);
    }
};

template<class Pipeline,class Allocate>
static Draft make_block(Pipeline pipe,Allocate buffer,Buf cache){
    Draft d;
    d.rotate=pipe(@"df_rotate",true); d.project=pipe(@"df_matrix",true);
    d.norm=pipe(@"df_norm");d.conv=pipe(@"df_convolve");d.qk=pipe(@"df_qk");
    d.gqa=pipe(@"df_gqa");d.swiglu=pipe(@"df_swiglu");
    d.lut=buffer(1024);d.cache=cache?cache:buffer(5*191*512*2);
    d.embeddings=buffer(129*8192,!cache);d.finalNorm=buffer(4096);
    auto matrix=[&](unsigned n,unsigned m){
        unsigned p=n==6144?12:1;
        return Matrix{n,m,p,buffer(n),buffer(p*p*4),buffer(m*n),buffer(m*4)};
    };
    for(auto &l:d.layers){
        l.an=buffer(4096);l.mn=buffer(4096);l.qn=buffer(256);l.kn=buffer(256);
        l.ac=buffer(16384);l.mc=buffer(16384);
        l.attention=matrix(2048,512);l.q=matrix(2048,2048);
        l.k=matrix(2048,256);l.v=matrix(2048,256);l.o=matrix(2048,2048);
        l.mlp=matrix(2048,512);l.gate=matrix(2048,6144);l.up=matrix(2048,6144);
        l.down=matrix(6144,2048);
    }
    for(Buf __strong *b:{&d.x,&d.a,&d.b,&d.y,&d.q,&d.att})*b=buffer(8*8192,false);
    d.k=buffer(8*256*4,false);d.v=buffer(8*256*4,false);d.delta=buffer(8*512*4,false);
    d.gate=buffer(8*6144*4,false);d.up=buffer(8*6144*4,false);d.rotated=buffer(8*6144*4,false);
    return d;
}
