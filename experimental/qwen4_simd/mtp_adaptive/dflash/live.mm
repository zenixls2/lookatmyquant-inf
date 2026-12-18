// One guarded request. One in-flight draft. The verifier joins before mutating draft inputs.
#include "block.hpp"
#include "selector_lm8.hpp"
#include "native_qwen4_vocab.h"
#include "native_qwen4_head.h"
#include <Accelerate/Accelerate.h>
#include <cmath>

extern "C" void *df_source();
extern "C" int df_quad_head(native_qwen4_head *,void *,void *const *,void *const *,void *const *,unsigned,unsigned);
constexpr unsigned V=248320;
struct Live {
    DraftKV kv;
    Draft block;
    Pipe pack;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> pending;
    native_qwen4_head *head;
    native_qwen4_vocab *vocab;
    Buf x[8],rot[8],packed[8],logits[8],token[8];
    std::vector<float> matrix;
    Codebook pre,suc;
    unsigned limit=V;
    unsigned anchor,pos;
    Live(const char *root,const char *shaders){
        auto dev=((__bridge Buf)df_source()).device;
        queue=[dev newCommandQueue];
        check(queue && getenv("QWEN4_MEMORY_GUARD_PID"));
        FILE *f=fopen(getenv("DF_WEIGHTS"),"rb");
        check(f);
        auto buffer=[&](size_t bytes,bool load=true){
            auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            check(b && (!load || fread(b.contents,1,bytes,f)==bytes));return b;
        };
        auto library=[&](NSString *name){
            auto path=[@(getenv("DF_SRC")) stringByAppendingPathComponent:name];
            auto src=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
            NSError *err=nil;
            auto lib=[dev newLibraryWithSource:src options:nil error:&err];
            if(!lib)NSLog(@"%@",err);
            check(lib!=nil);return lib;
        };
        auto pipeline=[&](id<MTLLibrary> lib,NSString *name){
            auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
            check(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=256);
            return p;
        };
        auto ctx=library(@"kv.metal"),dense=library(@"draft.metal"),layers=library(@"block.metal");
        kv=make_kv([&](NSString *name){return pipeline(ctx,name);},buffer,false);
        block=make_block([&](NSString *name,bool first=false){return pipeline(first?dense:layers,name);},buffer,kv.cache);
        pack=pipeline(library(@"pack.metal"),@"df_pack");
        auto read=[&](std::vector<float>& values,unsigned n){
            values.resize(n);check(fread(values.data(),4,n,f)==n);
        };
        read(matrix,256*2048);pre.load(f,V);suc.load(f,V);
        check(fgetc(f)==EOF && !fclose(f));
        auto source=[&](NSString *name){
            return [NSString stringWithContentsOfFile:[@(shaders) stringByAppendingPathComponent:name]
                     encoding:NSUTF8StringEncoding error:nil];
        };
        char error[1024]={};
        void *device=(__bridge void *)dev;
        head=native_qwen4_head_create(device,root,NATIVE_QWEN4_HEAD_BYTES,
                                       source(@"qwen4_head.metal").UTF8String,error,sizeof error);
        vocab=native_qwen4_vocab_create(device,root,source(@"qwen4_vocab.metal").UTF8String,error,sizeof error);
        if(!head || !vocab)fprintf(stderr,"dfinit %s\n",error);
        check(head && vocab);
        if(getenv("DF_LIMIT"))limit=atoi(getenv("DF_LIMIT"));
        check(limit==V || limit==65569 || limit==32801 || limit==16417);
        fprintf(stderr,"dflimit %u\n",limit);
        for(unsigned i=0;i<8;i++){
            x[i]=buffer(4096,false);rot[i]=buffer(11*4096,false);packed[i]=buffer(4*V,false);
            logits[i]=buffer(4*V,false);token[i]=buffer(4,false);
            // Uncomputed rows must contribute zero probability mass. Keep
            // them finite for the native calibration and winner checks.
            auto scores=(float*)packed[i].contents;
            std::fill(scores+limit,scores+V,-1.e20f);
        }
    }
    ~Live(){
        check(!pending);
        native_qwen4_vocab_destroy(vocab);native_qwen4_head_destroy(head);
    }
    void launch(unsigned start,unsigned id,const float *emb,const float *mask){
        check(!pending && start>kv.committed && start<191 && id<V);
        pos=start;anchor=id;
        auto src=(__bridge Buf)df_source();
        size_t offset=kv.committed*20480;
        memcpy((char*)kv.taps.contents+offset,(char*)src.contents+offset,(pos-kv.committed)*20480);
        memcpy(block.embeddings.contents,mask,8192);
        memcpy((char*)block.embeddings.contents+(pos-63)*8192,emb,8192);
        auto cb=[queue commandBuffer];
        while(kv.committed<pos){
            unsigned n=std::min(8u,pos-kv.committed);
            kv.encode(cb,n,191);kv.committed+=n;
        }
        block.encode(cb,pos);
        void *a[8],*b[8],*c[8];
        auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pack];
        for(unsigned i=0;i<8;i++){
            [enc setBuffer:block.a offset:i*8192 atIndex:0];
            [enc setBuffer:x[i] offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            a[i]=(__bridge void *)x[i];b[i]=(__bridge void *)rot[i];c[i]=(__bridge void *)packed[i];
        }
        [enc endEncoding];
        void *cmd=(__bridge void *)cb;
        for(unsigned i=0;i<8;i+=4)check(df_quad_head(head,cmd,a+i,b+i,c+i,4,limit));
        for(unsigned i=1;i<8;i++)
            check(native_qwen4_vocab_encode(vocab,cmd,c[i],(__bridge void *)logits[i],(__bridge void *)token[i]));
        pending=cb;
        [cb commit];
    }
    void select(unsigned *out){
        struct Top {float scores[16];unsigned ids[16];};
        Top rows[7]={};
        auto results=rows;
        dispatch_apply(7,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t row){
            auto &r=results[row];
            for(float &v:r.scores)v=-INFINITY;
            auto input=(const float*)logits[row+1].contents;
            for(unsigned j=0;j<V;j++){
                float v=input[j];
                if(v<=r.scores[15])continue;
                int k=15;
                for(;k>0 && v>r.scores[k-1];--k){r.scores[k]=r.scores[k-1];r.ids[k]=r.ids[k-1];}
                r.scores[k]=v;r.ids[k]=j;
            }
            check(r.ids[0]==*(unsigned*)token[row+1].contents && std::isfinite(r.scores[15]));
        });
        alignas(64) float proj[7][256];
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,7,256,2048,1.f,
                    (float*)block.a.contents+2048,2048,matrix.data(),2048,0.f,proj[0],256);
        alignas(64) float decoded[256];
        auto lut=(const float *)block.lut.contents;
        unsigned prev=anchor;
        for(unsigned j=0;j<7;j++){
            auto &row=rows[j];
            pre.decode(prev,lut,decoded);
            for(int k=0;k<256;k++)proj[j][k]*=decoded[k];
            float best=-INFINITY;
            for(int i=0;i<16;i++){
                suc.decode(row.ids[i],lut,decoded);
                float score=row.scores[i]+cblas_sdot(256,proj[j],1,decoded,1);
                check(std::isfinite(score));
                if(score>best){prev=row.ids[i];best=score;}
            }
            out[j]=prev;
        }
    }
};
static Live *live;
static dispatch_group_t ready;
static unsigned guesses[7];
extern "C" void df_init(const char *root,const char *shaders){
    @autoreleasepool {check(!live);live=new Live(root,shaders);ready=dispatch_group_create();}
}
extern "C" void df_launch(unsigned pos,unsigned id,const float *emb,const float *mask){
    @autoreleasepool {
        // Encode on the draft thread too. The caller keeps both embeddings
        // and the committed feature prefix immutable through df_join.
        check(live && !live->pending);
        dispatch_group_async(ready,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            @autoreleasepool {
                live->launch(pos,id,emb,mask);
                auto cb=live->pending;
                [cb waitUntilCompleted];
                check(cb.status==MTLCommandBufferStatusCompleted);
                live->select(guesses);
            }
        });
    }
}
extern "C" void df_join(unsigned *out){
    dispatch_group_wait(ready,DISPATCH_TIME_FOREVER);
    auto cb=live->pending;
    fprintf(stderr,"dfgpu %u %.9f %.9f %u %u %u %u %u %u %u\n",live->pos,cb.GPUStartTime,cb.GPUEndTime,
            guesses[0],guesses[1],guesses[2],guesses[3],guesses[4],guesses[5],guesses[6]);
    memcpy(out,guesses,sizeof guesses);
    live->pending=nil;
}
extern "C" void df_finish(){delete live;live=nullptr;ready=nil;}
