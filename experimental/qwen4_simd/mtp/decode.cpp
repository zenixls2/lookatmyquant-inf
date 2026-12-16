#ifdef NDEBUG
#error "MTP validation requires assertions"
#endif
#include "guarded_worker.h"
#include "predict.hpp"
#include <chrono>
#include <memory>
using Clock=std::chrono::steady_clock;
using Model=native_qwen4_model;
using mtp::F;
template<class Fn>
static Fn symbol(void *lib,const char *key) {
    auto fn=reinterpret_cast<Fn>(dlsym(lib,key));
    assert(fn);return fn;
}

extern "C" int begin_request(const char *,uint32_t *);
extern "C" int send_verified(uint32_t);
int main(int argc,char **argv) {
    assert((argc==8 || argc==9) && guarded());
    const char *mode=argc==9 ? argv[8] : "stock";
    if(strcmp(mode,"stock") && strcmp(mode,"fast")) return 2;
    auto lib=verified_library(argv[1],argv[2]);
    assert(lib);
    auto start=symbol<decltype(&native_qwen4_model_open_with_router)>(
        lib,"native_qwen4_model_open_with_router");
    auto step=symbol<decltype(&native_qwen4_model_step)>(lib,"native_qwen4_model_step");
    auto close_model=symbol<decltype(&native_qwen4_model_close)>(lib,"native_qwen4_model_close");
    auto wide=symbol<int(*)(Model*,float*)>(lib,"q4_wide");

    auto head=symbol<int(*)(Model*,const float*,uint32_t*)>(lib,"native_qwen4_model_propose");
    auto embed=symbol<int(*)(Model*,uint32_t,float*)>(lib,"native_qwen4_model_embedding");
    uint32_t prompt[64];
    constexpr unsigned depth=2;
    FILE *logits=fopen(argv[7],"wbx");
    assert(logits);
    using Verify=int(*)(Model*,unsigned,const uint32_t*,unsigned,uint32_t*,uint16_t*,float*);
    auto group=symbol<Verify>(lib,"q4_verify_group");
    std::unique_ptr<mtp::Predictor> draft;
    if(depth) draft=std::make_unique<mtp::Predictor>(argv[5]);
    auto model=start(argv[3],argv[4],Capacity,mode);
    assert(model);
    fprintf(stderr,"q4router %s\n",mode);
    F h(8192),emb(2048),scores(4*Vocab);
    std::vector<uint16_t> raw(4*8192);
    uint32_t token=0;
    assert(begin_request(argv[6],prompt));
    auto warm=symbol<int(*)(Model*,const uint32_t*,uint16_t*,size_t)>(lib,"q4_warm_prompt");
    const bool batched=getenv("Q4_WARM")!=nullptr;
    std::vector<uint16_t> history(63*8192);
    unsigned char digests[64][32];
    if(batched) assert(warm(model,prompt,history.data(),history.size()));
    for(unsigned t=0;t<64;t++){
        if(batched && t<63){
            for(unsigned j=0;j<8192;j++) h[j]=mtp::unpack(history[8192*t+j]);
        }else{
            assert(step(model,t,prompt[t],&token,t==63?scores.data():nullptr));
            assert(wide(model,h.data()));
        }
        CC_SHA256(h.data(),8192*sizeof(float),digests[t]);
        if(draft){
            if(t<63){
                assert(embed(model,prompt[t+1],emb.data()));
                draft->step(t+1,emb,h,false);
            }
        }
    }
    for(unsigned t=0;t<64;t++){
        fprintf(stderr,"q4warm %u ",t);
        for(auto byte:digests[t]) fprintf(stderr,"%02x",byte);
        fputc('\n',stderr);
    }
    assert(send_verified(token));
    F first(scores.begin(),scores.begin()+Vocab);
    unsigned rounds=0,offered=0,accepted=0;
    for(unsigned pos=64;pos<191;){
        unsigned n=std::min(depth+1,191-pos),keep=1;
        uint32_t input[4]={token},picks[4]={};
        F x=h;
        for(unsigned i=0;i+1<n;i++){
            assert(embed(model,input[i],emb.data()));
            x=draft->step(pos+i,emb,x);
            auto check=draft->final.mix(x);
            assert(head(model,check.data(),&input[i+1]));
        }
        if(n==1){
            assert(step(model,pos,token,picks,nullptr));
        }else{
            keep=group(model,pos,input,n,picks,raw.data(),nullptr);
            assert(keep && keep<=n);
        }
        for(unsigned i=0;i<keep;i++){
            token=picks[i];
            if(i+1<n) assert((token==input[i+1])==(i+1<keep));
            assert(send_verified(token));
        }
        if(draft && n>1){
            // The first proposed row has the exact target feature. Replace
            // every later retained draft KV row using the verified residual.
            draft->truncate(pos);
            for(unsigned i=0;i<keep;i++){
                for(unsigned j=0;j<8192;j++) h[j]=mtp::unpack(raw[i*8192+j]);
                if(i+1<keep){
                    assert(embed(model,picks[i],emb.data()));
                    draft->step(pos+i+1,emb,h,false);
                }
            }
            assert(draft->keys.size()==pos+keep-1);
        }
        ++rounds;
        offered+=n-1;
        accepted+=keep-1;
        pos+=keep;
    }
    fprintf(stderr,"q4served %u %u %u\n",rounds,accepted,offered);
    assert(close_model(model));
    assert(fwrite(first.data(),sizeof(float),Vocab,logits)==Vocab && !fclose(logits));
}
