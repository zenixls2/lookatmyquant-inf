#pragma once
#include "pack.hpp"
#include <arm_neon.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

namespace mtp {
inline float sig(float x) { return bf(1.f/(1.f+std::exp(-x))); }
inline float silu(float x){ return bf(x*sig(x)); }
inline void rms(float *x,const float *w,int n){
    float s=0;
    for(int i=0;i<n;i++) s+=x[i]*x[i];
    float r=1/std::sqrt(s/n+1e-6f);
    for(int i=0;i<n;i++) x[i]=bf(x[i]*r*w[i]);
}
inline void rotate(F &v,const int8_t *signs,const uint8_t *bits=nullptr){
    unsigned n=v.size();
    assert(n && !(n&(n-1)) && (!!signs!=!!bits));
    for(unsigned i=0;i<n;i++) v[i]*=signs ? signs[i] : ((bits[i/8]>>(i%8))&1 ? 1:-1);
    for(unsigned h=1;h<n;h*=2) for(unsigned i=0;i<n;i+=2*h) for(unsigned j=i;j<i+h;j++){
        float a=v[j],b=v[j+h]; v[j]=a+b;v[j+h]=a-b;
    }
    float r=1/std::sqrt(float(n));
    for(float &x:v) x=halfround(x*r);
}
struct Matrix {
    int m,n;
    F w;
    const int8_t *signs=nullptr;
    Matrix(const Pack &p,S key,int rows,int cols,bool lm=false):m(rows),n(cols),w(m*n){
        if(lm){
            S name="lin."+key+".";
            auto codes=p.dense.get<uint8_t>(name+"codes","U8",{m,n});
            auto scale=p.dense.get<__fp16>(name+"scales","F16",{m});
            auto levels=p.lut.get<float>("lm8","F32",{256});
            signs=p.dense.get<int8_t>(name+"s_in","I8",{n});
            for(int i=0;i<m;i++) for(int j=0;j<n;j++)
                w[i*n+j]=levels[codes[i*n+j]]*float(scale[i]);
        } else {
            auto raw=p.steer.get<uint16_t>("mtp."+key+".weight","BF16",{m,n});
            for(int i=0;i<m*n;i++) w[i]=unpack(raw[i]);
        }
    }
    void mul(const float *v,float *out,bool round=true)const{
        F tmp;
        if(signs){tmp.assign(v,v+n);rotate(tmp,signs);v=tmp.data();}
        cblas_sgemv(CblasRowMajor,CblasNoTrans,m,n,1,w.data(),n,v,1,0,out,1);
        if(round) for(int i=0;i<m;i++) out[i]=bf(out[i]);
    }
    F operator()(const F &v,bool round=true)const{
        assert(int(v.size())==n);
        F y(m);mul(v.data(),y.data(),round);return y;
    }
};

struct Mixer {
    F norm;
    Matrix down,up;
    std::vector<Matrix> inject;
    Mixer(const Pack &p,S prefix,bool layer=true):
        norm(p.norm((layer?"layers.0.":"")+prefix+".hc_norm",8192,layer)),
        down(p,prefix+".input_mix_weight_down",256,8192,layer),
        up(p,prefix+".input_mix_weight_up",8192,256,layer){
        if(layer) inject.emplace_back(p,"layers.0."+prefix+".block_inject_weight",4,8192);
    }
    F mix(F hidden,F *inj=nullptr)const{
        assert(hidden.size()==8192);
        for(int k=0;k<8192;k+=2048) rms(&hidden[k],&norm[k],2048);
        F a=down(hidden);
        for(auto &v:a) v=silu(v*.25f);
        F g=up(a),out(2048);
        for(unsigned i=0;i<8192;i++) out[i%2048]=bf(out[i%2048]+bf(sig(g[i])*hidden[i]));
        for(auto &v:out) v=bf(v*.25f);
        if(inj){
            *inj=inject.at(0)(hidden);
            for(auto &v:*inj) v=2*sig(v*.25f);
        }
        return out;
    }
    static void add(F &h,const F &x,const F &inj){
        for(int i=0;i<8192;i++) h[i]=bf(h[i]+bf(x[i%2048]*inj[i/2048]));
    }
};

struct Experts {
    const uint32_t *gu,*dn;
    const __fp16 *gs,*ds;
    const int8_t *sign;
    const uint8_t *bits;
    float lut[4096];
    bool simd=getenv("Q4_NEON")!=nullptr;
// Adjacent trellis states share nine bits. Indexing by their 15-bit
    // union halves the number of dependent table loads. Values are exact
    // half precision copies of the scalar LUT, accumulated as FP32.
    alignas(64) uint32_t pairs[32768];
    void init_pairs(){
        for(unsigned i=0;i<32768;i++){
            const __fp16 h[2]={(__fp16)lut[i>>3],(__fp16)lut[i&4095]};
            memcpy(&pairs[i],h,4);
        }
    }
    float neon(const uint32_t *row,const F &x)const{
        float32x4_t a=vdupq_n_f32(0),b=a,c=a,d=a;
        const int n=int(x.size());
        const uint8_t *p=(const uint8_t*)row+n*3/8;
        for(int j=0;j<n;j+=16){
            uint64_t bits=0;
            p-=6;
            // The last six bytes of the packed row have zero extension.
            if(j) memcpy(&bits,p,8);
            else memcpy(&bits,p,6);
            const auto block=[&](unsigned shift){
                uint64_t two=uint64_t(pairs[(bits>>(shift+6))&32767]) |
                    (uint64_t(pairs[(bits>>shift)&32767])<<32);
                return vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(two)));
            };
            const float *v=x.data()+j;
            a=vfmaq_f32(a,block(36),vld1q_f32(v));
            b=vfmaq_f32(b,block(24),vld1q_f32(v+4));
            c=vfmaq_f32(c,block(12),vld1q_f32(v+8));
            d=vfmaq_f32(d,block(0),vld1q_f32(v+12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
    }

    explicit Experts(const Pack &p){
        auto &f=p.dense;
        gu=f.get<uint32_t>("exp.gu.rtr3.codes","I32",{256,1024,192});
        dn=f.get<uint32_t>("exp.dn.rtr3.codes","I32",{256,2048,48});
        gs=f.get<__fp16>("exp.gu.rtr3.scales","F16",{256,1024});
        ds=f.get<__fp16>("exp.dn.rtr3.scales","F16",{256,2048});
        sign=f.get<int8_t>("exp.gu.s_in","I8",{2048});
        bits=f.get<uint8_t>("exp.dn.rtr3.s_in_bits","U8",{256,64});
        auto levels=p.lut.get<float>("rtr3","F32",{4096});
        for(unsigned i=0;i<4096;i++) lut[i]=halfround(levels[i]);
        if(simd) init_pairs();
        for(S side:{"exp.gu.","exp.dn."}){
            auto slot=f.get<int>(side+"slot","I32",{256});
            auto eids=f.get<int>(side+"rtr3.eids","I32",{256});
            auto fmt=f.get<uint8_t>(side+"fmt","U8",{256});
            for(int i=0;i<256;i++) assert(slot[i]==i && eids[i]==i && fmt[i]==2);
        }
    }
    // Reverse trellis. An entry is the low 12 bits of the running state.
    float dot(const uint32_t *row,const F &x)const{
        if(simd) return neon(row,x);
        int n=x.size(),words=n*3/32;
        float sum=0;
        for(int j=0;j<n;j+=16){
            int k=3*((n-j)/16-1);
            const auto *p=(const uint16_t *)row+k;
            uint64_t a=uint64_t(p[0])|(uint64_t(p[1])<<16)|(uint64_t(p[2])<<32);
            if(k+3<2*words) a|=uint64_t(p[3])<<48;
            float s=0;
            for(int b=0;b<16;b++) s+=x[j+b]*lut[(a>>(45-3*b))&4095];
            sum+=s;
        }
        return sum;
    }
    F expert(int e,const F &x)const{
        F mid(512),out(2048);
        for(int i=0;i<512;i++){
            int r=e*1024+i;
            float a=bf(dot(gu+192*r,x)*float(gs[r]));
            float b=bf(dot(gu+192*(r+512),x)*float(gs[r+512]));
            mid[i]=bf(silu(a)*b);
        }
        rotate(mid,nullptr,bits+64*e);
        for(int i=0;i<2048;i++){
            int r=e*2048+i;
            out[i]=dot(dn+48*r,mid)*float(ds[r]);
        }
        return out;
    }
};

struct Predictor {
    Pack pack;
    F en,hn,qn,kn;
    Matrix fe,fh,q,k,v,o,gate,sg,up,down,sh;
    Mixer att,mlp,final;
    Experts experts;
    std::vector<F> keys,values;
    explicit Predictor(const S &root):pack(root),en(pack.norm("pre_fc_norm_embedding",2048)),
        hn(pack.norm("pre_fc_norm_hidden",8192)),qn(pack.norm("layers.0.self_attn.q_norm",256)),
        kn(pack.norm("layers.0.self_attn.k_norm",256)),fe(pack,"fc_embedding",2048,2048),
        fh(pack,"fc_hidden",2048,2048),q(pack,"self_attn.q_proj",8192,2048,true),
        k(pack,"layers.0.self_attn.k_proj",512,2048),v(pack,"layers.0.self_attn.v_proj",512,2048),
        o(pack,"self_attn.o_proj",2048,4096,true),gate(pack,"layers.0.mlp.gate",256,2048),
        sg(pack,"mlp.shared_expert.gate_proj",512,2048,true),up(pack,"mlp.shared_expert.up_proj",512,2048,true),
        down(pack,"mlp.shared_expert.down_proj",2048,512,true),sh(pack,"layers.0.mlp.shared_expert_gate",1,2048),
        att(pack,"attn_hyper_connection"),mlp(pack,"mlp_hyper_connection"),
        final(pack,"hyper_connection_mixer",false),experts(pack){}
    void truncate(size_t n){
        assert(keys.size()==values.size() && n<=keys.size());keys.resize(n);values.resize(n);
    }
    static void rope(float *x,const F &norm,unsigned pos){
        rms(x,norm.data(),256);
        for(int j=0;j<32;j++){
            double angle=pos*std::pow(1e7,-double(j)/32);
            float c=bf(std::cos(angle)),s=bf(std::sin(angle)),a=x[j],b=x[j+32];
            x[j]=bf(bf(a*c)-bf(b*s));x[j+32]=bf(bf(b*c)+bf(a*s));
        }
    }
    F attention(const F &x,unsigned pos){
        assert(pos==keys.size()+1 && pos<=192);
        F query=q(x),key=k(x),out(4096);
        for(int h=0;h<2;h++) rope(key.data()+h*256,kn,pos);
        keys.emplace_back(std::move(key));values.emplace_back(v(x));
        for(int h=0;h<16;h++){
            float *a=query.data()+512*h;
            rope(a,qn,pos);
            int off=(h/8)*256;
            F score(pos);
            for(unsigned t=0;t<pos;t++) score[t]=cblas_sdot(256,a,1,keys[t].data()+off,1)/16;
            float peak=*std::max_element(score.begin(),score.end()),z=0;
            for(auto &val:score){val=std::exp(val-peak);z+=val;}
            float *r=out.data()+h*256;
            for(unsigned t=0;t<pos;t++) cblas_saxpy(256,score[t]/z,values[t].data()+off,1,r,1);
            for(int i=0;i<256;i++) r[i]=bf(bf(r[i])*sig(a[i+256]));
        }
        return o(out);
    }
    F moe(const F &x)const{
        F logits=gate(x,false),xr=x;
        rotate(xr,experts.sign);
        std::array<int,256> ids; std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+8,ids.end(),[&](int i,int j){
            return logits[i]==logits[j] ? i<j : logits[i]>logits[j];
        });
        F out[8];
        auto dst=out;
        auto input=&xr;
        auto order=ids.data();
        dispatch_apply(8,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t j){
            dst[j]=experts.expert(order[j],*input);
        });
        float w[8],z=0;
        for(int j=0;j<8;j++){w[j]=std::exp(logits[ids[j]]-logits[ids[0]]);z+=w[j];}
        F shared=sg(x),b=up(x);
        for(int i=0;i<512;i++) shared[i]=bf(silu(shared[i])*b[i]);
        shared=down(shared);
        float factor=sig(sh(x)[0]);
        for(int i=0;i<2048;i++){
            float sum=0;
            for(int j=0;j<8;j++) sum+=out[j][i]*(w[j]/z);
            shared[i]=bf(bf(shared[i]*factor)+bf(sum));
        }
        return shared;
    }
    F step(unsigned pos,F embedding,F h,bool features=true){
        assert(embedding.size()==2048 && h.size()==8192 && keys.size()+1==pos);
        rms(embedding.data(),en.data(),2048);
        F e=fe(embedding),next(8192);
        for(int j=0;j<8192;j+=2048){
            rms(&h[j],&hn[j],2048);
            fh.mul(&h[j],&next[j]);
            for(int i=0;i<2048;i++) next[j+i]=bf(next[j+i]+e[i]);
        }
        F inj;
        auto x=att.mix(next,&inj);
        if(!features){
            assert(pos<=192);
            F key=k(x);
            for(int h=0;h<2;h++) rope(key.data()+h*256,kn,pos);
            keys.emplace_back(std::move(key));
            values.emplace_back(v(x));
            return {};
        }
        auto y=attention(x,pos);
        Mixer::add(next,y,inj);
        x=mlp.mix(next,&inj);
        Mixer::add(next,moe(x),inj);
        for(float a:next) assert(std::isfinite(a));
        return next;
    }
};
}
