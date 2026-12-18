// Offline row encoder. One independent block per dispatch iteration.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cstring>
#include <atomic>

// Beam search from state zero. Store symbols in reverse column order
// so the reader obtains each state from a single 12-bit window.
template<int beam>
static double trellis(const float *v,int n,const float *lut,uint32_t *out) {
    struct Node {float cost; unsigned state, prev;};

    using Layer=std::array<Node,beam>;
    thread_local std::vector<Layer> history;
    history.resize(n+1);
    history[0][0]={0,0,0};
    for(int i=0;i<n;i++){
        auto &next=history[i+1];
        for(auto &a:next)a.cost=INFINITY;
        for(int k=0;k<(i?beam:1);k++){
            Node p=history[i][k];
            unsigned base=(p.state<<3)&4095;
            for(unsigned j=0;j<8;j++){
                float d=v[i]-lut[base+j], cost=p.cost+d*d;
                if(cost>=next.back().cost)continue;
                int t=beam-1;
                while(t && cost<next[t-1].cost){next[t]=next[t-1];--t;}
                next[t]={cost,base+j,unsigned(k)};
            }
        }
    }
    unsigned path=0;
    for(int i=n;i>0;i--){
        Node node=history[i][path];
        unsigned bit=(n-i)*3, sym=node.state&7;
        out[bit/32]|=sym<<(bit%32);
        if(bit%32>29)out[bit/32+1]|=sym>>(32-bit%32);
        path=node.prev;
    }
    return history[n][0].cost;
}

extern "C" int encode(const uint16_t *src,int m,int n,const int8_t *sign,
        const float *paley,int p,const float *lut,int bits,uint32_t *output,
        __fp16 *scales,double *stats) {
    if(m<=0 || n<=0 || n>16384 || n%32 || p<1 || p>n || n%p ||
        ((n/p)&(n/p-1)) || (bits!=3 && bits!=4 && bits!=5 && bits!=6 && bits!=8))return 0;
    std::atomic<bool> failed(false);
    auto *bad=&failed;
    const int block=64;
    dispatch_apply((m+block-1)/block,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^(size_t b){
        int first=int(b)*block,count=std::min(block,m-first);
        std::vector<float> x(count*n),y;
        const uint16_t *raw=src+size_t(first)*n;
        for(int i=0;i<count;i++)for(int j=0;j<n;j++){
            unsigned u=unsigned(raw[i*n+j])<<16;
            float f;std::memcpy(&f,&u,4);
            x[i*n+j]=f*sign[j];
        }
        if(p>1){
            y.resize(x.size());
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count*n/p,p,p,
                        1,x.data(),p,paley,p,0,y.data(),p);
            x.swap(y);
        }
        for(int i=0;i<count;i++){
            int row=first+i;
            float *v=x.data()+i*n;
            for(int h=p;h<n;h*=2)for(int a=0;a<n;a+=2*h)
                for(int j=a;j<a+h;j++){
                    float r=v[j],s=v[j+h];v[j]=r+s;v[j+h]=r-s;
                }
            double power=0;
            for(int j=0;j<n;j++)power+=double(v[j])*v[j];
            float scale=scales[row]=std::sqrt(power)/n;
            if(!std::isfinite(power) || !std::isfinite(scale) || (!scale && power)){
                bad->store(true);return;
            }
            stats[2*row]=power/n;
            stats[2*row+1]=0;
            uint32_t *out=output+size_t(row)*(n/32)*bits;
            std::fill_n(out,(n/32)*bits,0u);
            if(!scale)continue;
            float norm=1/(scale*std::sqrt(float(n)));
            for(int j=0;j<n;j++)v[j]*=norm;
            double err=0;
            if(bits==3){
                err=trellis<4>(v,n,lut,out);
#ifdef REFINE_PACK
                // A wider beam can prune a winning narrow path. Keep both candidates.
                std::vector<uint32_t> other(n/32*3);
                double wide=trellis<8>(v,n,lut,other.data());
                if(wide<err)std::copy(other.begin(),other.end(),out);
#endif
            }
            else for(int j=0;j<n;j++){
                int k=std::lower_bound(lut,lut+(1<<bits),v[j])-lut;
                if(k==(1<<bits) || (k && v[j]-lut[k-1]<=lut[k]-v[j]))--k;
                float diff=lut[k]-v[j];err+=diff*diff;
                unsigned bit=j*bits;
                out[bit/32]|=unsigned(k)<<(bit%32);
                if(bit%32+bits>32)out[bit/32+1]|=unsigned(k)>>(32-bit%32);
            }
#ifdef REFINE_PACK
            // Fit the scale to the actual decoded vector. Compare after FP16 rounding.
            double vd=0,dd=0;
            std::vector<float> decoded(n);
            for(int j=0;j<n;j++){
                unsigned bit=(bits==3?n-1-j:j)*bits, idx=bit/32;
                uint32_t q=out[idx]>>(bit%32);
                unsigned width=bits==3?12:bits;
                if(bit%32+width>32 && idx+1<unsigned(n/32*bits))
                    q|=out[idx+1]<<(32-bit%32);
                double d=decoded[j]=lut[q&((1u<<width)-1)];
                vd+=v[j]*d;
                dd+=d*d;
            }
            float candidate=dd?float(__fp16(scale*vd/dd)):scale;
            double ratio=candidate/scale;
            double baseline=0,fit=0;
            for(int j=0;j<n;j++){
                double a=double(v[j])-decoded[j],b=double(v[j])-decoded[j]*ratio;
                baseline+=a*a;
                fit+=b*b;
            }
            err=baseline;
            if(candidate>0 && std::isfinite(candidate) && fit<baseline){
                scales[row]=candidate;
                err=fit;
            }
#endif
            stats[2*row+1]=err*scale*scale;
        }
    });
    return !failed.load();
}

// Compatibility export for the existing BF16 Inkling readers.
extern "C" int restore(const uint32_t *codes,int m,int n,const int8_t *sign,
        const float *paley,int p,const float *lut,int bits,uint16_t *dst,
        const __fp16 *scales) {
    if(m<=0 || n<=0 || n>16384 || n%32 || p<1 || p>n || n%p ||
       ((n/p)&(n/p-1)) || (bits!=4 && bits!=5 && bits!=6 && bits!=8))return 0;
    const int block=64, words=n/32*bits;
    dispatch_apply((m+block-1)/block,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^(size_t b){
        int first=int(b)*block,count=std::min(block,m-first);
        std::vector<float> x(count*n),y;
        for(int i=0;i<count;i++){
            auto row=codes+size_t(first+i)*words;
            float *v=x.data()+i*n;
            for(int j=0;j<n;j++){
                unsigned bit=j*bits;
                unsigned q=row[bit/32]>>(bit%32);
                if(bit%32+bits>32)q|=row[bit/32+1]<<(32-bit%32);
                v[j]=lut[q&((1u<<bits)-1)];
            }
            for(int h=p;h<n;h*=2)for(int a=0;a<n;a+=2*h)
                for(int j=a;j<a+h;j++){
                    float r=v[j],s=v[j+h];v[j]=r+s;v[j+h]=r-s;
                }
        }
        if(p>1){
            y.resize(x.size());
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,count*n/p,p,p,
                        1,x.data(),p,paley,p,0,y.data(),p);
            x.swap(y);
        }
        for(int i=0;i<count;i++){
            float scale=float(scales[first+i])/std::sqrt(float(n));
            for(int j=0;j<n;j++){
                float f=x[i*n+j]*scale*sign[j];
                unsigned u;std::memcpy(&u,&f,4);
                dst[size_t(first+i)*n+j]=(u+0x7fffu+((u>>16)&1))>>16;
            }
        }
    });
    return 1;
}
