#include "lamq_compact_gemv.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <sys/sysctl.h>

static float value(uint16_t bits,bool bf) {
    if (bf) {
        float x;
        uint32_t u=uint32_t(bits)<<16;
        memcpy(&x,&u,4);
        return x;
    }
    __fp16 x;
    memcpy(&x,&bits,2);
    return x;
}

int main(){
    for(const char *key:{"hw.optional.arm.FEAT_BF16","hw.optional.arm.FEAT_FHM"}){
        int value=0;
        size_t bytes=sizeof value;
        if(sysctlbyname(key,&value,&bytes,nullptr,0) || !value){
            puts("SKIP missing BF16 or FHM");
            return 0;
        }
    }
    std::mt19937 rng(7861);
    assert(lamq_compact::pack(1.00390625f,true)==0x3f80);
    assert(lamq_compact::pack(1.01171875f,true)==0x3f82);
    unsigned count=0;
    for(bool bf:{false,true})for(int m:{4,12,132,256})for(int n:{16,128,2048,8192}){
        std::vector<uint16_t> w(m*n);
        std::vector<float> x(n),got(m+2),first;
        std::vector<double> ref(m),abs_sum(m);
        auto draw=[&](){return (int(rng()%10001)-5000)*0.00013f;};
        for(auto &v:w) v=lamq_compact::pack(draw(),bf);
        for(auto &v:x) v=draw();
        for(int i=0;i<m;i++) for(int j=0;j<n;j++){
            double u=double(value(w[i*n+j],bf))*value(lamq_compact::pack(x[j],bf),bf);
            ref[i]+=u;abs_sum[i]+=fabs(u);
        }
        for(unsigned jobs:{1,4,8,16,32}){
            std::fill(got.begin(),got.end(),-9999.f);
            lamq_compact::gemv(w.data(),x.data(),got.data()+1,m,n,bf,jobs);
            assert(got.front()==-9999.f && got.back()==-9999.f);
            if(jobs==1) first=got;
            else assert(got==first);
            for(int i=0;i<m;i++){
                assert(std::isfinite(got[i+1]));
                assert(fabs(got[i+1]-ref[i])<=2e-6*abs_sum[i]+1e-8);
                count++;
            }
        }
    }
    for(int n:{16,2048}) {
        int m=n==16 ? 44 : 2048;
        std::vector<uint16_t> w(m*n);
        std::vector<float> x(4*n),y(4*m),ref(4*m);
        for(auto &v:w) v=lamq_compact::pack((int(rng()%65535)-32767)*0.0001f,true);
        for(auto &v:x) v=(int(rng()%65535)-32767)*0.0001f;
        for(int j=0;j<4;j++)
            lamq_compact::gemv(w.data(),x.data()+j*n,ref.data()+j*m,m,n,true,4);
        lamq_compact::four(w.data(),x.data(),y.data(),m,n,8);
        assert(!memcmp(y.data(),ref.data(),ref.size()*sizeof(float)));
        count+=4*m;
    }
    printf("PASS %u output checks\n",count);
}
