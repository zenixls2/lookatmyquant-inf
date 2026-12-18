#include "anchor_pick.h"
#include <cassert>
#include <algorithm>
#include <random>
#include <numeric>
#include <vector>
#include <chrono>
#include <cstdio>

static uint32_t reference(const float *x,const uint32_t *ids,size_t n){
    unsigned best=0;
    for(unsigned i=0;i<n;i++){
        if(!std::isfinite(x[i]))return UINT32_MAX;
        if(x[i]>x[best] || (x[i]==x[best] && ids[i]<ids[best]))best=i;
    }
    return n?ids[best]:UINT32_MAX;
}
static uint32_t original(const float *x,const uint32_t *ids,size_t n){
    unsigned best=0;
    for(unsigned i=1;i<n;i++)
        if(x[i]>x[best] || (x[i]==x[best] && ids[i]<ids[best]))best=i;
    return ids[best];
}
int main(){
    constexpr size_t N=248320;
    std::mt19937 rng(20261218);
    std::vector<uint32_t> ids(N);
    std::iota(ids.begin(),ids.end(),0u);
    std::shuffle(ids.begin(),ids.end(),rng);
    std::vector<float> x(N);
    for(auto &v:x)v=float(int(rng()%64)-32);
    auto check=[&](size_t n){
        assert(anchor_pick(x.data(),ids.data(),n)==reference(x.data(),ids.data(),n));
    };
    for(unsigned i=0;i<2048;i++)check(i);
    for(float f:{INFINITY,-INFINITY,NAN}){
        for(unsigned i=0;i<129;i++){
            float backup=x[i];x[i]=f;check(129);x[i]=backup;
        }
    }
    for(size_t n:{16417,32801,65569,131105,248320})check(n);
    for(size_t i=0;i<N;i++)x[i]=i&1?-0.f:0.f;
    check(N);
    puts("2441 selector comparisons passed");
    std::normal_distribution<float> normal;
    for(auto &v:x)v=normal(rng);
    for(unsigned n:{32801,65569}){
        using Clock=std::chrono::steady_clock;
        double elapsed[2]={};
        for(unsigned rep=0;rep<80;rep++){
            uint32_t sums[2]={};
            for(unsigned k=0;k<2;k++){
                unsigned arm=(k+rep)%2;
                auto fn=arm?anchor_pick:original;
                auto start=Clock::now();
                for(unsigned j=0;j<12;j++){
                    unsigned off=(j*9791+rep*17)%(N-n);
                    sums[arm]+=fn(x.data()+off,ids.data()+off,n);
                }
                elapsed[arm]+=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            }
            assert(sums[0]==sums[1]);
        }
        printf("%u mean us/row scalar %.3f SIMD %.3f\n",n,elapsed[0]/960,elapsed[1]/960);
    }
}
