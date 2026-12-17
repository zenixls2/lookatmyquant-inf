#include "lamq_projected_cache.hpp"
#include <cassert>
int main(){
    lamq::ProjectedCache<2048,256> p,q;
    unsigned calls=0;
    std::vector<float> x,ref(2048);
    auto make=[&](){++calls;return ref;};
    for(unsigned i=0;i<2048;i++){
        uint32_t u=((i&1)<<31)|((i%255)<<23)|((i%128)<<16);
        std::memcpy(&ref[i],&u,4);
    }
    assert(!p.get(7,x,make,true));
    x.clear();
    assert(p.get(7,x,make,true) && !std::memcmp(x.data(),ref.data(),8192));
    assert(!p.get(7,x,make,false) && !q.get(7,x,make,true) && calls==3);
    ref.pop_back();
    assert(!p.get(263,x,make,true) && !p.get(263,x,make,true));
    ref.push_back(0.f);
    ref[0]=0.1f;
    assert(!p.get(263,x,make,true) && !p.get(263,x,make,true));
    ref[0]=1.f;
    for(unsigned i=1;i<=255;i++)assert(!p.get(7+256*i,x,make,true));
    assert(p.bytes()==1048576 && p.get(263,x,make,true) && x[0]==1.f);
    assert(!p.get(0,x,make,true) && !p.get(0,x,make,true));
    assert(p.get(7,x,make,true) && x[0]==0.f);
}
