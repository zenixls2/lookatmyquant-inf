// Isolate history ownership with a deterministic predictor, including
// provisional commits shorter and longer than the true verified prefix.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
using F=std::vector<float>;
struct Model {};
namespace mtp {
static float unpack(uint16_t x){return x;}
struct Predictor {
    std::vector<F> keys,values;
    void truncate(unsigned n){
        assert(n<=keys.size() && keys.size()==values.size());
        keys.resize(n);values.resize(n);
    }
    F step(unsigned pos,F e,F h){
        assert(keys.size()==pos-1);
        keys.push_back({float(pos),e[0]});
        values.push_back({h[2],float(pos+1)});
        h[0]=e[0]+h[2];
        return h;
    }
};
}
#include "anchor.inc"
static int embed(Model *,uint32_t token,float *dst){
    for(unsigned i=0;i<2048;i++)dst[i]=float(token+i);
    return 1;
}
int main(){
    unsigned checks=0;
    uint16_t row[8192];
    for(unsigned j=0;j<8192;j++)row[j]=uint16_t(j+5);
    for(unsigned width:{3u,4u})for(unsigned predicted=1;predicted<=width;predicted++)
    for(unsigned actual=1;actual<=width;actual++)for(unsigned bad=0;bad<4;bad++){
        unsigned pos=64;
        mtp::Predictor d;
        for(unsigned i=0;i<pos+width-1;i++){
            d.keys.push_back({float(i)});
            d.values.push_back({float(i*i)});
        }
        auto pristine=d;
        Anchor a(&d,nullptr,embed);
        Anchor::predict(&a,pos,width,predicted,425,row);
        assert(d.keys==pristine.keys && d.values==pristine.values);
        d.truncate(pos+actual-1);
        F x(row,row+8192),e(2048);
        embed(nullptr,425,e.data());
        if(bad==1)x[213]++;
        if(bad==2)e[199]++;
        auto target=d;
        F expected=x;
        bool match=predicted==actual && !bad;
        if(match)expected=target.step(pos+actual,e,x);
        assert(a.consume(pos+actual,425+(bad==3),e,x)==match);
        assert(!a.consume(pos+actual,425,e,x));
        assert(x==expected && d.keys==target.keys && d.values==target.values);
        checks++;
    }
    printf("%u rollback and reuse checks passed\n",checks);
}
