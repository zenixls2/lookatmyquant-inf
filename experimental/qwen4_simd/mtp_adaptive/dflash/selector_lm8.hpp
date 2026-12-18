#pragma once
#include <array>
#include <vector>

// Decode only the 7 predecessor and 112 successor rows used per block.
// Keep butterfly order identical to the independent LM8 inverse.
struct Codebook {
    std::array<float,256> sign;
    std::vector<float> scale;
    std::vector<uint8_t> codes;

    void load(FILE *f,unsigned count){
        scale.resize(count);
        codes.resize(size_t(count)*256);
        check(fread(sign.data(),4,256,f)==256);
        check(fread(scale.data(),4,count,f)==count);
        check(fread(codes.data(),1,codes.size(),f)==codes.size());
    }
    template<unsigned N>
    static inline void butterfly(float *x){
        for(unsigned i=0;i<256;i+=2*N){
            #pragma clang loop unroll(full)
            for(unsigned j=0;j<N;j++){
                float a=x[i+j],b=x[i+j+N];
                x[i+j]=a+b;x[i+j+N]=a-b;
            }
        }
        if constexpr(N<128)butterfly<N*2>(x);
    }
    void decode(unsigned id,const float *lut,float *out) const {
        check(id<scale.size());
        auto row=codes.data()+256*id;
        float s=scale[id];
        for(unsigned j=0;j<256;j++)out[j]=lut[row[j]]*s;
        butterfly<1>(out);
        for(unsigned j=0;j<256;j++)out[j]*=sign[j];
    }
};
