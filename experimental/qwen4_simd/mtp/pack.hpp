#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <json-c/json.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace mtp {
using F=std::vector<float>;
using S=std::string;
inline float unpack(uint16_t v){
    uint32_t u=uint32_t(v)<<16;
    float x; std::memcpy(&x,&u,4);
    return x;
}
inline float bf(float x){
    uint32_t u; std::memcpy(&u,&x,4);
    return unpack((u+0x7fffu+((u>>16)&1))>>16);
}
inline float halfround(float v) { return float((__fp16)v); }

struct File {
    const unsigned char *p;
    size_t n;
    json_object *header;
    size_t offset;
    File(const S &name,size_t length,const S &sha,size_t count):n(length){
        int fd=open(name.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        struct stat st{};
        assert(fd>=0 && !fstat(fd,&st) && S_ISREG(st.st_mode) && size_t(st.st_size)==n);
        p=(const unsigned char *)mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        assert(p!=MAP_FAILED && n<=UINT32_MAX);
        unsigned char digest[32];
        CC_SHA256(p,CC_LONG(n),digest);
        char hex[65]={};
        for(unsigned j=0;j<32;j++) snprintf(hex+2*j,3,"%02x",digest[j]);
        assert(sha==hex);
        uint64_t bytes;
        std::memcpy(&bytes,p,8);
        assert(bytes<=n-8 && bytes<=65536 && bytes%8==0);
        offset=bytes+8;
        header=json_tokener_parse(S((const char*)p+8,bytes).c_str());
        assert(header && size_t(json_object_object_length(header))==count);
    }
    File(const File&)=delete;
    ~File(){json_object_put(header); munmap((void*)p,n);}
    template<typename T>
    const T* get(const S &key,const S &dtype,std::initializer_list<int> shape)const{
        auto obj=json_object_object_get(header,key.c_str());
        assert(obj && dtype==json_object_get_string(json_object_object_get(obj,"dtype")));
        auto arr=json_object_object_get(obj,"shape"),off=json_object_object_get(obj,"data_offsets");
        assert(json_object_array_length(arr)==shape.size() && json_object_array_length(off)==2);
        size_t i=0,bytes=sizeof(T);
        for(int d:shape){
            assert(d>0 && d==json_object_get_int(json_object_array_get_idx(arr,i++)));
            bytes*=d;
        }
        size_t a=json_object_get_uint64(json_object_array_get_idx(off,0));
        size_t b=json_object_get_uint64(json_object_array_get_idx(off,1));
        assert(b<=n-offset && b>=a && b-a==bytes && a%alignof(T)==0);
        return reinterpret_cast<const T*>(p+offset+a);
    }
};

struct Pack {
    File dense,lut,steer;
    explicit Pack(const S &root):
        dense(root+"/layer_00_packed.safetensors",340378096,"0470f9ecc3919cdf497f8d7cc7ba1826156dfcbe5c0fabba311bcaf6be07402f",39),
        lut(root+"/luts.safetensors",17544,"30cf7a89e1ac2c15c87ceae5cdc54e39fb43dfe1e3d65416805b5b78241e0772",2),
        steer(root+"/steering.safetensors",33238744,"140664bf7611026b71f8c4bde7ebbba1434bc77f3f63f7c9b60eaa6bada3101b",20){}
    F norm(const S &name,int n,bool packed=true)const{
        F out(n);
        if(packed){
            auto p=steer.get<__fp16>("mtp."+name+".weight","F16",{n});
            for(int i=0;i<n;i++) out[i]=1+float(p[i]);
        } else {
            auto p=steer.get<uint16_t>("mtp."+name+".weight","BF16",{n});
            for(int i=0;i<n;i++) out[i]=1+unpack(p[i]);
        }
        return out;
    }
};
}
