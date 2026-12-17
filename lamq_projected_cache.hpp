#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

// One instance per request and predictor. The embedding lookup and
// projection are independent of position, hidden state and KV history.
namespace lamq {
template<std::size_t Width, std::size_t Limit>
class ProjectedCache {
    static_assert(Width>0 && Limit>0);
    using F=std::vector<float>;
    using Row=std::array<uint16_t,Width>;
    std::map<uint32_t,Row> rows;
public:
    static constexpr std::size_t limit=Limit;
    template<class Compute>
    bool get(uint32_t token,F& out,Compute compute,bool enabled) {
        if(enabled){
            auto it=rows.find(token);
            if(it!=rows.end()){
                out.resize(it->second.size());
                for(std::size_t j=0;j<out.size();j++){
                    uint32_t u=uint32_t(it->second[j])<<16;
                    std::memcpy(&out[j],&u,sizeof u);
                }
                return true;
            }
        }
        out=compute();
        if(out.size()!=Width)return false;
        if(enabled && rows.size()<limit){
            Row row;
            for(std::size_t j=0;j<out.size();j++){
                uint32_t u;
                std::memcpy(&u,&out[j],sizeof u);
                // Never silently round if a future projection returns FP32.
                if(u&65535u)return false;
                row[j]=uint16_t(u>>16);
            }
            rows.emplace(token,row);
        }
        return false;
    }
    std::size_t bytes()const{return rows.size()*sizeof(Row);}
};
} // namespace lamq
