// Generate a fixed, auditable set of token IDs from the checkpoint's
// original BPE merge list. No prompt or response is used during selection.
#include <json-c/json.h>
#include <vector>
#include <cstring>
#include <stdint.h>
#include <cstdio>
#include <string>
#include <stdexcept>
#include <memory>

static void check(bool b) { if(!b) throw std::runtime_error("invalid pinned tokenizer"); }
static json_object *field(json_object *parent,const char *name,json_type kind){
    json_object *v=nullptr;
    check(json_object_object_get_ex(parent,name,&v) && json_object_is_type(v,kind));
    return v;
}
int main(int argc,char **argv) try {
    if(argc!=2) return 2;
    std::unique_ptr<json_object,decltype(&json_object_put)> root(json_object_from_file(argv[1]),json_object_put);
    check(root!=nullptr);
    auto model=field(root.get(),"model",json_type_object);
    check(!strcmp(json_object_get_string(field(model,"type",json_type_string)),"BPE"));
    auto items=field(root.get(),"added_tokens",json_type_array);
    auto merges=field(model,"merges",json_type_array);
    auto vocab=field(model,"vocab",json_type_object);
    constexpr unsigned V=248320, Limit=98304;
    std::vector<bool> merged(V),chosen(V),seen(V);
    std::vector<unsigned> rank;
    std::vector<size_t> bytes(V);
    unsigned used=0;
    auto mark=[&](unsigned id){
        check(id<V);
        if(!chosen[id] && used<Limit){ chosen[id]=true; ++used; }
    };
    json_object_object_foreach(vocab,key,val){
        unsigned id=json_object_get_int(val);
        check(id<V && !seen[id]);
        seen[id]=true;
        bytes[id]=strlen(key);
    }
    for(size_t i=0;i<json_object_array_length(items);++i){
        auto token=json_object_array_get_idx(items,i);
        mark(json_object_get_int(field(token,"id",json_type_int)));
    }
    check(used==33);
    for(size_t i=0;i<json_object_array_length(merges);++i){
        auto item=json_object_array_get_idx(merges,i);
        check(json_object_is_type(item,json_type_string));
        std::string pair=json_object_get_string(item);
        auto cut=pair.find(' ');
        check(cut!=std::string::npos);
        pair.erase(cut,1);
        json_object *entry;
        if(!json_object_object_get_ex(vocab,pair.c_str(),&entry)) continue;
        unsigned id=json_object_get_int(entry);
        check(id<V);
        if(!merged[id]) rank.push_back(id);
        merged[id]=true;
    }
    for(unsigned i=0;i<V;++i) if(seen[i] && !merged[i] && bytes[i]<=4) mark(i);
    for(auto id:rank) mark(id);
    check(used==Limit);
    puts("static const uint32_t q4_eligible[7760]={");
    for(unsigned i=0;i<V;i+=32) {
        uint32_t w=0;
        for(unsigned j=0;j<32;j++) if(chosen[i+j]) w|=1u<<j;
        printf("0x%08xu,%c",w,(i&255)==224?'\n':' ');
    }
    puts("};");
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what()); return 1;
}
