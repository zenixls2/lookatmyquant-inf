// Offline compiler for an arbitrary number of layers and archive records.
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
using namespace std;

static void require(bool ok) { if(!ok)throw runtime_error("invalid, incomplete or incompatible trace/budget"); }
static uint64_t number(const string &s){
    uint64_t n=0;
    auto r=from_chars(s.data(),s.data()+s.size(),n);
    require(r.ec==errc() && r.ptr==s.data()+s.size());
    return n;
}
int main(int argc,char **argv)try{
    if(argc<3)throw runtime_error("usage: plan EXTRA_BYTES TRACE [TRACE ...] > model.pins");
    uint64_t left=number(argv[1]);
    string identity;
    uint32_t layers=0,keys=0,reserve=0;
    vector<uint32_t> layer,bytes,stride;
    vector<uint64_t> batches,seen;
    uint64_t seq=0;
    for(int a=2;a<argc;a++){
        ifstream f(argv[a]);
        string magic,id;
        uint32_t l,k,r;
        require(bool(f>>magic>>id>>l>>k>>r) && magic=="LAMQ-ROUTES-1" && id.size()==64 &&
            id.find_first_not_of("0123456789abcdef")==string::npos && l && l<=65536 && k && k<=16777216 && r && r<=k);
        if(a==2){
            identity=id;layers=l;keys=k;reserve=r;
            layer.resize(k);bytes.resize(k);stride.resize(l);batches.resize(k);seen.resize(k);
        }
        require(id==identity && layers==l && keys==k && reserve==r);
        for(uint32_t i=0;i<k;i++){
            uint32_t b,s,t;
            require(bool(f>>t>>b>>s) && t<l && b && b<=s);
            if(a==2){layer[i]=t;bytes[i]=b;}
            require(layer[i]==t && bytes[i]==b && (!stride[t] || stride[t]==s));
            stride[t]=s;
        }
        for(auto s:stride)require(s>0);
        uint64_t start=seq;
        for(;;){
            string token;
            require(bool(f>>token));
            if(token=="END")break;
            auto n=number(token);
            require(n && n<=reserve);
            ++seq;
            uint32_t t=0;
            for(unsigned j=0;j<n;j++){
                uint32_t key;
                require(bool(f>>key) && key<k);
                if(!j)t=layer[key];
                require(t==layer[key]);
                if(seen[key]!=seq){seen[key]=seq;batches[key]++;}
            }
        }
        string trailing;
        require(seq>start && !(f>>trailing) && f.eof());
    }
    // Score repeated batch uses per reserved byte. Within-batch duplicates
    // already share a slot and therefore never earn extra credit.
    vector<uint32_t> order,pins;
    for(uint32_t i=0;i<keys;i++)if(batches[i]>1)order.push_back(i);
    auto value=[&](uint32_t i){return (long double)(batches[i]-1)*bytes[i]/stride[layer[i]];};
    stable_sort(order.begin(),order.end(),[&](auto i,auto j){return value(i)>value(j);});
    for(auto i:order)if(stride[layer[i]]<=left){pins.push_back(i);left-=stride[layer[i]];}
    cout<<"LAMQ-PINS-1 "<<identity<<" "<<layers<<" "<<keys<<" "<<reserve<<" "<<pins.size()<<"\n";
    for(auto i:pins)cout<<i<<"\n";
    cout.flush();require(bool(cout));
    return 0;
}catch(const exception &e){cerr<<e.what()<<"\n";return 1;}
