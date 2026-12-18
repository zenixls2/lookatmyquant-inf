using RepairFn=void(*)(void *,unsigned,unsigned,const uint16_t *const *);
struct Repair {
    mtp::Predictor *draft;
    F embeddings[4]={F(2048),F(2048),F(2048),F(2048)};
    F row=F(8192);
    unsigned expected=0,width=0;
    bool ready=false;
    explicit Repair(mtp::Predictor *p):draft(p){}
    static void prepare(void *ctx,unsigned pos,unsigned n,const uint16_t *const *hidden){
        auto &self=*static_cast<Repair *>(ctx);
        assert(!self.ready && pos==self.expected && n==self.width && n>=3 && n<=4);
        auto &d=*self.draft;
        assert(d.keys.size()==pos+n-2);
        d.truncate(pos);
        for(unsigned i=1;i<n;i++){
            for(unsigned j=0;j<8192;j++)self.row[j]=mtp::unpack(hidden[i-1][j]);
            d.step(pos+i,self.embeddings[i],self.row,false);
        }
        assert(d.keys.size()==pos+n-1);
        self.ready=true;
    }
};
static void check_history(const mtp::Predictor &d){
    assert(d.keys.size()==d.values.size());
    for(unsigned i=63;i<d.keys.size();i++){
        unsigned char sum[64];
        assert(d.keys[i].size()==512 && d.values[i].size()==512);
        CC_SHA256(d.keys[i].data(),512*sizeof(float),sum);
        CC_SHA256(d.values[i].data(),512*sizeof(float),sum+32);
        char text[129];
        for(unsigned j=0;j<64;j++)snprintf(text+2*j,3,"%02x",sum[j]);
        fprintf(stderr,"repair_kv %u %s\n",i,text);
    }
}
