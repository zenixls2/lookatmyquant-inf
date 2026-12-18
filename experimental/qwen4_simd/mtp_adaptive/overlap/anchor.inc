// One speculative CPU step. A provisional winner never changes the
// committed cache. Validate all inputs on the first attempt of the next round.
struct Anchor {
    mtp::Predictor *draft;
    Model *model;
    int (*embed)(Model *,uint32_t,float *);
    F embedding=F(2048),hidden=F(8192),next,key,value;
    unsigned start=0,token=0;
    bool ready=false;
    Anchor(mtp::Predictor *p,Model *m,int (*fn)(Model *,uint32_t,float *)):draft(p),model(m),embed(fn){}
    static void predict(void *ptr,unsigned pos,unsigned n,unsigned keep,unsigned id,const uint16_t *row){
        auto &a=*static_cast<Anchor *>(ptr);
        auto &d=*a.draft;
        assert(!a.ready && keep && keep<=n && n<=4 && d.keys.size()==pos+n-1);
        a.start=pos+keep;a.token=id;
        if(a.start>=190 || !a.embed(a.model,id,a.embedding.data()))return;
        for(unsigned j=0;j<8192;j++)a.hidden[j]=mtp::unpack(row[j]);
        // Temporarily hide later repaired rows. Restore them before returning
        // even when the final verifier chooses a longer prefix.
        F k[3],v[3];
        unsigned base=a.start-1;
        for(unsigned i=0;i<n-keep;i++){
            k[i]=std::move(d.keys[base+i]);
            v[i]=std::move(d.values[base+i]);
        }
        d.truncate(base);
        a.next=d.step(a.start,a.embedding,a.hidden);
        a.key=std::move(d.keys.back());a.value=std::move(d.values.back());
        d.truncate(base);
        for(unsigned i=0;i<n-keep;i++){
            d.keys.emplace_back(std::move(k[i]));
            d.values.emplace_back(std::move(v[i]));
        }
        a.ready=true;
    }
    bool consume(unsigned pos,unsigned id,const F &emb,F &x){
        if(!ready)return false;
        ready=false;
        bool ok=pos==start && token==id && !memcmp(emb.data(),embedding.data(),2048*sizeof(float))
            && !memcmp(x.data(),hidden.data(),8192*sizeof(float));
        fprintf(stderr,"anchor_reuse %u %u %u %u %d\n",pos,id,start,token,ok);
        if(!ok)return false;
        assert(draft->keys.size()==pos-1 && draft->values.size()==pos-1);
        x=std::move(next);
        draft->keys.emplace_back(std::move(key));
        draft->values.emplace_back(std::move(value));
        return true;
    }
};
