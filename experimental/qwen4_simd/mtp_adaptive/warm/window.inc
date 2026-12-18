// The prompt is the only writer. Change the view only between fenced
// layers. Only 32-slot banks need scratch in still-empty future banks.
int q4_window(native_qwen4_cold *w,native_qwen4_cold *v,unsigned l,int finish,
              unsigned char *original,size_t bounds[3]){
    if(!w || !v || w==v || l>=40 || w->slots!=64 || w->owns_slab ||
       w->layered || (v->slots!=1280 && v->slots!=2560) || v->profile.offset || !original)return 0;
    pthread_mutex_lock(&w->mutex);
    pthread_mutex_lock(&v->mutex);
    int ok=0;
    const unsigned slots=v->slots/40;
    size_t base=v->banks[l],end=v->banks[l+1],size=v->banks[40];
    if(w->active || v->active || w->pending || v->pending || w->error ||
       w->records!=v->records || end<=base || end>size || (end-base)%slots ||
       (slots==32 && end-base>size-end) || v->error || !v->slab)goto out;
    size_t stride=(end-base)/slots;
    if(stride%4096 || stride>w->stride)goto out;
    for(unsigned i=l*slots;i<v->slots && v->cache[i].offset<base+64*stride;i++)
        if(v->cache[i].valid || v->cache[i].pinned)goto out;
    for(unsigned i=0;i<slots;i++){
        const cold_slot *s=&w->cache[i],*d=&v->cache[l*slots+i];
        if(d->offset!=base+i*stride || d->capacity!=stride)goto out;
        if(finish && (s->offset!=d->offset || s->capacity!=stride ||
           (s->valid && (s->key>=v->records || v->index[s->key].file%40!=l ||
            v->index[s->key].bytes>stride))))goto out;
    }
    if(finish){
        if(w->slab!=v->slab)goto out;
        for(unsigned i=0;i<slots;i++){
            cold_slot *s=&w->cache[i],*d=&v->cache[l*slots+i];
            if(s->valid){
                *d=*s;
                d->pinned=0;
                if(d->age>v->age)v->age=d->age;
            }
        }
    }else if(w->slab!=original)goto out;
    w->slab=finish?original:v->slab;
    for(unsigned i=0;i<64;i++){
        size_t width=finish?w->stride:stride;
        w->cache[i]=(cold_slot){.offset=(finish?0:base)+i*width,.capacity=width};
    }
    bounds[0]=base;bounds[1]=base+64*stride;bounds[2]=size;
    ok=1;
out:
    pthread_mutex_unlock(&v->mutex);
    pthread_mutex_unlock(&w->mutex);
    return ok;
}
