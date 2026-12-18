extern int q4_window(native_qwen4_cold *,native_qwen4_cold *,unsigned,int,unsigned char *,size_t *);
int q4_move_window(native_qwen4_stage *s,native_qwen4_stage *v,unsigned layer,int finish){
    if(!s || !v || s->pending || v->pending || (s->borrowed!=NULL)!=finish)return 0;
    id<MTLBuffer> original=(__bridge id<MTLBuffer>)s->buffer;
    if(!q4_window(s->store,v->store,layer,finish,original.contents,s->window))return 0;
    s->borrowed=finish?NULL:v->buffer;
    s->base=finish?(uintptr_t)original.contents:v->base;
    s->length=finish?original.length:v->length;
    return 1;
}
int q4_window_layout(native_qwen4_stage *s,native_qwen4_route_layout *l){
    if(!s->borrowed)return 1;
    if(s->length!=s->window[2] || s->window[1]>s->length)return 0;
    l->base=s->window[0];l->limit=s->window[1];
    l->stride=(l->limit-l->base)/64;
    l->slab_bytes=s->length;
    return 1;
}
