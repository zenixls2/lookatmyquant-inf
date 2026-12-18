// Finish the preceding MoE and consume the shared hidden buffer before
// the next row writes it. Only the resulting, private x rows leave here.
extern int q4_ple_record(void *,unsigned,unsigned);
extern int q4_residual_block(int,void *,void *,unsigned,void *,void *,void *,void *);
static int ple_rows(const native_qwen4_decode_bindings *d,void *cmd,
        unsigned pos,const uint32_t *tokens,unsigned n,q4_group *w){
    native_qwen4_prefix p=*d->prefix;
    native_qwen4_attn_block *b=p.layers[1].context;
    if (!b || b->layer!=1 || !b->linear || !b->ple || b->ple_context!=d->ple ||
        n<2 || n>4 || !((n==2 && w->use3==2) || (n==3 && w->use3) ||
                        (n==4 && w->prompt_hc))) return 0;
    for(unsigned i=0;i<n;i++){
        p.position=pos+i;
        p.token=tokens[i];
        p.hyper=w->hyper[i];
        p.inj=w->inj[i];
        p.moe_output=w->moe[i];
        if(p.token>=NATIVE_QWEN4_EMBED_VOCAB ||
           !d->begin(d->ple,p.position,p.token) ||
           !native_qwen4_prefix_final(&p,cmd) ||
           !b->ple(b->ple_context,cmd,p.position,p.hidden) ||
           !q4_residual_block(0,&b->attn,cmd,1,p.hidden,w->x[i],p.hyper,p.inj) ||
           !q4_ple_record(d->ple,p.position,i)) return 0;
    }
    return 1;
}
