extern int ple_prepare_row(native_qwen4_ple_project *,void *,void *,void *);
extern int ple_tile_rows(native_qwen4_ple_project *,void *,unsigned,void **,void **,void **);

// Reconstruct the proposed sequence from a private history. The real
// transaction verifies all 16 IDs before consuming any precomputed row.
int ple_stage(void *ctx,void *cmd,unsigned pos,const uint32_t *tokens,unsigned n,
              void **rot,void **key,void **val,int early) {
    native_qwen4_ple_runtime *s=ctx;
    if (!s || s->ready || s->invalid || s->encoded || s->history.pending ||
        s->history.position!=pos || n<2 || n>8 || n==5) return 0;
    native_qwen4_ple_ids local=s->history;
    void *emb=(__bridge void *)s->emb;
    for(unsigned i=0;i<n;i++) {
        if(!native_qwen4_ple_ids_next(&local,pos+i,tokens[i],s->plan[i]) ||
           !native_qwen4_ple_ids_finish(&local,pos+i,1) ||
           !native_qwen4_ple_lookup_encode(s->lookup,cmd,s->plan[i],emb) ||
           !ple_prepare_row(s->project,cmd,emb,rot[i])) return 0;
        s->projected_key[i]=key[i]; s->projected_value[i]=val[i];
    }
    for(unsigned i=0;i<n;i+=4)
        if(!ple_tile_rows(s->project,cmd,n-i<4?n-i:4,rot+i,key+i,val+i))return 0;
    s->ready=n;
    s->consumed=0;
    s->projected_pos=pos;
    fprintf(stderr,"ple_stage %u %u %d\n",pos,n,early);
    return 1;
}
