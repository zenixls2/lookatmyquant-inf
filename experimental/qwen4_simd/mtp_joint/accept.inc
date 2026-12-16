extern int q4_tail_mix(const native_qwen4_tail *,native_qwen4_prefix *,void *);
extern int q4_joint_head(native_qwen4_head *,void *,void *const [3],void *const [3],void *const [3],unsigned);

// Compute all three rows but publish only the longest matching prefix.
// KV and PLE use the same commit boundary as the sequential verifier.
static unsigned q4_accept_joint(native_qwen4_decode *s,const bulk_carry *rows,const uint32_t *ids) {
    const native_qwen4_decode_bindings *b=&s->b;
    if (!s->wide || !s->picks || !rows || !ids || b->tail->head!=native_qwen4_head_encode) return 0;
    uint64_t start=q4_clock();
    id<MTLCommandQueue> q=(__bridge id<MTLCommandQueue>)b->queue;
    id<MTLCommandBuffer> cmd=[q commandBuffer];
    void *cb=(__bridge void *)cmd;
    int reuse=s->head_pool!=nil;
    if (!reuse) s->head_pool=[NSMutableArray array];
    NSUInteger cursor=0;
    const size_t bytes=4*NATIVE_QWEN4_VOCAB_SIZE;
    void *rot[3],*mixed[3],*packed[3],*hidden[3],*tokens[3],*logits[3];
    #define TAKE_HEAD(ptr,len) do { if (!((ptr)=q4_take(s->head_pool,q.device,(len),&cursor,reuse))) return 0; } while (0)
    for (unsigned i=0;i<3;i++) {
        native_qwen4_prefix p=*b->prefix;
        native_qwen4_tail t=*b->tail;
        p.position=s->position+i;
        p.hyper=rows[i].hyper; p.inj=rows[i].inj; p.moe_output=rows[i].out;
        TAKE_HEAD(rot[i],11*4096);
        if (i) {
            TAKE_HEAD(p.hidden,16384);
            TAKE_HEAD(t.mixed,4096);
            TAKE_HEAD(t.packed,bytes);
            TAKE_HEAD(t.logits,bytes);
            TAKE_HEAD(t.token,4);
        }
        mixed[i]=t.mixed; hidden[i]=p.hidden; packed[i]=t.packed;
        tokens[i]=t.token; logits[i]=t.logits;
        if (!q4_tail_mix(&t,&p,cb)) return 0;
    }
    #undef TAKE_HEAD
    if (s->head_pool.count!=13 || (reuse && cursor!=13)) return 0;
    if (!q4_joint_head(b->tail->context,cb,mixed,rot,packed,s->head_rows)) return 0;
    for (unsigned i=0;i<3;i++)
        if (!native_qwen4_vocab_encode(b->tail->vocab,cb,packed[i],logits[i],tokens[i])) return 0;
    if (!bulk_fence(cmd)) return 0;
    unsigned keep=0;
    for (unsigned i=0;i<3;i++) {
        id<MTLBuffer> pick=(__bridge id<MTLBuffer>)tokens[i];
        id<MTLBuffer> probs=(__bridge id<MTLBuffer>)logits[i];
        id<MTLBuffer> h=(__bridge id<MTLBuffer>)hidden[i];
        if (!pick.contents || !probs.contents || !h.contents || h.length<16384) return 0;
        uint32_t token;
        memcpy(&token,pick.contents,4);
        if (token>=NATIVE_QWEN4_VOCAB_SIZE) return 0;
        s->picks[i]=token;
        if (s->scores) memcpy(s->scores+i*NATIVE_QWEN4_VOCAB_SIZE,probs.contents,bytes);
        memcpy(s->wide+8192*i,h.contents,16384);
        keep=i+1;
        if (keep==3 || token!=ids[keep]) break;
    }
    // Leave the externally readable model state at the committed row.
    if (keep>1) {
        id<MTLBuffer> dst=(__bridge id<MTLBuffer>)logits[0];
        id<MTLBuffer> src=(__bridge id<MTLBuffer>)logits[keep-1];
        memcpy(dst.contents,src.contents,bytes);
        memcpy(((__bridge id<MTLBuffer>)hidden[0]).contents,s->wide+8192*(keep-1),16384);
        memcpy(((__bridge id<MTLBuffer>)tokens[0]).contents,&s->picks[keep-1],4);
    }
    fprintf(stderr,"q4joint %u %u %u %d %llu %.9f\n",s->position,s->head_rows,keep,reuse,
            q4_clock()-start,cmd.GPUEndTime-cmd.GPUStartTime);
    return keep;
}
