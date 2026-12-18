#include "anchor_pick.h"
typedef void (*AnchorFn)(void *,unsigned,unsigned,unsigned,unsigned,const uint16_t *);
static _Thread_local AnchorFn anchor_fn;
static _Thread_local void *anchor_ctx;
void set_anchor_hook(AnchorFn fn,void *ctx){anchor_fn=fn;anchor_ctx=ctx;}
extern const uint32_t *anchor_ids(native_qwen4_vocab *);

// Score only a completed prefix. The remaining Metal command writes
// disjoint rows, then reads the entire vector for the usual target pick.
static int anchor_fence(native_qwen4_decode *s,id<MTLCommandBuffer> mixer,
        id<MTLCommandBuffer> first,id<MTLCommandBuffer> rest,void **hidden,
        void **packed,const uint32_t *ids,unsigned n){
    if(!anchor_fn)return repair_split(s,mixer,rest,hidden,n);
    if(!repair_fn || mixer==first || first==rest || mixer==rest ||
       mixer.commandQueue!=first.commandQueue || first.commandQueue!=rest.commandQueue)return 0;
    const uint16_t *rows[4];
    const float *scores[4];
    const uint32_t *tokens=anchor_ids(s->b.tail->vocab);
    if(!tokens || n<3 || n>4)return 0;
    for(unsigned i=0;i<n;i++){
        id<MTLBuffer> h=(__bridge id<MTLBuffer>)hidden[i];
        id<MTLBuffer> p=(__bridge id<MTLBuffer>)packed[i];
        if(h.storageMode!=MTLStorageModeShared || p.storageMode!=MTLStorageModeShared ||
           h.length<16384 || p.length<248320*4 || !h.contents || !p.contents)return 0;
        rows[i]=h.contents;scores[i]=p.contents;
    }
    [mixer commit];[first commit];[rest commit];
    [mixer waitUntilCompleted];
    int ok=mixer.status==MTLCommandBufferStatusCompleted;
    uint64_t a=q4_clock();
    if(ok)repair_fn(repair_context,s->position,n,rows);
    uint64_t b=q4_clock();
    [first waitUntilCompleted];
    ok=ok && first.status==MTLCommandBufferStatusCompleted;
    uint64_t c=q4_clock();
    if(ok)for(unsigned i=0;i<n;i++){
        unsigned token=anchor_pick(scores[i],tokens,65569);
        if(token==UINT32_MAX)break;
        if(i+1==n || token!=ids[i+1]){
            anchor_fn(anchor_ctx,s->position,n,i+1,token,rows[i]);
            break;
        }
    }
    uint64_t d=q4_clock();
    int pending=rest.status!=MTLCommandBufferStatusCompleted;
    [rest waitUntilCompleted];
    uint64_t e=q4_clock();
    fprintf(stderr,"anchor_span %u %u %d %llu %llu %llu %llu %.9f %.9f\n",
            s->position,n,pending,b-a,c-b,d-c,e-d,first.GPUEndTime-first.GPUStartTime,rest.GPUEndTime-rest.GPUStartTime);
    return ok && rest.status==MTLCommandBufferStatusCompleted;
}
