// Use the same calling-thread hook and single-owner lifetime as Build 104.
typedef void (*RepairFn)(void *,unsigned,unsigned,const uint16_t *const *);
static _Thread_local RepairFn repair_fn;
static _Thread_local void *repair_context;
void set_repair_hook(RepairFn fn,void *ctx){
    repair_fn=fn;
    repair_context=ctx;
}

static int repair_split(native_qwen4_decode *s,id<MTLCommandBuffer> mixer,
                        id<MTLCommandBuffer> head,void **hidden,unsigned width){
    if(!repair_fn)return mixer==head && bulk_fence(head);
    if(mixer==head || mixer.commandQueue!=head.commandQueue || width<3 || width>4)return 0;
    const uint16_t *rows[3];
    for(unsigned i=0;i+1<width;i++){
        id<MTLBuffer> h=(__bridge id<MTLBuffer>)hidden[i];
        if(!h.contents || h.length<16384 || h.storageMode!=MTLStorageModeShared)return 0;
        rows[i]=h.contents;
    }
    // The head consumes tracked mixed buffers. Neither CPU nor head
    // writes the final hidden rows until both commands have drained.
    [mixer commit];
    [head commit];
    [mixer waitUntilCompleted];
    int ok=mixer.status==MTLCommandBufferStatusCompleted;
    uint64_t start=q4_clock();
    if(ok)repair_fn(repair_context,s->position,width,rows);
    uint64_t end=q4_clock();
    int pending=head.status!=MTLCommandBufferStatusCompleted;
    [head waitUntilCompleted];
    uint64_t done=q4_clock();
    fprintf(stderr,"repair_event %u %u %d %llu %llu\n",s->position,width,pending,end-start,done-end);
    fprintf(stderr,"repair_span %u %.9f %.9f %.9f %.9f\n",s->position,
        mixer.GPUStartTime,mixer.GPUEndTime,head.GPUStartTime,head.GPUEndTime);
    return ok && head.status==MTLCommandBufferStatusCompleted;
}
