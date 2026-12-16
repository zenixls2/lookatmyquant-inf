int q4_ple_open(native_qwen4_ple_conv *s,void *cmd,uint32_t pos,q4_undo *u) {
    if (!cmd || s->batch || s->pending || s->position!=pos || !s->history.contents ||
        s->history.length!=NATIVE_QWEN4_PLE_CONV_BYTES) return 0;
    q4_snapshot(u,s->history.contents,pos);
    s->batch=(__bridge id<MTLCommandBuffer>)cmd;
    return 1;
}
int q4_ple_resolve(native_qwen4_ple_conv *s,uint32_t pos,unsigned keep,const q4_undo *u) {
    if (!s->batch || s->batch.status!=MTLCommandBufferStatusCompleted ||
        s->pending!=3 || pos!=s->position+keep ||
        !q4_rollback(u,s->history.contents,s->position,keep)) return 0;
    s->position=pos;
    s->pending=0;
    s->batch=nil;
    return 1;
}
