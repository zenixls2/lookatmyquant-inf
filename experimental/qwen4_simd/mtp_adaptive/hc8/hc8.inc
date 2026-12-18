static int mat8(native_qwen4_hc_block *b,void *cmd,int up,q4_group *g,q4_group *tail){
    native_qwen4_hc_project_weights *w=b->project_context;
    Matrix *a=up?&w->up:&w->down;
    unsigned cfg[]={up?256u:8192u,a->fmt};
    const unsigned rows=up?8192:256;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)cmd;
    id<MTLBuffer> rot[8],out[8];
    for(unsigned i=0;i<8;i++){
        rot[i]=(__bridge id<MTLBuffer>)g->hc_rot[i];
        out[i]=(__bridge id<MTLBuffer>)(up?g->hc_up[i]:g->hc_down[i]);
        if(!valid(rot[i],cb.device,cfg[0]*2) || !valid(out[i],cb.device,rows))return 0;
    }
    if(!w->pipes.oct || !hc_spin4(b->mix,cmd,g,(__bridge void *)a->signs,cfg[0],cfg[1]) ||
       !hc_spin4(b->mix,cmd,tail,(__bridge void *)a->signs,cfg[0],cfg[1]))return 0;
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if(!e)return 0;
    [e setComputePipelineState:w->pipes.oct];
    [e setBuffer:a->codes offset:0 atIndex:0];
    [e setBuffer:a->scales offset:0 atIndex:1];
    [e setBuffer:a->table offset:0 atIndex:2];
    [e setBuffer:a->post offset:0 atIndex:3];
    [e setBytes:cfg length:sizeof cfg atIndex:4];
    for(unsigned i=0;i<8;i++){
        [e setBuffer:rot[i] offset:0 atIndex:5+i];
        [e setBuffer:out[i] offset:0 atIndex:13+i];
    }
    [e dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];
    return 1;
}
static int oct_mix(native_qwen4_hc_block *b,void *cmd,int mlp,q4_group *g){
    q4_group tail=*g;
    for(unsigned j=0;j<4;j++){
        tail.hyper[j]=g->hyper[j+4]; tail.inj[j]=g->inj[j+4];
        tail.moe[j]=g->moe[j+4]; tail.aux[j]=g->aux[j+4];
        tail.x[j]=g->x[j+4]; tail.result[j]=g->result[j+4];
        tail.hc_norm[j]=g->hc_norm[j+4]; tail.hc_down[j]=g->hc_down[j+4];
        tail.hc_up[j]=g->hc_up[j+4]; tail.hc_rot[j]=g->hc_rot[j+4];
    }
    if(!hc_edges4(b,cmd,g,mlp,0) || !hc_edges4(b,cmd,&tail,mlp,0))return 0;
    if(!mat8(b,cmd,0,g,&tail) || !mat8(b,cmd,1,g,&tail))return 0;
    ++g->hc_octets;
    if(!hc_edges4(b,cmd,g,mlp,1) || !hc_edges4(b,cmd,&tail,mlp,1))return 0;
    g->tiles4+=2;
    return 1;
}
