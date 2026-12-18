// The route planner and its consumers share this byte layout. Packet buffers
// are aligned for constant-buffer bindings on Apple silicon.
typedef struct { uint32_t format,code,scale; } ResidentBinding;
typedef struct { ResidentBinding gu,dn; uint64_t gu_out,dn_in,dn_out; } ResidentEntry;
typedef struct {
    uint32_t gate_dispatch[3],down_dispatch[3],invalid,count,pad[56];
    q4_packet gate[32],down[32];
    uint64_t mid[4][16],signs[4][8];
} ResidentRoutes;
_Static_assert(sizeof(ResidentEntry)==48 && sizeof(q4_packet)==28 &&
               offsetof(ResidentRoutes,gate)==256 && offsetof(ResidentRoutes,down)==1152 &&
               offsetof(ResidentRoutes,mid)==2048 && offsetof(ResidentRoutes,signs)==2560 &&
               sizeof(ResidentRoutes)==2816,"resident Metal ABI");

extern id<MTLComputePipelineState> q4_resident_pairs(native_qwen4_project *);
extern id<MTLComputePipelineState> q4_resident_rotation(native_qwen4_rotate *,int);

static int resident_init(native_qwen4_decode *s,unsigned layer,const native_qwen4_index *index,id<MTLDevice> dev) {
    if(s->resident_slab[layer])return 1;
    uint64_t start=q4_clock();
    const native_qwen4_archive *a=native_qwen4_index_archive(index);
    uint32_t gu,dn;
    if(!a || a->count!=10240 || !native_qwen4_index_rotation_masks(index,layer,&gu,&dn))return 0;
    // Build the mapping afresh for this archive. Cold and gathered hot
    // records may be discontiguous and use different quantization formats.
    native_qwen4_cold_record records[256];
    uint32_t keys[256];
    size_t stride=0;
    for(unsigned i=0;i<256;i++){
        native_qwen4_expert e;
        if(!native_qwen4_index_lookup(index,layer,i,&e) || e.key>=a->count)return 0;
        records[i]=a->records[e.key];keys[i]=i;
        size_t len=records[i].bytes;
        if(!len || len>1318912)return 0;
        if(len>stride)stride=len;
    }
    stride=(stride+4095)&~(size_t)4095;
    size_t bytes=256*stride;
    if(bytes>dev.maxBufferLength)return 0;
    MTLResourceOptions opts=MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked;
    id<MTLBuffer> slab=[dev newBufferWithLength:bytes options:opts];
    if(!slab.contents)return 0;
    native_qwen4_cold *reader=native_qwen4_cold_create_inplace(a->fds,a->files,records,256,
        slab.contents,bytes,4);
    if(!reader)return 0;
    native_qwen4_cold_view views[256];
    native_qwen4_cold_stats stats;
    int ok=native_qwen4_cold_submit(reader,keys,256) && native_qwen4_cold_wait(reader,views,256) &&
        native_qwen4_cold_get_stats(reader,&stats) && stats.misses==256;
    native_qwen4_stage_range offsets[256];
    if(ok)for(unsigned i=0;i<256;i++){
        uintptr_t off=(uintptr_t)views[i].data-(uintptr_t)slab.contents;
        if(off>bytes || views[i].bytes!=records[i].bytes || views[i].bytes>bytes-off){ok=0;break;}
        offsets[i]=(native_qwen4_stage_range){off,views[i].bytes};
    }
    native_qwen4_cold_destroy(reader);
    if(!ok)return 0;
    // The slab owns the bytes after the short-lived loader is destroyed.
    ResidentEntry table[256];
    for(unsigned i=0;i<256;i+=8){
        native_qwen4_route_layout layout;
        native_qwen4_stage_range ranges[8];
        native_qwen4_route_job jobs[8];
        uint8_t hot[8]={0};
        uint64_t go[8],di[8],dout[8];
        memcpy(ranges,offsets+i,sizeof(ranges));
        if(native_qwen4_route_keys(index,layer,keys+i,hot,8,1,&stats,&layout) ||
           layout.plan.unique!=8 || native_qwen4_route_bind(&layout,ranges,8,layout.plan.jobs,8,jobs) ||
           !native_qwen4_rotate_offsets(NATIVE_QWEN4_GU_OUT,jobs,8,gu,bytes,go,di) ||
           !native_qwen4_rotate_offsets(NATIVE_QWEN4_DN_OUT,jobs,8,dn,bytes,dout,NULL))return 0;
        for(unsigned j=0;j<8;j++){
            native_qwen4_binding x=jobs[j].gu,y=jobs[j].dn;
            if(jobs[j].scatter!=j || jobs[j].token ||
               2ull*(x.code_word+65536ull*(x.format_id-2))!=x.scale_half ||
               2ull*(y.code_word+32768ull*(y.format_id-2))!=y.scale_half)return 0;
            table[i+j]=(ResidentEntry){{x.format_id,x.code_word,x.scale_half},
                {y.format_id,y.code_word,y.scale_half},go[j],di[j],dout[j]};
        }
    }
    if(!s->resident_pipe){
        NSError *err=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:@RESIDENT_ROUTES_SOURCE options:nil error:&err];
        id<MTLFunction> fn=[lib newFunctionWithName:@"plan_resident"];
        id<MTLComputePipelineState> pipe=fn?[dev newComputePipelineStateWithFunction:fn error:&err]:nil;
        if(!pipe || pipe.threadExecutionWidth!=32 || pipe.maxTotalThreadsPerThreadgroup<32){
            NSLog(@"resident router unavailable %@",err);return 0;
        }
        s->resident_pipe=pipe;
    }
    id<MTLBuffer> map=[dev newBufferWithBytes:table length:sizeof(table) options:opts];
    id<MTLBuffer> routes=[dev newBufferWithLength:sizeof(ResidentRoutes) options:opts];
    if(!map || !routes.contents)return 0;
    s->resident_map[layer]=map;s->resident_routes[layer]=routes;s->resident_slab[layer]=slab;
    fprintf(stderr,"q4resident_init %zu %llu %llu\n",bytes,
        (unsigned long long)stats.read_bytes,(unsigned long long)(q4_clock()-start));
    return 1;
}

static int resident_projection(id<MTLCommandBuffer> cb,native_qwen4_decode *s,
        unsigned layer,native_qwen4_project *p,void *const *tables,bulk_row *rows,int down){
    id<MTLComputePipelineState> pipe=q4_resident_pairs(p);
    if(!pipe || pipe.device!=cb.device)return 0;
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if(!enc)return 0;
    [enc setComputePipelineState:pipe];
    [enc setBuffer:s->resident_slab[layer] offset:0 atIndex:0];
    const size_t sizes[]={65536,131072,8192};
    for(unsigned i=0;i<3;i++){
        id<MTLBuffer> lut=(__bridge id<MTLBuffer>)tables[4+i];
        if(lut.device!=cb.device || lut.length<sizes[i]){[enc endEncoding];return 0;}
        [enc setBuffer:lut offset:0 atIndex:1+i];
    }
    [enc setBuffer:s->resident_routes[layer] offset:down?offsetof(ResidentRoutes,down):offsetof(ResidentRoutes,gate) atIndex:4];
    for(unsigned i=0;i<8;i++){
        id<MTLBuffer> x=(__bridge id<MTLBuffer>)(down?rows[i].dn_in:rows[i].gu_in);
        id<MTLBuffer> y=(__bridge id<MTLBuffer>)(down?rows[i].dn_raw:rows[i].gu_raw);
        if(x.device!=cb.device || y.device!=cb.device || x.length<(down?8192:32768) ||
           y.length<(down?65536:32768) || x==y ||
           x.hazardTrackingMode!=MTLHazardTrackingModeTracked ||
           y.hazardTrackingMode!=MTLHazardTrackingModeTracked){[enc endEncoding];return 0;}
        [enc setBuffer:x offset:0 atIndex:5+i];
        [enc setBuffer:y offset:0 atIndex:13+i];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:s->resident_routes[layer]
        indirectBufferOffset:down?offsetof(ResidentRoutes,down_dispatch):0
        threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    return 1;
}

// One tracked command buffer carries all resident layers through the
// first streamed prefix. Each layer retains its own status until the fence.
static int resident_encode(native_qwen4_decode *s,const uint32_t *tokens,unsigned n,
        bulk_carry *state,bulk_row *r,bulk_inputs *in,const native_qwen4_hot_store *store,
        native_qwen4_router *router,unsigned layer,id<MTLCommandBuffer> cmd){
    const native_qwen4_decode_bindings *d=&s->b;
    const native_qwen4_moe_batch *b=d->batch;
    const native_qwen4_cold_chain *c=b->chain;
    const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(store,layer);
    if(!v || v->slab || v->count || n<2 || n>4)return 0;
    void *cb=(__bridge void *)cmd;
    if(!layer && !bulk_prefix(s,cb,tokens,0,n,0,state,in,router))return 0;
    id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoder];
    if(!e)return 0;
    [e setComputePipelineState:s->resident_pipe];
    [e setBuffer:s->resident_map[layer] offset:0 atIndex:0];
    for(unsigned i=0;i<4;i++)
        [e setBuffer:(__bridge id<MTLBuffer>)in[i<n?i:0].ids offset:0 atIndex:1+i];
    [e setBuffer:s->resident_routes[layer] offset:0 atIndex:5];
    [e setBytes:&n length:sizeof(n) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];
    // GU input rotation is common to the eight jobs of each row.
    native_qwen4_route_job jobs[8]={0};
    for(unsigned j=0;j<8;j++)jobs[j].scatter=j;
    for(unsigned i=0;i<n;i++){
        if(!native_qwen4_shared_runtime_encode(d->shared,cb,layer,in[i].x,r[i].shared) ||
           !native_qwen4_gu_input_encode(b->gu_input,cb,jobs,8,1,in[i].x,v->gu_s_in,r[i].gu_in))return 0;
    }
    if(!resident_projection(cmd,s,layer,c->gu,c->gu_luts,r,0))return 0;
    id<MTLComputePipelineState> mid=q4_resident_rotation(c->rotate,0);
    id<MTLComputePipelineState> direct=q4_resident_rotation(c->rotate,1);
    if(!mid || !direct)return 0;
    e=[cmd computeCommandEncoder];
    if(!e)return 0;
    [e setComputePipelineState:mid];
    for(unsigned i=0;i<8;i++){
        [e setBuffer:(__bridge id<MTLBuffer>)r[i].gu_raw offset:0 atIndex:i];
        [e setBuffer:(__bridge id<MTLBuffer>)r[i].dn_in offset:0 atIndex:i+8];
    }
    [e setBuffer:s->resident_slab[layer] offset:0 atIndex:16];
    [e setBuffer:s->resident_routes[layer] offset:offsetof(ResidentRoutes,mid) atIndex:17];
    [e dispatchThreadgroups:MTLSizeMake(8,n,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e endEncoding];
    if(!resident_projection(cmd,s,layer,c->dn,c->dn_luts,r,1))return 0;
    const uint32_t scatter[8]={0,1,2,3,4,5,6,7};
    for(unsigned i=0;i<n;i++){
        e=[cmd computeCommandEncoder];
        if(!e)return 0;
        [e setComputePipelineState:direct];
        [e setBuffer:(__bridge id<MTLBuffer>)r[i].dn_raw offset:0 atIndex:0];
        [e setBuffer:s->resident_slab[layer] offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)b->routes offset:0 atIndex:2];
        [e setBuffer:s->resident_routes[layer] offset:offsetof(ResidentRoutes,signs)+i*64 atIndex:3];
        [e setBytes:scatter length:sizeof(scatter) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e endEncoding];
        if(!native_qwen4_reduce_encode(b->reduce,cb,b->routes,in[i].top,r[i].shared,state[i].out,1))return 0;
    }
    if(layer)return layer==39 || bulk_prefix(s,cb,tokens,0,n,layer+1,state,in,router);
    if(!q4_ple_start(d->ple,cb,s->position,n))return 0;
    for(unsigned i=0;i<n;i++){
        in[i].work=in[0].work;
        if(!bulk_prefix(s,cb,tokens,i,1,1,state+i,in+i,router) ||
           !q4_ple_record(d->ple,s->position+i,i))return 0;
    }
    return 1;
}

static int resident_group(native_qwen4_decode *s,const uint32_t *tokens,unsigned n,
        bulk_carry *state,bulk_row *r,bulk_inputs *in,const native_qwen4_hot_store *store,
        native_qwen4_router *router,unsigned count){
    uint64_t begin=q4_clock();
    id<MTLCommandBuffer> cmd=[(__bridge id<MTLCommandQueue>)s->b.queue commandBuffer];
    if(!cmd)return 0;
    for(unsigned l=0;l<count;l++)
        if(!resident_encode(s,tokens,n,state,r,in,store,router,l,cmd))return 0;
    if(!bulk_fence(cmd))return 0;
    unsigned packets=0;
    for(unsigned l=0;l<count;l++){
        ResidentRoutes *result=s->resident_routes[l].contents;
        if(result->invalid || result->count<8 || result->count>8*n)return 0;
        packets+=result->count;
    }
    r[0].grids+=count;r[0].experts+=8*n*count;r[0].direct+=n*count;
    r[0].packets+=packets;r[0].jobs+=8*n*count;r[0].paired_groups+=count;
    fprintf(stderr,"q4resident %u %u %u %llu %.9f\n",s->position,n,packets,
        (unsigned long long)(q4_clock()-begin),cmd.GPUEndTime-cmd.GPUStartTime);
    return 1;
}
