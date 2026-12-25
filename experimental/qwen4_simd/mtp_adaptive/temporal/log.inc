#if Q4_LOG_AUDIT
#include <CommonCrypto/CommonDigest.h>
#endif
// Called by the serial verifier only. All layer command buffers have drained.
int q4_log_finish(native_qwen4_gdn_cache *c,unsigned start,unsigned n,unsigned keep){
    if(!c || c->position!=start || n<2 || n>4 || !keep || keep>n)return 0;
    if(c->changes){
        if(c->mask!=((1u<<Layers)-1) || c->width!=n)return 0;
        unsigned base=start&3, next=(start+1)&3;
        unsigned first=c->first_at_two && n==2;
        if(keep!=(first ? 1 : n)){
            id<MTLCommandBuffer> cb=[c->queue commandBuffer];
            id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
            if(!e)return 0;
            [e setComputePipelineState:c->repair];
            // Zero advances checkpoint one in-place with log[0] (row two).
            unsigned replay=first ? 0 : keep;
            [e setBytes:&replay length:4 atIndex:3];
            for(unsigned i=0;i<Layers;i++){
                [e setBuffer:(__bridge id<MTLBuffer>)c->slots[base][i][1] offset:0 atIndex:0];
                [e setBuffer:(__bridge id<MTLBuffer>)c->slots[next][i][1] offset:0 atIndex:1];
                [e setBuffer:c->changes offset:i*LogBytes atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(4096,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)return 0;
        }
        // Slots 0/2 and 1/3 alias by parity. Publish the terminal by swapping
        // both pairs on even advances. The convolution ring remains untouched.
        if(!(keep&1))for(unsigned j=0;j<4;j+=2)for(unsigned i=0;i<Layers;i++){
            void *tmp=c->slots[j][i][1];
            c->slots[j][i][1]=c->slots[j+1][i][1];
            c->slots[j+1][i][1]=tmp;
        }
        c->mask=0;
        if(first)fprintf(stderr,"ntfirst %u %u %u\n",start,n,keep);
        fprintf(stderr,"ntlog %u %u %u\n",start,n,keep);
    }
#if Q4_LOG_AUDIT
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    for(unsigned i=0;i<Layers;i++){
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)c->slots[(start+keep)&3][i][1];
        CC_SHA256_Update(&sha,b.contents,RecBytes);
    }
    unsigned char digest[32];
    char text[65];
    CC_SHA256_Final(digest,&sha);
    for(unsigned i=0;i<32;i++)snprintf(text+2*i,3,"%02x",digest[i]);
    fprintf(stderr,"ntstate %u %u %s\n",start,keep,text);
#endif
    return 1;
}

int q4_log_bind(native_qwen4_gdn_cache *c,unsigned layer,unsigned first,unsigned width,
    id<MTLCommandBuffer> cb,id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> repair){
    if(!c || !c->changes || !repair || first!=c->position || layer>=40 || layer%4==3 ||
       width<2 || width>4 || cb.device!=c->changes.device)return 0;
    unsigned i=layer-layer/4;
    if(c->mask&(1u<<i))return 0;
    if(!c->mask){
        c->width=width;c->queue=cb.commandQueue;c->repair=repair;
    }
    if(c->width!=width || c->queue!=cb.commandQueue)return 0;
    [e setBuffer:c->changes offset:i*LogBytes atIndex:2];
    [e setBytes:&c->first_at_two length:4 atIndex:3];
    c->mask|=1u<<i;
    return 1;
}
