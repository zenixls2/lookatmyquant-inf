#import <Metal/Metal.h>
#include "native_qwen4_attn_block.h"
#include <assert.h>
#include <unistd.h>
#include <stdlib.h>
int temporal_encode(native_qwen4_prefix *,native_qwen4_attn_block *,void *,unsigned,unsigned,q4_group *);
static void *conv[4],*rec[4];
int native_qwen4_token_cache_next(native_qwen4_token_cache *cache,unsigned pos,unsigned layer,native_qwen4_token_buffers *b){
    assert(!cache && layer==0);
    b->gdn=(native_qwen4_gdn_buffers){conv[pos%4],conv[(pos+1)%4],rec[pos%4],rec[(pos+1)%4]};
    return 1;
}
#define BUF(p) ((__bridge id<MTLBuffer>)(p))
#define BYTES(p) (BUF(p).contents)
#define READ(s) [[NSString stringWithContentsOfFile:[@(argv[1]) stringByAppendingPathComponent:@s] encoding:NSUTF8StringEncoding error:NULL] UTF8String]
int main(int argc,char **argv){
 @autoreleasepool {
    assert(argc==2 && getenv("QWEN4_MEMORY_GUARD_PID") && getppid()==atoi(getenv("QWEN4_MEMORY_GUARD_PID")));
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    void *d=(__bridge void *)dev;
    native_qwen4_attn_block s={0};
    s.bridge=native_qwen4_attn_bridge_create(d,READ("qwen4_attn_bridge.metal"));
    native_qwen4_gdn_chain c={0};
    c.pre=native_qwen4_gdn_pre_create(d,READ("qwen4_gdn_pre.metal"),NULL,0);
    c.step=native_qwen4_gdn_step_create(d,READ("qwen4_gdn_step.metal"),NULL,0);
    c.post=native_qwen4_gdn_post_create(d,READ("qwen4_gdn_post.metal"),NULL,0);
    assert(s.bridge && c.pre && c.step && c.post);
    native_qwen4_prefix prefix={.chain=&c};
    srand(125);
    for(unsigned j=0;j<20;j++) @autoreleasepool {
        unsigned n=(unsigned[]){2,3,4,7,8}[j%5],base=j%4;
        NSMutableArray *pool=[NSMutableArray array];
        void *(^alloc)(unsigned,int)=^void *(unsigned bytes,int mode){
            id<MTLBuffer> b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            assert(b);[pool addObject:b];
            float *p=b.contents;
            if(!mode)memset(p,0xff,bytes);
            else for(unsigned i=0;i<bytes/(mode==2?2:4);i++){
                float f=((float)rand()/RAND_MAX-.5f)*.25f;
                if(mode==2){uint32_t v;memcpy(&v,&f,4);((uint16_t*)p)[i]=v>>16;}
                else p[i]=mode==3?-fabsf(f):mode==4?(i%3==0?21:i%3==1?-21:f):f;
            }
            return (__bridge void *)b;
        };
        s.wa=alloc(131072,2);s.wb=alloc(131072,2);
        c.normalized=alloc(32768,0);c.y=alloc(16384,0);
        native_qwen4_gdn_inputs g={alloc(32768,0),alloc(16384,0),alloc(128,0),alloc(128,0),
                                    alloc(131072,1),alloc(128,3),alloc(128,4),alloc(512,1)};
        s.linear=&g;
        for(unsigned i=0;i<4;i++){conv[i]=alloc(98304,i==base);rec[i]=alloc(2097152,i==base);}
        q4_group w={.warm_loop=n>4};
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        void *cmd=(__bridge void *)cb;
        void *rc[9]={conv[base]},*rs[9]={rec[base]},*out[8];
        for(unsigned i=0;i<n;i++){
            w.x[i]=alloc(4096,2);w.aux[i]=alloc(8192,2);w.raw[i]=alloc(32768,1);
            w.core[i]=alloc(8192,0);out[i]=alloc(8192,0);
            rc[i+1]=alloc(98304,0);rs[i+1]=alloc(2097152,0);
            assert(native_qwen4_attn_bridge_encode(s.bridge,cmd,w.x[i],s.wa,s.wb,w.raw[i],w.aux[i],&g));
            assert(native_qwen4_gdn_pre_encode(c.pre,cmd,g.qkv,rc[i],g.conv,c.normalized,rc[i+1]));
            assert(native_qwen4_gdn_step_encode(c.step,cmd,c.normalized,g.a,g.b,g.a_exp_neg,g.dt_bias,rs[i],c.y,rs[i+1]));
            assert(native_qwen4_gdn_post_bf16_encode(c.post,cmd,c.y,g.z,g.norm,out[i]));
        }
        assert(temporal_encode(&prefix,&s,cmd,base,n,&w));
        [cb commit];[cb waitUntilCompleted];
        assert(cb.status==MTLCommandBufferStatusCompleted);
        for(unsigned i=0;i<n;i++){
            unsigned k=(base+i+1)&3;
            assert(!memcmp(BYTES(out[i]),BYTES(w.core[i]),8192));
            if(n<=4 || i+1==n){
                assert(!memcmp(BYTES(rc[i+1]),BYTES(conv[k]),98304));
                assert(!memcmp(BYTES(rs[i+1]),BYTES(rec[k]),2097152));
            }
        }
        printf("trial=%u width=%u base=%u exact\n",j,n,base);
    }
    native_qwen4_attn_bridge_destroy(s.bridge);
    native_qwen4_gdn_pre_destroy(c.pre);native_qwen4_gdn_step_destroy(c.step);native_qwen4_gdn_post_destroy(c.post);
 }
}
