#import <Metal/Metal.h>
#include "native_qwen4_attn_block.h"
#include <assert.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

int causal_rows(native_qwen4_prefix *,void *,unsigned,unsigned,unsigned,
                const native_qwen4_full_io *,q4_group *,int);
static void *keys,*values;
static unsigned cursor;
int native_qwen4_token_cache_next(native_qwen4_token_cache *c,unsigned pos,unsigned layer,native_qwen4_token_buffers *b){
    if(c || pos!=cursor || layer!=3)return 0;
    ++cursor;
    b->keys=keys;b->values=values;
    return 1;
}
#define BUF(p) ((__bridge id<MTLBuffer>)(p))
#define BYTES(p) (BUF(p).contents)
int main(int argc,char **argv){
 @autoreleasepool{
    assert(argc==2 && getenv("QWEN4_MEMORY_GUARD_PID") && getppid()==atoi(getenv("QWEN4_MEMORY_GUARD_PID")));
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q=[dev newCommandQueue];
    NSString *src=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:NULL];
    native_qwen4_prefix p={0};
    p.attention=native_qwen4_full_attention_create((__bridge void *)dev,src.UTF8String);
    assert(p.attention && q);
    srand(127);
    const unsigned bytes=2048*1024;
    for(unsigned test=0;test<25;test++) @autoreleasepool{
        unsigned n=(unsigned[]){2,3,4,7,8}[test%5];
        unsigned first=(unsigned[]){0,29,63,181,2048-n}[test/5];
        NSMutableArray *pool=[NSMutableArray array];
        void *(^alloc)(unsigned,int)=^void *(unsigned length,int init){
            id<MTLBuffer> b=[dev newBufferWithLength:length options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            assert(b);[pool addObject:b];
            if(init){
                uint16_t *h=b.contents;
                for(unsigned j=0;j<length/2;j++){
                    float f=2.0f*(float)rand()/RAND_MAX-1.0f;
                    uint32_t bits;
                    memcpy(&bits,&f,4);h[j]=bits>>16;
                }
            }else memset(b.contents,0xff,length);
            return (__bridge void *)b;
        };
        native_qwen4_full_io io={.q_norm=alloc(512,1),.k_norm=alloc(512,1),
            .cosine=alloc(2048*128,1),.sine=alloc(2048*128,1)};
        keys=alloc(bytes,1);values=alloc(bytes,1);
        native_qwen4_full_io scalar=io;
        scalar.keys=alloc(bytes,0);scalar.values=alloc(bytes,0);
        memcpy(BYTES(scalar.keys),BYTES(keys),bytes);
        memcpy(BYTES(scalar.values),BYTES(values),bytes);
        q4_group g={0};
        void *ref[8],*query[8];
        id<MTLCommandBuffer> cb=[q commandBuffer];
        void *cmd=(__bridge void *)cb;
        for(unsigned i=0;i<n;i++){
            scalar.q_gate=g.aux[i]=alloc(16384,1);
            scalar.k=g.core[i]=alloc(8192,1);
            scalar.v=g.rotated[i]=alloc(8192,1);
            g.raw[i]=alloc(32768,0);
            scalar.output=ref[i]=alloc(8192,0);
            scalar.query=query[i]=alloc(8192,0);
            assert(native_qwen4_full_attention_encode(p.attention,cmd,first+i,&scalar));
        }
        cursor=first;
        assert(causal_rows(&p,cmd,3,first,n,&io,&g,0));
        assert(cursor==first+n);
        [cb commit];[cb waitUntilCompleted];
        assert(cb.status==MTLCommandBufferStatusCompleted);
        assert(!memcmp(BYTES(keys),BYTES(scalar.keys),bytes));
        assert(!memcmp(BYTES(values),BYTES(scalar.values),bytes));
        for(unsigned i=0;i<n;i++){
            assert(!memcmp(BYTES(g.core[i]),BYTES(ref[i]),8192));
            assert(!memcmp(BYTES(g.raw[i]),BYTES(query[i]),8192));
        }
        id<MTLCommandBuffer> bad=[q commandBuffer];
        cmd=(__bridge void *)bad;
        cursor=first;
        assert(!causal_rows(&p,cmd,3,2049-n,n,&io,&g,0));
        assert(cursor==first);
        g.core[1]=g.raw[0];
        assert(!causal_rows(&p,cmd,3,first,n,&io,&g,0));
        printf("position=%u width=%u exact\n",first,n);
    }
    native_qwen4_full_attention_destroy(p.attention);
 }
}
