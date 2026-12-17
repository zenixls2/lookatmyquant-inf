#import <Metal/Metal.h>
#include "native_qwen4_attn_store.h"
#include <assert.h>
#include <errno.h>
#include <unistd.h>

static size_t live,allocations,fail_at,reads;
static BOOL interrupt_once,eof;

@interface Buffer : NSObject
@property(strong) id device;
@property NSUInteger length;
@property void *contents;
@end
@implementation Buffer
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (void)dealloc { --live; free(_contents); }
@end

@interface Device : NSObject
@property NSUInteger maxBufferLength;
@end
@implementation Device
- (Buffer *)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)options {
    assert(n && n<=_maxBufferLength);
    assert(options==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++allocations==fail_at) return nil;
    Buffer *b=[Buffer new];
    b.device=self; b.length=n; b.contents=malloc(n);
    ++live;
    return b;
}
@end

static ssize_t audited(int fd,void *dst,size_t n,off_t offset) {
    ++reads;
    if (interrupt_once) { interrupt_once=NO; errno=EINTR; return -1; }
    if (eof) return 0;
    return pread(fd,dst,MIN(n,1048576u),offset);
}
#define pread audited
#include "native_qwen4_attn_store.m"
#undef pread

static void match(void *ptr,int fd,native_qwen4_part p) {
    if (!p.bytes) { assert(!ptr); return; }
    Buffer *b=(__bridge Buffer *)ptr;
    assert(b.length==p.bytes);
    uint8_t data[65536];
    for (size_t i=0;i<p.bytes;i+=sizeof(data)) {
        size_t n=MIN(sizeof(data),p.bytes-i);
        assert(pread(fd,data,n,p.offset+i)==(ssize_t)n);
        assert(!memcmp(data,(uint8_t *)b.contents+i,n));
    }
}

static void check(const native_qwen4_attn_layer *l,const native_qwen4_attn_projection *p,
                  const native_qwen4_shared_projection_view *v) {
    static void *luts[5];
    assert(v->format==p->format && v->m==p->m && v->n==p->n && v->lora_rank==p->lora_rank);
    assert(!v->block_scales && !v->outer && !v->s_blk && !v->row_scale);
    match(v->codes,l->fd,p->codes);
    match(v->scales,l->fd,p->scales);
    match(v->s_in,l->fd,p->s_in);
    match(v->lora_a,l->steering_fd,p->lora_a);
    match(v->lora_b,l->steering_fd,p->lora_b);
    match(v->lut,l->luts_fd,p->lut);
    if (p->m) {
        assert(p->format<5);
        if (!luts[p->format]) luts[p->format]=v->lut;
        assert(luts[p->format]==v->lut);
    }
}

int main(int argc,char **argv) {
    assert(argc==7);
    size_t layers=atoi(argv[2]),packed=atol(argv[3]),steering=atol(argv[4]);
    size_t lut=atol(argv[5]),limit=atol(argv[6]),budget=packed+steering+lut;
    native_qwen4_attn_index *index=native_qwen4_attn_index_open(argv[1],layers);
    assert(index);
    Device *device=[Device new];
    device.maxBufferLength=limit;
    void *d=(__bridge void *)device;
    assert(!native_qwen4_attn_store_create(d,index,layers+1,budget) && errno==EINVAL);
    assert(!native_qwen4_attn_store_create(d,index,0,budget) && errno==EINVAL);
    assert(!native_qwen4_attn_store_create(d,index,layers,budget-1) && errno==EFBIG);
    device.maxBufferLength--;
    assert(!native_qwen4_attn_store_create(d,index,layers,budget) && errno==EFBIG);
    assert(!reads && !allocations);
    device.maxBufferLength++;
    eof=YES;
    assert(!native_qwen4_attn_store_create(d,index,1,budget) && errno==EIO && !live);
    eof=NO;
    fail_at=allocations+6;
    assert(!native_qwen4_attn_store_create(d,index,1,budget) && errno==ENOMEM && !live);
    reads=0;
    interrupt_once=YES;
    native_qwen4_attn_store *store=native_qwen4_attn_store_create(d,index,layers,budget);
    assert(store && !native_qwen4_attn_store_layer(store,layers));
    const native_qwen4_attn_stats *s=native_qwen4_attn_store_stats(store);
    assert(s->layers==layers && s->projections==13*layers/4);
    assert(s->buffers==61*layers/4+5 && live==s->buffers);
    assert(s->packed_bytes==packed && s->steering_bytes==steering && s->lut_bytes==lut);
    assert(s->norm_bytes==1024*layers/4 && s->buffer_bytes==budget && s->payload_bytes==budget);
    assert(s->payload_preads==reads && reads>s->buffers+1);
    for (unsigned i=0;i<layers;++i) {
        const native_qwen4_attn_layer *l=native_qwen4_attn_index_layer(index,i);
        const native_qwen4_attn_view *v=native_qwen4_attn_store_layer(store,i);
        assert(v->full_attention==l->full_attention);
        check(l,&l->in_proj_qkv,&v->in_proj_qkv);
        check(l,&l->in_proj_z,&v->in_proj_z);
        check(l,&l->out_proj,&v->out_proj);
        check(l,&l->q_proj,&v->q_proj);
        check(l,&l->k_proj,&v->k_proj);
        check(l,&l->v_proj,&v->v_proj);
        check(l,&l->o_proj,&v->o_proj);
        match(v->q_norm,l->steering_fd,l->q_norm);
        match(v->k_norm,l->steering_fd,l->k_norm);
    }
    native_qwen4_attn_index_destroy(index);
    native_qwen4_full_io io={.query=d};
    const native_qwen4_attn_view *v=native_qwen4_attn_store_layer(store,3);
    assert(native_qwen4_attn_store_bind_norms(store,3,&io));
    assert(!native_qwen4_attn_store_bind_norms(store,0,&io));
    assert(!native_qwen4_attn_store_bind_norms(store,layers,&io));
    assert(io.query==d && io.q_norm==v->q_norm && io.k_norm==v->k_norm);
    assert([(__bridge Buffer *)io.q_norm length]==512);
    native_qwen4_attn_store_destroy(store);
    assert(!live);
}
