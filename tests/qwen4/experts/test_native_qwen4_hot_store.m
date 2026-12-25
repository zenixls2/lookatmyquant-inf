#import <Metal/Metal.h>
#include "native_qwen4_hot_store.h"
#include "native_qwen4_project_gather.h"
#include "native_qwen4_rotate.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <unistd.h>

static size_t live,allocations,fail_at,reads,payload;
static BOOL interrupt_once;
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
    b.device=self;
    b.length=n;
    b.contents=malloc(n);
    ++live;
    return b;
}
@end

struct native_qwen4_hot_index { native_qwen4_hot_layer layers[2]; };
const native_qwen4_hot_layer *native_qwen4_hot_index_layer(
    const native_qwen4_hot_index *idx,uint32_t i) {
    return i<2 ? &idx->layers[i] : NULL;
}
int native_qwen4_hot_index_slot(const native_qwen4_hot_index *idx,uint32_t i,
    unsigned dn,unsigned bits,uint32_t slot,native_qwen4_packed_projection *w,
    native_qwen4_part *eid) {
    assert(i<2 && !slot && bits==2);
    const native_qwen4_hot_layer *l=&idx->layers[i];
    const native_qwen4_hot_format *f=dn ? l->dn.formats : l->gu.formats;
    *w=f->weights;
    *eid=f->eids;
    return 1;
}

enum { MAPS=2568, SLAB=524288+2048+128+262144+4096+64+256, TOTAL=2*(SLAB+2048) };
static ssize_t audited_pread(int fd,void *dst,size_t n,off_t off) {
    ++reads;
    if (off>=MAPS) {
        if (interrupt_once) { interrupt_once=NO; errno=EINTR; return -1; }
        if (n>32768) n=32768;
    }
    ssize_t got=pread(fd,dst,n,off);
    if (off>=MAPS && got>0) payload+=got;
    return got;
}
#define pread audited_pread
#include "native_qwen4_hot_plan.c"
#include "native_qwen4_hot_store.m"
#undef pread

static native_qwen4_part put(FILE *file,const void *data,size_t n) {
    size_t off=ftell(file);
    assert(fwrite(data,1,n,file)==n);
    return (native_qwen4_part){off,n};
}
static uint8_t pattern[2][SLAB+2048];
static FILE *fixture(native_qwen4_hot_layer *l,unsigned i) {
    FILE *file=tmpfile();
    assert(file);
    l->fd=fileno(file);
    l->count=1;
    uint32_t e=9+i;
    l->hot[e]=1;
    uint8_t fmt[256];
    uint32_t slots[256];
    memset(fmt,1,sizeof(fmt));
    memset(slots,255,sizeof(slots));
    slots[e]=0;
    for (unsigned dn=0;dn<2;++dn) {
        native_qwen4_hot_side *s=dn ? &l->dn : &l->gu;
        s->disabled=16+dn;
        s->fmt=put(file,fmt,sizeof(fmt));
        s->hot_slot=put(file,slots,sizeof(slots));
        native_qwen4_hot_format *f=s->formats;
        f->count=f->codec_id=1;
        f->kernel_id=4;
        f->eids=put(file,&e,sizeof(e));
        f->weights.rtr_bits=2;
    }
    assert(ftell(file)==MAPS);
    uint8_t *p=pattern[i];
    for (size_t j=0;j<SLAB+2048;++j) p[j]=(uint8_t)(j*17+j/71+i);
    l->gu_s_in=put(file,p+SLAB,2048);
    native_qwen4_packed_projection *g=&l->gu.formats->weights,*d=&l->dn.formats->weights;
    // File deliberately out of slab order.
    d->scales=put(file,p+SLAB-4416,4096);
    g->s_out_bits=put(file,p+526336,128);
    d->codes=put(file,p+526464,262144);
    d->s_in_bits=put(file,p+SLAB-320,64);
    g->scales=put(file,p+524288,2048);
    g->codes=put(file,p,524288);
    d->s_out_bits=put(file,p+SLAB-256,256);
    l->file_bytes=ftell(file);
    assert(!fflush(file));
    return file;
}

int main(void) {
    @autoreleasepool {
        Device *device=[Device new];
        void *dev=(__bridge void *)device;
        native_qwen4_hot_index idx={0};
        FILE *a=fixture(idx.layers,0),*b=fixture(idx.layers+1,1);
        device.maxBufferLength=SLAB-1;
        assert(!native_qwen4_hot_store_create(dev,&idx,2,TOTAL) && errno==EFBIG);
        device.maxBufferLength=SLAB;
        assert(!native_qwen4_hot_store_create(dev,&idx,2,TOTAL-1) && errno==EFBIG);
        assert(!native_qwen4_hot_store_create(dev,&idx,3,SIZE_MAX) && errno==EINVAL);
        assert(!allocations && !payload);
        fail_at=4;
        assert(!native_qwen4_hot_store_create(dev,&idx,2,TOTAL) && errno==ENOMEM);
        assert(!live);
        assert(!ftruncate(fileno(b),idx.layers[1].file_bytes-1));
        assert(!native_qwen4_hot_store_create(dev,&idx,2,TOTAL) && errno==EIO);
        assert(!live);
        fclose(b);
        b=fixture(idx.layers+1,1);
        assert(!setenv("NATIVE_QWEN4_DEVICE_MV","1",1));
        const size_t extra=2*Q4_MAP_BYTES+3*Q4_ROTATE_MAP_BYTES;
        assert(extra==9216);
        assert(!native_qwen4_hot_store_create(dev,&idx,2,TOTAL+2*extra-1) && errno==EFBIG);
        native_qwen4_hot_store *mapped=native_qwen4_hot_store_create(dev,&idx,2,TOTAL+2*extra);
        assert(mapped && native_qwen4_hot_store_stats(mapped)->sign_bytes==4096+2*extra);
        assert(native_qwen4_hot_store_stats(mapped)->payload_bytes==TOTAL);
        for (unsigned i=0;i<2;i++) {
            const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(mapped,i);
            Buffer *signs=(__bridge Buffer *)v->gu_s_in;
            assert(signs.length==Q4_SIGN_BYTES+extra);
            const q4_gather_binding *maps=(void *)((uint8_t *)signs.contents+Q4_SIGN_BYTES);
            const uint32_t *rot=(const void *)(maps+512);
            unsigned id=9+i;
            native_qwen4_route_job job={0};
            assert(!native_qwen4_hot_store_job(mapped,i,id,0,1,&job));
            assert(maps[id].word==job.gu.code_word && maps[id+256].word==job.dn.code_word);
            assert(rot[id]==UINT32_MAX && rot[id+512]==UINT32_MAX);
            assert(rot[id+256]==job.dn.s_in_bits.offset);
            for (unsigned e=0;e<256;e++) if (e!=id) {
                assert(!maps[e].format && !maps[e+256].format);
                for (unsigned j=0;j<3;j++) assert(rot[e+j*256]==UINT32_MAX-1);
            }
        }
        native_qwen4_hot_store_destroy(mapped);
        assert(!unsetenv("NATIVE_QWEN4_DEVICE_MV"));
        interrupt_once=YES;
        payload=reads=allocations=fail_at=0;
        native_qwen4_hot_store *s=native_qwen4_hot_store_create(dev,&idx,2,TOTAL);
        assert(s && live==4 && payload==TOTAL);
        const native_qwen4_hot_stats *st=native_qwen4_hot_store_stats(s);
        assert(st->layers==2 && st->experts==2 && st->slab_bytes==2*SLAB);
        assert(st->sign_bytes==4096 && st->payload_bytes==TOTAL && st->payload_preads==reads-12);
        fclose(a);
        fclose(b);
        memset(&idx,0,sizeof(idx));
        size_t before=reads;
        assert(!native_qwen4_hot_store_layer(s,2));
        for (unsigned i=0;i<2;++i) {
            const native_qwen4_hot_view *v=native_qwen4_hot_store_layer(s,i);
            assert(v->count==1 && v->gu_disabled==16 && v->dn_disabled==17);
            assert(v->slab_bytes==SLAB);
            assert(!memcmp([(__bridge Buffer *)v->slab contents],pattern[i],SLAB));
            assert(!memcmp([(__bridge Buffer *)v->gu_s_in contents],pattern[i]+SLAB,2048));
            native_qwen4_route_job job={0};
            for (unsigned j=0;j<1024;++j) {
                assert(native_qwen4_hot_store_layer(s,i)==v);
                assert(!native_qwen4_hot_store_job(s,i,9+i,j%32,4,&job));
                assert(job.token==j%32/8 && job.scatter==j%32);
                assert(job.gu.format_id==4 && job.dn.code_word*4==526464);
                assert(native_qwen4_hot_store_job(s,i,0,0,1,&job)==ENOENT);
            }
            assert(native_qwen4_hot_store_job(s,i,9+i,8,1,&job)==EINVAL);
        }
        assert(before==reads && allocations==4);
        native_qwen4_hot_store_destroy(s);
        assert(!live);
    }
}
