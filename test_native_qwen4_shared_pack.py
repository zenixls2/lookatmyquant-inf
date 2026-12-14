"""Synthetic shared-store projections, preconverted LUT bytes, mock Metal only."""
from pathlib import Path
import subprocess
import tempfile
import unittest


DRIVER = r'''
#import <Metal/Metal.h>
#include "native_qwen4_shared_pack.h"
#include <assert.h>
#include <errno.h>

static unsigned live,attempts,fail_at;
static BOOL bad_output;
@interface Buffer : NSObject
@property(strong) id device;
@property NSUInteger length;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property void *contents;
@end
@implementation Buffer
- (void)dealloc { --live; free(_contents); }
@end

static Buffer *make(id device,size_t n,uint8_t seed) NS_RETURNS_RETAINED {
    Buffer *b=[Buffer new];
    ++live;
    b.device=device; b.length=n;
    b.storageMode=MTLStorageModeShared;
    b.hazardTrackingMode=MTLHazardTrackingModeTracked;
    b.contents=malloc(n);
    for (size_t i=0;i<n;++i) ((uint8_t *)b.contents)[i]=seed+i*7+i/123;
    return b;
}

@interface Device : NSObject
@property NSUInteger maxBufferLength;
@end
@implementation Device
- (Buffer *)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(n && n<=_maxBufferLength);
    assert(opts==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++attempts==fail_at) return nil;
    Buffer *b=make(self,n,99);
    if (bad_output) b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
    return b;
}
@end

static Device *device;
static NSMutableArray *sources;
static void *source(size_t n,unsigned seed) {
    Buffer *b=make(device,n,seed);
    [sources addObject:b];
    return (__bridge void *)b;
}
#define buf(ptr) ((__bridge Buffer *)(ptr))
typedef native_qwen4_shared_projection_view Projection;
static Projection projection(unsigned bits,BOOL down,unsigned seed) {
    unsigned m=down?2048:512,n=down?512:2048;
    return (Projection){.format=bits==3?NATIVE_QWEN4_SHARED_RTR3:bits==4?NATIVE_QWEN4_SHARED_RTR4:
                               bits==6?NATIVE_QWEN4_SHARED_LM6:NATIVE_QWEN4_SHARED_LM8,
        .m=m,.n=n,.lora_rank=16,.codes=source(131072*bits,seed),
        .scales=source(m*2,seed+1),.s_in=source(n,seed+2),.lut=source(bits<6?16384:4u<<bits,seed+3),
        .lora_a=source(32*n,seed+4),.lora_b=source(32*m,seed+5)};
}
static void check(void *dst,size_t offset,void *src) {
    assert(offset+buf(src).length<=buf(dst).length && dst!=src);
    assert(!memcmp((uint8_t *)buf(dst).contents+offset,buf(src).contents,buf(src).length));
}

static void pack(unsigned first,unsigned second,BOOL down,const uint32_t *dims) {
    Projection a=projection(first,down,1),b={0};
    if (second) b=projection(second,NO,23);
    const Projection *items[]={&a,&b};
    BOOL r3=first==3 || second==3,r4=first==4 || second==4;
    native_qwen4_shared_pack_luts tables={
        .lm6=first==6||second==6?source(128,71):NULL,
        .lm8=first==8||second==8?source(512,83):NULL,
        .rtr3=r3?source(8192,19):NULL,.rtr4=r4?source(8192,41):NULL};
    unsigned count=second?2:1,rows=down?2048:512*count;
    size_t codes=(first+second)*131072,first_levels=first>=6?2u<<first:0;
    size_t levels=first_levels+(second>=6?2u<<second:0);
    if (!levels) levels=1024;
    size_t budget=codes+16+2*rows+levels+count*32+2+12+8192*(r3+r4);
    unsigned buffers=6+r3+r4;
    void *d=(__bridge void *)device;
    unsigned before=attempts;
    assert(!native_qwen4_shared_pack_create(d,items,count,&tables,budget-1) && errno==EFBIG);
    device.maxBufferLength=codes+15;
    assert(!native_qwen4_shared_pack_create(d,items,count,&tables,budget) && errno==EFBIG);
    assert(attempts==before);
    device.maxBufferLength=codes+16;
    native_qwen4_shared_pack *p=native_qwen4_shared_pack_create(d,items,count,&tables,budget);
    const native_qwen4_shared_pack_view *v=native_qwen4_shared_pack_get(p);
    assert(v && v->columns==a.n && v->total_out==rows && v->n_mats==count);
    assert(v->fid_mask==((1u<<dims[0])|(second?1u<<dims[8]:0)));
    assert(v->buffer_bytes==budget && attempts==before+buffers);
    void *const *in=v->inputs;
    const uint32_t meta[]={rows,count,160},zeros[4]={0};
    assert(!in[0] && buf(in[1]).length==codes+16 && buf(in[2]).length==2*rows);
    assert(buf(in[3]).length==levels && buf(in[4]).length==32*count);
    assert(buf(in[12]).length==12 && !memcmp(buf(in[12]).contents,meta,12));
    assert(!memcmp(buf(in[4]).contents,dims,32*count));
    assert(!memcmp((uint8_t *)buf(in[1]).contents+codes,zeros,16));
    for (unsigned i=5;i<=11;++i) {
        if ((i==10 && r3) || (i==11 && r4)) {
            assert(buf(in[i]).length==8192);
            check(in[i],0,i==10?tables.rtr3:tables.rtr4);
        } else assert(in[i]==in[5] && buf(in[i]).length==2);
    }
    check(in[1],0,a.codes);
    check(in[2],0,a.scales);
    if (first>=6) check(in[3],0,first==6?tables.lm6:tables.lm8);
    if (first<6 && second<6) assert(!memcmp(buf(in[3]).contents,(uint16_t[512]){0},1024));
    if (second) {
        check(in[1],first*131072,b.codes);
        check(in[2],1024,b.scales);
        if (second>=6) check(in[3],first_levels,second==6?tables.lm6:tables.lm8);
    }
    [sources removeAllObjects];
    assert(live==buffers && *(uint8_t *)buf(in[1]).contents==1);
    native_qwen4_shared_pack_destroy(p);
    assert(!live);
}

static void attention(unsigned n,unsigned m,unsigned bits,BOOL lora) {
    device.maxBufferLength=32*1024*1024;
    Projection a=projection(bits,NO,1);
    a.n=n; a.m=m; a.lora_rank=lora?16:0;
    size_t bytes=n*m*bits/8;
    a.codes=source(bytes,1); a.scales=source(2*m,2); a.s_in=source(n,3);
    a.lora_a=lora?source(32*n,4):NULL; a.lora_b=lora?source(32*m,5):NULL;
    const Projection *items[]={&a};
    native_qwen4_shared_pack_luts tables={.lm6=source(128,71),.lm8=source(512,83),
        .rtr3=source(8192,19),.rtr4=source(8192,41)};
    void *d=(__bridge void *)device;
    if (m!=512) assert(!native_qwen4_shared_pack_create(d,items,1,&tables,SIZE_MAX) && errno==EINVAL);
    native_qwen4_shared_pack *p=native_qwen4_attn_pack_create(d,&a,&tables,SIZE_MAX);
    const native_qwen4_shared_pack_view *v=native_qwen4_shared_pack_get(p);
    assert(v && v->columns==n && v->total_out==m && v->n_mats==1);
    const uint32_t dims[]={bits==3?5:bits==4?6:bits==6?10:11,m,n*bits/32,0,0,0,0,0};
    const uint32_t meta[]={m,1,160};
    assert(!memcmp(buf(v->inputs[4]).contents,dims,sizeof(dims)));
    assert(!memcmp(buf(v->inputs[12]).contents,meta,sizeof(meta)));
    check(v->inputs[1],0,a.codes);
    assert(!native_qwen4_attn_pack_create(d,&a,&tables,v->buffer_bytes-1) && errno==EFBIG);
    native_qwen4_shared_pack_destroy(p);
    a.lora_rank=0;
    if (!lora) a.lora_b=a.s_in;
    assert(!native_qwen4_attn_pack_create(d,&a,&tables,SIZE_MAX) && errno==EINVAL);
    [sources removeAllObjects];
    assert(!live);
}

int main(void) {
    device=[Device new];
    sources=[NSMutableArray new];
    assert(!native_qwen4_shared_pack_get(NULL));
    native_qwen4_shared_pack_destroy(NULL);
    attention(2048,512,3,YES);
    attention(2048,4096,4,YES);
    attention(2048,8192,6,NO);
    attention(2048,8192,8,YES);
    attention(4096,2048,6,YES);
    pack(6,8,NO,(uint32_t[]){10,512,384,0,0,0,0,0,11,512,512,196608,512,64,512,1});
    pack(8,6,NO,(uint32_t[]){11,512,512,0,0,0,0,0,10,512,384,262144,512,256,512,1});
    pack(8,8,NO,(uint32_t[]){11,512,512,0,0,0,0,0,11,512,512,262144,512,256,512,1});
    pack(6,0,NO,(uint32_t[]){10,512,384,0,0,0,0,0});
    pack(6,0,YES,(uint32_t[]){10,2048,96,0,0,0,0,0});
    pack(8,0,YES,(uint32_t[]){11,2048,128,0,0,0,0,0});
    pack(3,4,NO,(uint32_t[]){5,512,192,0,0,0,0,0,6,512,256,98304,512,0,512,1});
    pack(4,3,NO,(uint32_t[]){6,512,256,0,0,0,0,0,5,512,192,131072,512,0,512,1});
    pack(4,4,NO,(uint32_t[]){6,512,256,0,0,0,0,0,6,512,256,131072,512,0,512,1});
    pack(6,3,NO,(uint32_t[]){10,512,384,0,0,0,0,0,5,512,192,196608,512,64,512,1});
    pack(4,8,NO,(uint32_t[]){6,512,256,0,0,0,0,0,11,512,512,131072,512,0,512,1});
    pack(3,0,NO,(uint32_t[]){5,512,192,0,0,0,0,0});
    pack(4,0,YES,(uint32_t[]){6,2048,64,0,0,0,0,0});

    device.maxBufferLength=4194304;
    Projection a=projection(8,NO,1),b=projection(6,NO,2),dn=projection(8,YES,3);
    const Projection *items[]={&a,&b};
    native_qwen4_shared_pack_luts tables={.lm6=source(128,71),.lm8=source(512,83)};
    void *d=(__bridge void *)device;
    unsigned before=attempts,baseline=live;
    assert(!native_qwen4_attn_pack_create(d,&dn,&tables,SIZE_MAX) && errno==EINVAL);
#define REJECT(n,err) do { \
    assert(!native_qwen4_shared_pack_create(d,items,n,&tables,SIZE_MAX)); \
    assert(errno==(err) && live==baseline); \
} while (0)
    REJECT(0,EINVAL); REJECT(3,EINVAL);
    items[1]=NULL; REJECT(2,EINVAL);
    items[1]=&dn; REJECT(2,EINVAL);
    items[1]=&b;
    b.format=NATIVE_QWEN4_SHARED_LM5; REJECT(2,ENOTSUP);
    b.format=NATIVE_QWEN4_SHARED_NVFP4R; REJECT(2,ENOTSUP);
    b.format=NATIVE_QWEN4_SHARED_LM6;
    b.n=512; REJECT(2,EINVAL); b.n=2048;
    b.lora_rank=0; REJECT(2,EINVAL); b.lora_rank=16;
    b.s_blk=b.s_in; REJECT(2,EINVAL); b.s_blk=NULL;
    void *fields[]={b.codes,b.scales,b.s_in,b.lora_a,b.lora_b,b.lut,tables.lm6};
    for (unsigned i=0;i<7;++i) {
        buf(fields[i]).length++; REJECT(2,EINVAL); buf(fields[i]).length--;
    }
    buf(tables.lm6).storageMode=MTLStorageModePrivate; REJECT(2,EINVAL);
    buf(tables.lm6).storageMode=MTLStorageModeShared;
    buf(a.codes).device=[Device new]; REJECT(2,EINVAL); buf(a.codes).device=device;
    assert(attempts==before);
    bad_output=YES; REJECT(2,EINVAL); bad_output=NO;
    for (unsigned i=1;i<=6;++i) {
        fail_at=attempts+i;
        REJECT(2,ENOMEM);
    }
    a=projection(3,NO,7);
    b=projection(4,NO,9);
    baseline=live;
    before=attempts;
    REJECT(2,EINVAL);
    tables.rtr3=source(8192,32);
    baseline=live;
    REJECT(2,EINVAL);
    tables.rtr4=source(8192,35);
    baseline=live;
    buf(tables.rtr3).length=131072; REJECT(2,EINVAL); buf(tables.rtr3).length=8192;
    buf(tables.rtr4).length=8190; REJECT(2,EINVAL); buf(tables.rtr4).length=8192;
    buf(a.lut).length=8192; REJECT(2,EINVAL); buf(a.lut).length=16384;
    buf(b.codes).length--; REJECT(2,EINVAL); buf(b.codes).length++;
    assert(attempts==before);
    for (unsigned i=1;i<=8;++i) {
        fail_at=attempts+i;
        REJECT(2,ENOMEM);
    }
    [sources removeAllObjects];
    assert(!live);
}
'''


class SharedPackTest(unittest.TestCase):
    def test_dense_layout_budget_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "pack"
            subprocess.run(["clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                            "-framework", "Foundation", "native_qwen4_shared_pack.m",
                            "-x", "objective-c", "-", "-o", exe],
                           cwd=Path(__file__).resolve().parent, input=DRIVER, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
