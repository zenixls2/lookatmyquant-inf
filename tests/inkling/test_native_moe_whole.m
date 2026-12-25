/* Exercise actual upload validation without creating a Metal device. */
#import "packed_moe_region.m"
#include "model_weights.h"
#include "unified_moe_init.h"
#include <assert.h>

@interface HostBytes : NSObject
@property(nonatomic,strong) NSMutableData *data;
@end
@implementation HostBytes
- (void *)contents { return self.data.mutableBytes; }
@end
@interface HostAllocator : NSObject
@end
@implementation HostAllocator
- (NSUInteger)maxBufferLength { return 1u<<30; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    (void)opts;
    HostBytes *b=[HostBytes new];
    b.data=[NSMutableData dataWithLength:n];
    return b;
}
- (id)newBufferWithBytes:(const void *)ptr length:(NSUInteger)n options:(MTLResourceOptions)opts {
    HostBytes *b=[self newBufferWithLength:n options:opts];
    memcpy(b.contents,ptr,n);
    return b;
}
@end

static unsigned check_side(expert_side *side, expert_fallback_side *view, unsigned n) {
    id<MTLDevice> dev=(id)[HostAllocator new];
    WholeSide *w=load_whole(dev,side,view,n);
    assert(w && w.signs && w.buffers.count==7);
    unified_moe_layout u={0};
    assert(unified_moe_init(&u,side,2304,n));
    NSArray<HostBytes *> *b=w.buffers;
    const uint32_t *map=b[0].contents;
    const uint16_t *bits=b[4].contents;
    for (unsigned e=0;e<128;e++) {
        unsigned f=side->fid[e], loc=side->loc[e];
        const inkling_format *fmt=inkling_format_get(f);
        const expert_slab *sl=&side->slabs[f];
        const uint32_t *m=map+4*e;
        assert(m[0]==u.code_offset[e] && m[2]==inkling_words_per_row(f,n));
        assert(!memcmp((uint32_t *)b[1].contents+m[0],sl->codes->data+loc*2304*m[2]*4,32));
        if (f==7) {
            assert(w.nv && m[3]==10 && m[1]==u.nv_scale_offset[e]);
            assert(((float *)b[6].contents)[272+e]==u.nv_outer[e]);
            assert(!memcmp((uint8_t *)b[5].contents+m[1],sl->scales->data+m[1],32));
        } else {
            assert(m[3]==(unsigned)fmt->rtr_slot);
            assert(!memcmp((uint16_t *)b[2].contents+m[1],u.scales+u.scale_offset[e],32));
            unsigned bit=m[2]*32;
            for (unsigned j=0;j<n;j++) {
                bit-=fmt->widths[j%fmt->period];
                assert(bits[m[3]*n+j]==bit);
            }
            assert(!bit);
        }
    }
    for (unsigned i=0;i<view->count;i++) {
        const expert_fallback_slab *s=&view->slabs[i];
        unsigned slot=inkling_format_get(s->fid)->rtr_slot;
        assert(!memcmp((uint16_t *)b[3].contents+4096*slot,s->lut->data,8192));
    }
    uint32_t saved=side->loc[0];
    side->loc[0]=UINT32_MAX;
    assert(!load_whole(dev,side,view,n));
    side->loc[0]=saved;
    unsigned mask=u.format_mask;
    unified_moe_free(&u);
    return mask;
}

static void synthetic(void) {
    int16_t map[128][2]={0};
    uint8_t codes[2*2*20*4]={0}, scales[8]={0}, lut[8192]={0};
    tensor tensors[]={
        {.name="gu_map",.dtype="<i2",.rank=2,.shape={128,2},.bytes=sizeof(map),.data=(void *)map},
        {.name="gu_rtr5_codes",.dtype="<u4",.rank=3,.shape={2,2,20},.bytes=sizeof(codes),.data=codes},
        {.name="gu_rtr5_scales",.dtype="<f2",.rank=2,.shape={2,2},.bytes=8,.data=scales},
        {.name="dn_map",.dtype="<i2",.rank=2,.shape={128,2},.bytes=sizeof(map),.data=(void *)map},
        {.name="dn_rtr5_codes",.dtype="<u4",.rank=3,.shape={2,2,20},.bytes=sizeof(codes),.data=codes},
        {.name="dn_rtr5_scales",.dtype="<f2",.rank=2,.shape={2,2},.bytes=8,.data=scales},
        {.name="rtr5",.dtype="<f2",.rank=1,.shape={4096},.bytes=8192,.data=lut},
    };
    for (unsigned i=0;i<128;i++) { map[i][0]=13; map[i][1]=i%2; }
    checkpoint_part p={.weights={tensors,7}};
    expert_init ex={0};
    expert_fallback_view view={0};
    unified_moe_layout u={0};
    assert(expert_init_load(&ex,&p,128) && expert_fallback_bind(&view,&ex,&p));
    assert(view.dn.count==1 && view.dn.slabs[0].lut==tensors+6);
    assert(unified_moe_init(&u,&ex.gu,2,128) && u.code_offset[1]==40 && u.scale_offset[1]==2);
    assert(!unified_moe_init(&u,&ex.gu,2,256) && u.code_offset[1]==40);
    map[0][0]=14;
    assert(!expert_init_load(&ex,&p,128) && ex.gu.fid[0]==13);
    map[0][0]=13; map[0][1]=2;
    assert(!expert_init_load(&ex,&p,128));
    unified_moe_free(&u);
    expert_init_free(&ex);
}

int main(int argc,char **argv) {
    if (argc==1) { synthetic(); puts(packed_moe_region_source); return 0; }
    model_weights m={0};
    assert(model_weights_load(&m,argv[1]) && m.count==24);
    unsigned mask=0;
    for (size_t i=0;i<m.count;i++) @autoreleasepool {
        expert_init ex={0};
        expert_fallback_view view={0};
        assert(expert_init_load(&ex,m.layers[i].packed,128));
        assert(expert_fallback_bind(&view,&ex,m.luts));
        mask|=check_side(&ex.gu,&view.gu,2304);
        mask|=check_side(&ex.dn,&view.dn,1152);
        expert_init_free(&ex);
    }
    assert(mask&(1u<<8));
    if (tensor_store_find(&m.luts->weights,"rtr5")) assert(mask==0x3ff8u);
    model_weights_free(&m);
    printf("24 layers: expert format mask %#x\n",mask);
    return 0;
}
