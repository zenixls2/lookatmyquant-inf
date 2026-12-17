#import <Metal/Metal.h>
#include "native_qwen4_hc_block.h"
#include "native_qwen4_prefix.h"
#include <assert.h>

static native_qwen4_hc_block block;
static void *cmd,*hidden,*hyper,*x,*inj;
static unsigned step,fail;
static int advance(unsigned expected) {
    assert(++step==expected);
    return step!=fail;
}

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length;
@property uint64_t gpuAddress;
@property MTLHazardTrackingMode hazardTrackingMode;
@property BOOL copying,copied;
@end
@implementation Mock
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (id)blitCommandEncoder {
    assert(!_copying);
    _copying=advance(1);
    return _copying ? self : nil;
}
- (void)copyFromBuffer:(id)src sourceOffset:(NSUInteger)a toBuffer:(id)dst
    destinationOffset:(NSUInteger)b size:(NSUInteger)n {
    assert((__bridge void *)src==hidden && (__bridge void *)dst==hyper);
    assert(!a && !b && n==16384 && step==1);
    assert(_copying && !_copied);
    _copied=YES;
}
- (void)endEncoding {
    assert(step==1 && _copying && _copied);
    _copying=_copied=NO;
}
@end

#define CHECK() assert(s==block.mix && c==cmd)
int native_qwen4_hc_mix_norm_encode(native_qwen4_hc_mix *s,void *c,void *h,void *w,void *n) {
    CHECK();
    assert(!((__bridge Mock *)c).copying);
    assert(h==hyper && w==block.weight && n==block.norm);
    return advance(2);
}
static int project(void *ctx,void *c,unsigned layer,void *in,void *out,unsigned rows) {
    assert(ctx==&block && c==cmd && layer==39);
    if (rows==8192) {
        assert(in==block.mix_w && out==block.up);
        return advance(5);
    }
    assert(in==block.norm && out==block.down && rows==block.down_rows);
    return advance(3);
}
int native_qwen4_hc_mix_activate_encode(native_qwen4_hc_mix *s,void *c,void *d,void *w) {
    CHECK();
    assert(d==block.down && w==block.mix_w);
    return advance(4);
}
int native_qwen4_hc_mix_finish_encode(native_qwen4_hc_mix *s,void *c,void *n,void *u,void *y) {
    CHECK();
    assert(n==block.norm && u==block.up && y==x);
    return advance(6);
}
int native_qwen4_hc_mix_dense_encode(native_qwen4_hc_mix *s,void *c,
    native_qwen4_hc_dense_kind k,void *n,void *w,void *r) {
    CHECK();
    assert(k==NATIVE_QWEN4_HC_BLOCK_INJECT && n==block.norm);
    assert(w && w==block.inject_weight && r && r==block.raw);
    return advance(7);
}
int native_qwen4_hc_mix_inject_encode(native_qwen4_hc_mix *s,void *c,void *r,size_t off,void *i) {
    CHECK();
    assert(i==inj);
    if (block.down_rows==260) {
        assert(r==block.down && off==256);
        return advance(7);
    }
    assert(r==block.raw && !off);
    return advance(8);
}

int main(void) {
    @autoreleasepool {
        Mock *device=[Mock new];
        device.device=device;
        cmd=(__bridge void *)device;
        Mock *buffers[11] __attribute__((objc_precise_lifetime));
        void **slots[]={&hidden,&hyper,&x,&inj,&block.weight,&block.norm,
            &block.down,&block.mix_w,&block.up,&block.inject_weight,&block.raw};
        unsigned bytes[]={16384,16384,4096,8,16384,16384,520,512,16384,65536,8};
        for (unsigned i=0;i<11;i++) {
            Mock *b=buffers[i]=[Mock new];
            b.device=device;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            b.length=bytes[i];
            b.gpuAddress=(i+1)*65536;
            *slots[i]=(__bridge void *)b;
        }
        block.mix=(void *)&block;
        block.project_context=&block;
        block.down_project=block.up_project=project;
        native_qwen4_prefix_layer l={.context=&block,.mixer=native_qwen4_hc_block_encode};
#define RUN() l.mixer(l.context,cmd,39,hidden,x,hyper,inj)
        for (unsigned fused=0;fused<2;fused++) {
            block.down_rows=fused ? 260 : 256;
            if (fused) {
                assert(!RUN() && !step);
                block.inject_weight=block.raw=NULL;
            }
            buffers[6].length=2*block.down_rows;
            for (unsigned i=0;i<(fused ? 9 : 11);i++) {
                buffers[i].length--;
                assert(!RUN() && !step);
                buffers[i].length++;
                buffers[i].hazardTrackingMode=MTLHazardTrackingModeUntracked;
                assert(!RUN() && !step);
                buffers[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            }
            assert(!l.mixer(l.context,cmd,39,hidden,x,block.up,inj) && !step);
            if (@available(macOS 13.0,*)) {
                buffers[8].gpuAddress=buffers[1].gpuAddress+16383;
                assert(!RUN() && !step);
                buffers[8].gpuAddress=9*65536;
            }
            for (fail=0;fail<=8-fused;fail++) {
                assert(RUN()==(fail==0));
                assert(step==(fail ? fail : 8-fused));
                step=0;
            }
        }
    }
    return 0;
}
