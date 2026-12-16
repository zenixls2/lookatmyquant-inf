"""Exercise the real native cache against host-backed mock Metal buffers."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class GDNCache(unittest.TestCase):
    def test_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'cache'
            subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            '-DNATIVE_QWEN4_GDN_PARITY=1',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_gdn_cache.m', 'native_qwen4_gdn_chain.c',
                            '-x', 'objective-c', '-', '-o', exe],
                           cwd=Path(__file__).resolve().parent, input=MOCK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=20)


MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_gdn_chain.h"
#include <assert.h>
static unsigned calls,live,fail;
extern int native_qwen4_gdn_snapshot(native_qwen4_gdn_cache *,void **);
static float history[2][24576],state[2][524288];
@interface Buf:NSObject
@property void *contents;
@property NSUInteger length;
@property id device;
@end
@implementation Buf
-(MTLStorageMode)storageMode { return MTLStorageModeShared; }
-(MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
-(void)dealloc { free(_contents); --live; }
@end
@interface Device:NSObject
@end
@implementation Device
-(NSUInteger)maxBufferLength { return 1<<24; }
-(id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(o==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++calls==fail) return nil;
    Buf *b=[Buf new]; ++live;
    b.length=n; b.device=self; b.contents=malloc(n);
    assert(b.contents);
    memset(b.contents,0xff,n);
    return b;
}
@end
static float *ptr(void *b) { return ((__bridge Buf *)b).contents; }
static char m[16];
static int stage,stop;
int native_qwen4_gdn_pre_encode(native_qwen4_gdn_pre *s,void *cb,void *q,void *in,
                               void *conv,void *out,void *next) {
    assert((void *)s==m && cb==m+3 && q==m+4 && conv==m+8 && out==m+12);
    assert(stage==0 && ptr(in)[0]==0 && in!=next);
    ptr(next)[0]=1;
    return ++stage!=stop;
}
int native_qwen4_gdn_step_encode(native_qwen4_gdn_step *s,void *cb,void *x,void *a,void *b,
                                void *exp,void *dt,void *in,void *y,void *next) {
    assert((void *)s==m+1 && cb==m+3 && x==m+12 && a==m+6 && b==m+7);
    assert(stage==1 && exp==m+9 && dt==m+10 && y==m+13 && in!=next && ptr(in)[0]==0);
    ptr(next)[0]=2;
    return ++stage!=stop;
}
int native_qwen4_gdn_post_encode(native_qwen4_gdn_post *s,void *cb,void *y,void *z,void *w,void *out) {
    assert((void *)s==m+2 && cb==m+3 && y==m+13 && z==m+5 && w==m+11 && out==m+14);
    assert(stage==2);
    return ++stage!=stop;
}
int native_qwen4_gdn_post_bf16_encode(native_qwen4_gdn_post *s,void *cb,void *y,void *z,void *w,void *out) {
    assert(out==m+15);
    return native_qwen4_gdn_post_encode(s,cb,y,z,w,m+14);
}
int main(void) {
    @autoreleasepool {
        Device *d=[Device new];
        void *dev=(__bridge void *)d;
        size_t budget=native_qwen4_gdn_cache_bytes();
        assert(budget==131727360);
        assert(!native_qwen4_gdn_cache_create(dev,budget-1) && calls==0);
        fail=7;
        assert(!native_qwen4_gdn_cache_create(dev,budget) && !live);
        calls=fail=0;
        native_qwen4_gdn_cache *c=native_qwen4_gdn_cache_create(dev,budget);
        assert(c && live==120);
        native_qwen4_gdn_chain chain={c,(void *)m,(void *)(m+1),(void *)(m+2),m+12,m+13};
        native_qwen4_gdn_inputs p={m+4,m+5,m+6,m+7,m+8,m+9,m+10,m+11};
        assert(!native_qwen4_gdn_chain_encode(&chain,m+3,0,0,&p,p.z));
        for (stop=1;stop<=4;stop++) {
            stage=0;
            assert(native_qwen4_gdn_chain_encode(&chain,m+3,0,0,&p,m+14)==(stop==4));
            assert(stage==(stop==4?3:stop));
            assert(native_qwen4_gdn_cache_finish(c,0,0));
        }
        stage=0;
        assert(native_qwen4_gdn_chain_bf16_encode(&chain,m+3,0,0,&p,m+15) && stage==3);
        assert(native_qwen4_gdn_cache_finish(c,0,0));
        native_qwen4_gdn_buffers v;
        for (unsigned pos=0;pos<3;pos++) {
            assert(!native_qwen4_gdn_cache_next(c,pos+1,0,&v));
            assert(!native_qwen4_gdn_cache_next(c,pos,1,&v));
            for (unsigned attempt=0;attempt<3;attempt++) {
                for (unsigned layer=0;layer<40;layer++) {
                    if (layer%4==3) {
                        assert(!native_qwen4_gdn_cache_next(c,pos,layer,&v));
                        continue;
                    }
                    assert(native_qwen4_gdn_cache_next(c,pos,layer,&v));
                    assert(!native_qwen4_gdn_cache_next(c,pos,layer,&v));
                    assert(ptr(v.conv_in)[24575]==(pos?pos*100+layer:0));
                    assert(ptr(v.rec_in)[524287]==(pos?pos*100+layer+1:0));
                    ptr(v.conv_out)[24575]=attempt==2?(pos+1)*100+layer:999;
                    ptr(v.rec_out)[524287]=attempt==2?(pos+1)*100+layer+1:999;
                    if (!attempt && layer==5) break;
                }
                assert(!native_qwen4_gdn_cache_finish(c,pos+1,1));
                void *row[16]={[8]=history[0],[9]=state[0],[13]=history[1],[14]=state[1]};
                assert(native_qwen4_gdn_snapshot(c,row)==(attempt!=0));
                if (attempt) {
                    assert(history[0][24575]==pos*100);
                    assert(state[0][524287]==(pos?pos*100+1:0));
                    assert(history[1][24575]==(attempt==2?(pos+1)*100:999));
                    assert(state[1][524287]==(attempt==2?(pos+1)*100+1:999));
                }
                if (!attempt) assert(!native_qwen4_gdn_cache_finish(c,pos,1));
                assert(native_qwen4_gdn_cache_finish(c,pos,attempt==2));
            }
        }
        native_qwen4_gdn_cache_destroy(c);
        assert(calls==120 && !live);
    }
}
'''
