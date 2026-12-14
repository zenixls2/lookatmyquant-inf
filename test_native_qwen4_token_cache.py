"""Run both real cache implementations with CPU-backed mock buffers."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class TokenCache(unittest.TestCase):
    def test_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'token_cache'
            subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_token_cache.m', 'native_qwen4_gdn_cache.m',
                            'native_qwen4_attention.c',
                            '-x', 'objective-c', '-', '-o', exe],
                           cwd=Path(__file__).resolve().parent, input=MOCK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=20)


MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_token_cache.h"
#include "native_qwen4_attention.h"
#include <assert.h>
#include <errno.h>

static unsigned calls,live,fail;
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
@property NSUInteger maxBufferLength;
@end
@implementation Device
-(id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(o==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++calls==fail) return nil;
    Buf *b=[Buf new]; ++live;
    b.device=self; b.length=n; b.contents=malloc(n);
    assert(b.contents);
    return b;
}
@end
static void *ptr(void *b) { return ((__bridge Buf *)b).contents; }

enum { Capacity=3 };
static void *kv[20];
static void attention(void *buffer,unsigned index,unsigned pos,int accept) {
    assert(buffer && ((__bridge Buf *)buffer).length==Capacity*1024);
    if (!kv[index]) {
        for (unsigned i=0;i<index;i++) assert(kv[i]!=buffer);
        kv[index]=buffer;
    }
    assert(kv[index]==buffer);
    uint16_t *data=ptr(buffer);
    for (unsigned i=0;i<pos*512;i++) assert(data[i]==index*2000+i);
    for (unsigned i=pos*512;i<(pos+1)*512;i++)
        data[i]=accept?index*2000+i:UINT16_MAX;
}

static char core;
static unsigned linear_count,full_count;
int native_qwen4_gdn_chain_reserved_encode(const native_qwen4_gdn_chain *chain,
    void *cmd,const native_qwen4_gdn_buffers *s,const native_qwen4_gdn_inputs *in,void *out) {
    assert(chain && cmd && in && out==&core);
    assert(s->rec_in && s->rec_out && s->conv_in && s->conv_out);
    assert(s->rec_in!=s->rec_out && s->conv_in!=s->conv_out);
    ++linear_count;
    return 1;
}
int native_qwen4_full_attention_encode(native_qwen4_full_attention *s,void *cmd,
    unsigned pos,const native_qwen4_full_io *io) {
    assert(s && cmd && pos==0 && io->keys && io->values && io->keys!=io->values);
    assert(io->output==&core);
    ++full_count;
    return 1;
}
int main(void) {
    @autoreleasepool {
        Device *d=[Device new];
        void *dev=(__bridge void *)d;
        size_t gdn=native_qwen4_gdn_cache_bytes();
        size_t budget=native_qwen4_token_cache_bytes(Capacity);
        assert(budget==gdn+20*3072);
        assert(native_qwen4_token_cache_bytes(1)==gdn+20480);
        assert(native_qwen4_token_cache_bytes(2048)==gdn+41943040);
        assert(!native_qwen4_token_cache_bytes(0));
        assert(!native_qwen4_token_cache_bytes(2049));
        d.maxBufferLength=1<<21;
        assert(!native_qwen4_token_cache_create(dev,0,SIZE_MAX) && errno==EINVAL);
        assert(!native_qwen4_token_cache_create(dev,2049,SIZE_MAX) && errno==EINVAL);
        assert(!native_qwen4_token_cache_create(NULL,Capacity,budget) && errno==EINVAL);
        assert(!native_qwen4_token_cache_create(dev,Capacity,budget-1) && errno==EFBIG);
        d.maxBufferLength--;
        assert(!native_qwen4_token_cache_create(dev,2048,SIZE_MAX) && errno==EFBIG);
        assert(!native_qwen4_token_cache_create(dev,Capacity,budget) && errno==EFBIG);
        assert(!calls);
        d.maxBufferLength++;
        fail=7;
        assert(!native_qwen4_token_cache_create(dev,Capacity,budget) && !live);
        calls=0; fail=140;
        assert(!native_qwen4_token_cache_create(dev,Capacity,budget) && !live);
        calls=fail=0;
        native_qwen4_token_cache *c=native_qwen4_token_cache_create(dev,Capacity,budget);
        assert(c && live==140);
        native_qwen4_gdn_chain chain={0};
        native_qwen4_gdn_inputs linear={0};
        native_qwen4_full_io full={0};
        for (unsigned l=0;l<40;l++) {
            assert(!native_qwen4_attention_encode(c,&chain,dev,dev,0,l,&linear,&full,&core));
            assert(native_qwen4_attention_encode(c,&chain,dev,dev,0,l,
                l%4==3?NULL:&linear,l%4==3?&full:NULL,&core));
            assert(!full.output && !full.keys && !full.values);
        }
        assert(linear_count==30 && full_count==10);
        assert(native_qwen4_token_cache_finish(c,0,1,0));
        native_qwen4_token_buffers b;
        for (unsigned pos=0;pos<Capacity;pos++) {
            for (unsigned attempt=0;attempt<3;attempt++) {
                int accept=attempt==2;
                unsigned count=attempt?40:39; /* all GDN layers but missing final K,V */
                for (unsigned l=0;l<count;l++) {
                    assert(!native_qwen4_token_cache_next(c,pos+1,l,&b));
                    assert(!native_qwen4_token_cache_next(c,pos,l+1,&b));
                    assert(!native_qwen4_token_cache_next(c,pos,l,NULL));
                    assert(native_qwen4_token_cache_next(c,pos,l,&b));
                    assert(!native_qwen4_token_cache_next(c,pos,l,&b));
                    if (l%4==3) {
                        assert(!b.gdn.conv_in && !b.gdn.conv_out && !b.gdn.rec_in && !b.gdn.rec_out);
                        attention(b.keys,2*(l/4),pos,accept);
                        attention(b.values,2*(l/4)+1,pos,accept);
                    } else {
                        assert(!b.keys && !b.values);
                        assert(*(float *)ptr(b.gdn.conv_in)==(pos?pos*100+l:0));
                        assert(*(float *)ptr(b.gdn.rec_in)==(pos?pos*100+l+1:0));
                        *(float *)ptr(b.gdn.conv_out)=accept?(pos+1)*100+l:999;
                        *(float *)ptr(b.gdn.rec_out)=accept?(pos+1)*100+l+1:999;
                    }
                }
                assert(!native_qwen4_token_cache_next(c,pos,40,&b));
                assert(!native_qwen4_token_cache_finish(c,pos+1,1,0));
                assert(!native_qwen4_token_cache_finish(c,pos,0,1));
                assert(!native_qwen4_token_cache_finish(c,pos,0,0));
                assert(!native_qwen4_token_cache_finish(c,pos,1,2));
                assert(!native_qwen4_token_cache_next(c,pos,0,&b));
                if (!attempt) assert(!native_qwen4_token_cache_finish(c,pos,1,1));
                assert(native_qwen4_token_cache_finish(c,pos,1,accept));
            }
        }
        assert(!native_qwen4_token_cache_next(c,Capacity,0,&b));
        assert(!native_qwen4_token_cache_next(c,0,0,&b));
        native_qwen4_token_cache_destroy(c);
        assert(!live && calls==140);
    }
}
'''
