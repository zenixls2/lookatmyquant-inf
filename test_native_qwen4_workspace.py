"""Bounded allocation, live buffer lifetime and single-sequence scratch."""
import subprocess
import tempfile
import unittest
from pathlib import Path

MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_workspace.h"
#include "native_qwen4_attention_setup.h"
#include <assert.h>
static native_qwen4_attn_view views[40];
static unsigned configured,linear;
int native_qwen4_attn_bank_bind(const native_qwen4_attn_bank *bank,native_qwen4_attn_block *b){
    assert(configured==b->layer);
    native_qwen4_attn_view *v=&views[configured++];
    v->q_norm=&v->q_norm;v->k_norm=&v->k_norm;
    b->view=v;return 1;
}
int native_qwen4_gdn_store_bind(const native_qwen4_gdn_store *s,native_qwen4_attn_block *b,
                               native_qwen4_gdn_inputs *g){
    assert(b->layer%4!=3 && g==b->linear && g->qkv && g->z);
    linear++;return 1;
}
static size_t calls,live,total,fail;
@interface Fake : NSObject
@property NSUInteger length;
@property void *contents;
@end
@implementation Fake
-(MTLStorageMode)storageMode{return MTLStorageModeShared;}
-(NSUInteger)maxBufferLength{return 1<<20;}
-(id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opt {
    assert(opt==MTLResourceHazardTrackingModeTracked);
    if (++calls==fail) return nil;
    Fake *b=[Fake new]; b.contents=malloc(n); b.length=n;
    ++live; total+=n; return b;
}
-(void)dealloc {if(_contents){--live;free(_contents);}}
@end
int native_qwen4_attn_block_bind(native_qwen4_prefix_layer *dst,native_qwen4_attn_block *s) {
    if (s->layer==fail) return 0;
    *dst=(native_qwen4_prefix_layer){.context=s};
    return 1;
}
int main(void){
    Fake *device=[Fake new];
    void *d=(__bridge void *)device;
    size_t n=native_qwen4_workspace_bytes();
    assert(n>2*248320*4 && n<3*1024*1024);
    assert(!native_qwen4_workspace_create(d,n-1) && !calls);
    fail=29;
    @autoreleasepool {assert(!native_qwen4_workspace_create(d,n));}
    assert(!live);
    total=calls=0;fail=0;
    @autoreleasepool {
        native_qwen4_workspace *w=native_qwen4_workspace_create(d,n);
        assert(w && total==n && live==calls);
        native_qwen4_attention_setup a={d,d,d,d,d,d,d,d,d,d,d,d,d};
        assert(!native_qwen4_attention_setup_bind(w,&a) && !configured);
        a.sine=&a;
        assert(native_qwen4_attention_setup_bind(w,&a) && configured==40 && linear==30);
        assert(w->full[9].q_norm==views[39].q_norm && w->full[0].sine==&a);
        assert(w->prefix.moe_output==w->batch.output && w->decode.batch==&w->batch);
        assert(w->batch.cold->capacity==2 && w->batch.hot->slots!=w->batch.cold->slots);
        for(unsigned i=0,j=0;i<40;i++){
            native_qwen4_attn_block *b=w->blocks+i;
            assert(b->raw==w->blocks[0].raw && b->x!=w->batch.x);
            if (i%4==3) assert(!b->linear && b->full==&w->full[i/4]);
            else assert(!b->full && b->linear==&w->linear[j++]);
        }
        fail=39;assert(!native_qwen4_workspace_bind(w) && !w->prefix.layers[0].context);
        fail=40;assert(native_qwen4_workspace_bind(w) && w->prefix.layers[39].context==&w->blocks[39]);
        printf("%zu buffers, %zu bytes\n",calls,n);
        native_qwen4_workspace_destroy(w);
    }
    assert(!live);
}
'''


class Workspace(unittest.TestCase):
    def test_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'test'
            subprocess.run(['clang', '-Wall', '-Werror', '-fobjc-arc', '-I.',
                            'native_qwen4_workspace.m', 'native_qwen4_route_project.m',
                            'native_qwen4_attention_setup.m',
                            '-x', 'objective-c', '-', '-framework', 'Foundation', '-framework',
                            'Metal', '-Wl,-dead_strip', '-o', exe], input=MOCK, text=True,
                           cwd=Path(__file__).resolve().parent, check=True)
            subprocess.run([exe], check=True)
