"""Offline failure injection at every routed boundary and at tail publication."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests import ROOT

MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_decode.h"
#include "native_qwen4_ple_ids.h"
#include <assert.h>
#include <string.h>
static unsigned h[100],pos,layer,commits,discarded,prediction=77;
static int fail,blocked,ple_pending,tail_error;
static native_qwen4_ple_ids history;
#define H(i) ((void*)&h[i])
@interface Queue : NSObject
@property MTLCommandBufferStatus status;
@end
@implementation Queue
-(id)device {return self;}
-(NSUInteger)length {return 4;}
-(void*)contents {return &prediction;}
-(MTLStorageMode)storageMode {return MTLStorageModeShared;}
-(MTLHazardTrackingMode)hazardTrackingMode {return MTLHazardTrackingModeTracked;}
-(id)commandBuffer {self.status=MTLCommandBufferStatusNotEnqueued;return self;}
-(void)commit {assert(layer==40); commits++;self.status=MTLCommandBufferStatusCommitted;}
-(void)waitUntilCompleted {self.status=tail_error?MTLCommandBufferStatusError:MTLCommandBufferStatusCompleted;}
@end
static int begin(void *ctx,unsigned p,unsigned t) {
    assert(ctx==&history && !ple_pending && p==pos);
    uint32_t ids[16]; layer=0;
    return ple_pending=native_qwen4_ple_ids_next(&history,p,t,ids);
}
static int finish(void *ctx,int accept) {
    assert(ple_pending && !blocked && pos==history.position+accept);
    assert(native_qwen4_ple_ids_finish(ctx,history.position,accept));
    ple_pending=0;
    return 1;
}
void *native_qwen4_router_store_layer(const native_qwen4_router_store *s,uint32_t i){
    return H(40+i);
}
int native_qwen4_prefix_encode(void *p,void *cmd,uint32_t i,void *x){
    native_qwen4_prefix *b=p;
    assert(b->token==history.token && b->position==pos && layer==i);
    if (cmd!=H(20)) {assert(i==39);layer++;return fail!=39;}
    return 1;
}
int native_qwen4_shared_runtime_encode(void *s,void *cmd,uint32_t i,void *x,void *shared){
    assert(s==H(9) && i==layer);return 1;
}
int native_qwen4_routed_moe_layer(native_qwen4_routed_moe *s,uint32_t i,
    const native_qwen4_moe_batch *b,void *gate,void *l,void *p,void *ids,
    native_qwen4_prefix_fn pre,void *pc,native_qwen4_shared_encode_fn sh,void *sc){
    assert(gate==H(40+i) && pre(pc,H(20),i,b->x) && sh(sc,H(20),i,b->x,b->shared));
    layer++;return fail!=(int)i;
}
int native_qwen4_routed_moe_drain(native_qwen4_routed_moe *s){return !blocked;}
int native_qwen4_token_cache_finish(native_qwen4_token_cache *c,unsigned p,int drained,int accept){
    assert(ple_pending && !blocked && p==pos && drained);
    if(accept){assert(layer==40); if(fail==41)return 0;pos++;}else discarded++;
    return 1;
}
int native_qwen4_tail_encode(const native_qwen4_tail *t,native_qwen4_prefix *p,void *cmd){
    assert(layer==40 && cmd==t->token);return fail!=40;
}
static int input(void*a,void*b,unsigned c,unsigned d,void*e,void*f,void*g){return 1;}
static int output(void*a,void*b,unsigned c,void*d,void*e){return 1;}
static int mixer(void*a,void*b,unsigned c,void*d,void*e,void*f,void*g){return 1;}
static int head(void*a,void*b,void*c,void*d){return 1;}
int main(void) {
    Queue *q=[Queue new]; void *queue=(__bridge void *)q;
    native_qwen4_ple_ids_init(&history);
    native_qwen4_prefix p={.cache=H(0),.moe_output=H(1)};
    native_qwen4_tail t={.token=queue,.head=head};
    native_qwen4_moe_batch m={.output=H(1)};
    native_qwen4_decode_bindings b={&p,&t,H(8),H(9),H(10),&m,queue,H(11),H(12),H(13),
        &history,begin,finish,2};
    assert(!native_qwen4_decode_create(&b));
    for(unsigned i=0;i<40;i++)p.layers[i]=(native_qwen4_prefix_layer){
        H(0),input,output,mixer,i%4==3?NULL:H(4),i%4==3?H(5):NULL};
    native_qwen4_decode *s=native_qwen4_decode_create(&b);
    assert(s);
    uint32_t next=999;
    for(fail=0;fail<=41;fail++){
        assert(!native_qwen4_decode_step(s,0,1,&next));
        assert(!ple_pending && !pos && next==999 && history.history[1]==248044);
    }
    assert(discarded==42 && commits==1);
    fail=-1;tail_error=1;
    assert(!native_qwen4_decode_step(s,0,2,&next));
    tail_error=0;prediction=NATIVE_QWEN4_VOCAB_SIZE;
    assert(!native_qwen4_decode_step(s,0,3,&next));
    prediction=77;
    assert(native_qwen4_decode_step(s,0,4,&next) && next==77 && history.history[1]==4);
    assert(!native_qwen4_decode_step(s,0,5,&next));
    fail=31;blocked=1;
    assert(!native_qwen4_decode_step(s,1,5,&next) && ple_pending);
    assert(!native_qwen4_decode_destroy(s) && !native_qwen4_decode_step(s,1,6,&next));
    blocked=0;fail=-1;
    assert(native_qwen4_decode_drain(s) && history.history[1]==4);
    assert(native_qwen4_decode_step(s,1,6,&next) && history.history[0]==4 && history.history[1]==6);
    assert(!native_qwen4_decode_step(s,2,7,&next) && native_qwen4_decode_destroy(s));
    pos=0;
    memset(&history,0,sizeof(history));
    s=native_qwen4_decode_create(&b);
    assert(s);
    fail=39;
    assert(!native_qwen4_decode_step(s,0,11,NULL) && !pos && !ple_pending);
    fail=40;tail_error=1;
    assert(!native_qwen4_decode_step(s,0,12,NULL) && !pos && !ple_pending);
    tail_error=0;
    assert(native_qwen4_decode_step(s,0,13,NULL) && history.history[1]==13);
    fail=-1;
    assert(native_qwen4_decode_step(s,1,14,&next) && next==77 && history.history[0]==13);
    assert(native_qwen4_decode_destroy(s));
}
'''


class Decode(unittest.TestCase):
    def test_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'test'
            subprocess.run(['clang', '-Wall', '-Werror', '-fobjc-arc', '-I.',
                            'native_qwen4_decode.m', 'native_qwen4_ple_ids.c',
                            '-x', 'objective-c', '-', '-framework', 'Foundation',
                            '-framework', 'Metal', '-o', exe], input=MOCK, text=True,
                           cwd=ROOT, check=True)
            subprocess.run([exe], check=True)
