"""Offline layer setup with fake Metal handles and instrumented store/bank APIs."""
import subprocess
import tempfile
import unittest
from pathlib import Path


MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_layers_init.h"
#include "native_qwen4_attention_setup.h"
#include "native_qwen4_shared_luts.h"
#include <assert.h>

static int live,buffers,encoded,committed,waited,finished,mode;
static void *alloc_handle(void) { live++; return malloc(1); }
#define DESTROY(t) void t##_destroy(t *p){ if(p){ --live;free(p); } }
@interface Fake:NSObject
@property NSUInteger length;
@end
@implementation Fake
-(id)device{return self;}
-(id)newLibraryWithURL:(NSURL *)url error:(NSError **)e {
    assert(([@[@"qwen4_attn_lm5.metallib",@"qwen4_shared_lm5_t1.metallib",
              @"qwen4_rope.metallib"] containsObject:url.lastPathComponent]));
    return self;
}
-(id)newFunctionWithName:(NSString *)name {assert([name isEqual:@"qwen4_rope"]);return self;}
-(id)newComputePipelineStateWithFunction:(id)f error:(NSError **)e{return self;}
-(id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(o==MTLResourceHazardTrackingModeTracked);
    Fake *b=[Fake new];b.length=n;buffers++;return b;
}
-(void)dealloc {if(_length) buffers--;}
-(id)commandBuffer {return self;}
-(void)commit {assert(encoded==7); committed++;}
-(void)waitUntilCompleted {assert(committed==1);waited++;}
-(MTLCommandBufferStatus)status {
    return mode==1?MTLCommandBufferStatusError:MTLCommandBufferStatusCompleted;
}
-(NSError *)error {return nil;}
@end
static NSUInteger length(void *b){return ((__bridge Fake *)b).length;}
#define STORE(t) \
t##_index *t##_index_open(const char *root,size_t layers){assert(layers==40);return alloc_handle();} \
t##_store *t##_store_create(void *dev,const t##_index *i,size_t layers,size_t budget){ \
    assert(i && layers==40);return alloc_handle();} \
DESTROY(t##_index) DESTROY(t##_store)
STORE(native_qwen4_attn)
STORE(native_qwen4_shared)
native_qwen4_gdn_index *native_qwen4_gdn_index_open(const char *root){return alloc_handle();}
native_qwen4_gdn_store *native_qwen4_gdn_store_create(void *dev,const native_qwen4_gdn_index *i,
    size_t b,const char *src,char *err,size_t n){assert(src && i);return alloc_handle();}
DESTROY(native_qwen4_gdn_index)
DESTROY(native_qwen4_gdn_store)
#define PIPE(t) \
t *t##_create(void *d,const char *text,char *err,size_t n){assert(text);return alloc_handle();} \
DESTROY(t)
PIPE(native_qwen4_shared_luts)
PIPE(native_qwen4_shared_post)
PIPE(native_qwen4_gu_input)
PIPE(native_qwen4_gdn_pre)
PIPE(native_qwen4_gdn_post)
PIPE(native_qwen4_gdn_step)
native_qwen4_gu_input *native_qwen4_attn_out_input_create(void *d,const char *text,char *err,size_t n){
    assert(text);return alloc_handle();
}
native_qwen4_attn_bridge *native_qwen4_attn_bridge_create(void *d,const char *text){
    assert(text);return alloc_handle();
}
native_qwen4_full_attention *native_qwen4_full_attention_create(void *d,const char *text){
    assert(text);return alloc_handle();
}
native_qwen4_attn_lm5 *native_qwen4_attn_lm5_create(void *lib,char *err,size_t n){
    assert(lib);return alloc_handle();
}
DESTROY(native_qwen4_attn_bridge)
DESTROY(native_qwen4_full_attention)
DESTROY(native_qwen4_attn_lm5)
int native_qwen4_shared_luts_encode(native_qwen4_shared_luts *s,void *cmd,
    const native_qwen4_shared_store *st,const native_qwen4_shared_lut_buffers *out){
    assert(length(out->lm6)==128 && length(out->lm8)==512 &&
           length(out->rtr3)==8192 && length(out->rtr4)==8192);
    encoded|=1;return 1;
}
int native_qwen4_rope_encode(void *p,void *cmd,unsigned cap,void *c,void *s){
    assert(cap==19 && c!=s && length(c)==128*cap && length(s)==128*cap);
    encoded|=2;return 1;
}
int native_qwen4_gdn_store_encode(native_qwen4_gdn_store *s,void *cmd){
    encoded|=4;return mode!=2;
}
int native_qwen4_gdn_store_finish(native_qwen4_gdn_store *s){
    assert(waited==1 && mode!=1);finished++;return 1;
}
native_qwen4_shared_runtime *native_qwen4_shared_runtime_create(void *device,
    const native_qwen4_shared_store *st,size_t count,const native_qwen4_shared_pack_luts *l,
    const native_qwen4_shared_sources *src,size_t b,char *err,size_t n){
    assert(finished==1 && count==40 && length(l->lm6)==128 && src->lm5_library);
    assert(!strcmp(src->dense(src->context,2048,12,2),"shared"));
    return alloc_handle();
}
native_qwen4_attn_bank *native_qwen4_attn_bank_create(void *device,
    const native_qwen4_attn_store *st,size_t count,const native_qwen4_shared_pack_luts *l,
    native_qwen4_attn_source_fn fn,void *ctx,size_t b,char *err,size_t n){
    assert(finished==1 && count==40 && length(l->rtr4)==8192);
    if(mode==3){assert(!fn(ctx,2048,512,99));return NULL;}
    assert(!strcmp(fn(ctx,4096,2048,8),"attn"));return alloc_handle();
}
DESTROY(native_qwen4_shared_runtime)
DESTROY(native_qwen4_attn_bank)
int native_qwen4_attention_setup_bind(native_qwen4_workspace *w,const native_qwen4_attention_setup *a){
    assert(a->bank && a->gdn && a->rotation && a->out_rotation && a->lm5 && a->post &&
           a->bridge && a->pre && a->step && a->gdn_post && a->full && a->cosine && a->sine);
    w->full[9].cosine=a->cosine;return mode!=4;
}
int main(int argc,char **argv){
    Fake *dev=[Fake new];void *d=(__bridge void *)dev;
    for(mode=0;mode<=4;mode++){
        native_qwen4_workspace w={0};w.decode.capacity=19;
        encoded=committed=waited=finished=0;
        char err[128];
        native_qwen4_layers_init *s=native_qwen4_layers_init_create(d,d,"root",argv[1],&w,err,sizeof(err));
        if(mode==0){
            assert(s && !*err && w.decode.shared && buffers==2 && length(w.full[9].cosine)==19*128);
        }else{
            assert(!s && *err && !w.decode.shared);
            if(mode==2) assert(!committed);
            if(mode==3) assert(strstr(err,"attn_2048_512_99.metal"));
        }
        native_qwen4_layers_init_destroy(s);
        assert(!live && !buffers);
    }
}
'''


class LayersInit(unittest.TestCase):
    def test_lifecycle(self):
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for src in root.glob('qwen4_*.metal'):
                (directory / src.name).symlink_to(src)
            (directory / 'shared_2048_12_2.metal').write_text('shared')
            (directory / 'attn_4096_2048_8.metal').write_text('attn')
            exe = directory / 'test'
            subprocess.run(['clang', '-O2', '-Wall', '-Werror', '-fobjc-arc', '-I.',
                            'native_qwen4_layers_init.m', '-x', 'objective-c', '-',
                            '-framework', 'Foundation', '-o', exe],
                           cwd=root, input=MOCK, text=True, check=True)
            subprocess.run([exe, directory], check=True)
