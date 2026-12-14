"""Real pinned steering bytes, fake tracked buffers and PLE encoder calls."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_ple_runtime.h"
#include <assert.h>
#include <string.h>
static int stage,fail,live;
static unsigned convpos,convfinish,ids[16];
@interface Buffer : NSObject
@property void *contents;
@property NSUInteger length;
@end
@implementation Buffer
-(NSUInteger)maxBufferLength{return 4194304;}
-(id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opt {
    assert(opt==MTLResourceHazardTrackingModeTracked);
    Buffer *b=[Buffer new];b.contents=malloc(n);b.length=n;live++;return b;
}
-(void)dealloc {if(_contents){free(_contents);live--;}}
@end
native_qwen4_ple_lookup *native_qwen4_ple_lookup_create(void*d,const char*r,size_t b,
    const char*s,char*e,size_t n){assert(b==71608);return d;}
native_qwen4_ple_project *native_qwen4_ple_project_create(void*d,const char*r,size_t b,
    const char*s,char*e,size_t n){assert(b==8438784);return d;}
native_qwen4_ple_conv *native_qwen4_ple_conv_create(void*d,const char*s,char*e,size_t n){return d;}
void native_qwen4_ple_conv_destroy(native_qwen4_ple_conv*s){}
void native_qwen4_ple_lookup_destroy(native_qwen4_ple_lookup*s){}
void native_qwen4_ple_project_destroy(native_qwen4_ple_project*s){}
static size_t len(void *p){return ((__bridge Buffer*)p).length;}
int native_qwen4_ple_lookup_encode(native_qwen4_ple_lookup*s,void*c,const unsigned*a,void*y){
    assert(!stage && len(y)==4096);
    memcpy(ids,a,sizeof(ids));return ++stage!=fail;
}
int native_qwen4_ple_project_encode(void*s,void*c,void*x,void*k,void*v){
    assert(stage==1 && len(x)==4096 && len(k)==16384 && len(v)==4096 && v!=x);
    return ++stage!=fail;
}
int native_qwen4_ple_conv_encode(native_qwen4_ple_conv*s,void*c,unsigned pos,void*h,void*k,void*v,
    const native_qwen4_ple_conv_weights*w){
    assert(stage==2 && pos==convpos && len(w->conv1d)==65536 && len(w->norm_key)==16384);
    return ++stage!=fail;
}
int native_qwen4_ple_conv_finish(native_qwen4_ple_conv*s,unsigned p,int drained,int accept){
    assert(stage==3 && p==convpos && drained && fail!=3);
    convpos+=accept;convfinish++;return 1;
}
int main(int argc,char **argv){
    Buffer *device=[Buffer new];void *d=(__bridge void*)device;
    size_t n=NATIVE_QWEN4_PLE_RUNTIME_BYTES;
    assert(!native_qwen4_ple_runtime_create(d,argv[1],n-1,"a","b","c",NULL,0) && !live);
    @autoreleasepool {
        native_qwen4_ple_runtime *s=native_qwen4_ple_runtime_create(d,argv[1],n,"a","b","c",NULL,0);
        native_qwen4_workspace w={0};
        assert(s && native_qwen4_ple_runtime_bind(s,&w) && !native_qwen4_ple_runtime_bind(s,&w));
        assert(len(w.tail.norm_weight)==16384 && len(w.tail.down_weight)==4194304);
        unsigned prior[16];
        for(fail=0;fail<=5;fail++){
            stage=0;
            assert(w.decode.begin(s,0,123) && !w.decode.begin(s,0,123));
            if(fail){
                assert(w.blocks[1].ple(s,d,0,d)==(fail>3));
                if(fail==1)memcpy(prior,ids,sizeof(ids));
                else assert(!memcmp(prior,ids,sizeof(ids)));
            }
            assert(w.decode.finish(s,fail==5));
        }
        assert(convfinish==2 && convpos==1 && !w.decode.begin(s,0,123));
        assert(w.decode.begin(s,1,123));stage=0;
        assert(w.blocks[1].ple(s,d,1,d) && memcmp(ids,prior,sizeof(ids)));
        assert(w.decode.finish(s,1));
        printf("PLE+final mixer budget: %zu; retries, rollback and two accepts OK\n",n);
        native_qwen4_ple_runtime_destroy(s);
    }
    assert(!live);
}
'''


class Runtime(unittest.TestCase):
    @unittest.skipUnless(os.getenv('QWEN4_SPLIT_MODEL'), 'requires pinned steering')
    def test_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'test'
            subprocess.run(['clang', '-Wall', '-Werror', '-fobjc-arc', '-I.',
                            'native_qwen4_ple_runtime.m', 'native_qwen4_aux.m',
                            'native_qwen4_ple_ids.c', '-x', 'objective-c', '-',
                            '-framework', 'Foundation', '-framework', 'Metal', '-o', exe],
                           input=MOCK, text=True, cwd=Path(__file__).resolve().parent, check=True)
            subprocess.run([exe, os.environ['QWEN4_SPLIT_MODEL']], check=True)
