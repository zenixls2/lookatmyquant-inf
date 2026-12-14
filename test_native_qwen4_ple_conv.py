"""Layer 1 PLE: CPU-only arithmetic/encoder tests and offline Metal build."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent

MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_ple_conv.h"
#include <assert.h>

static unsigned char rows[NATIVE_QWEN4_PLE_CONV_BYTES];
@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSArray *buffers;
@property NSUInteger length, starts, ends, bound, oldest;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@end
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_ple_conv"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 512; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(n==sizeof(rows) && opts==MTLResourceHazardTrackingModeTracked);
    Mock *b=_buffers[7];
    b.storageMode=MTLStorageModeShared;
    b.contents=rows;
    memset(rows,0xff,n);
    return b;
}
- (id)computeCommandEncoder { ++_starts; _bound=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bound++ && !offset && b==_buffers[i]);
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==8 && n==4 && *(const uint32_t *)p==_oldest);
    ++_bound;
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==9 && g.width==4 && t.width==512);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        NSMutableArray *buffers=[NSMutableArray array];
        void *p[8];
        const size_t sizes[]={16384,16384,4096,16384,16384,16384,65536,sizeof(rows)};
        for (unsigned i=0;i<8;i++) {
            Mock *b=[Mock new];
            [buffers addObject:b];
            p[i]=(__bridge void *)b;
            b.device=d;
            b.length=sizes[i];
            b.gpuAddress=(i+1)*262144;
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        d.buffers=buffers;
        native_qwen4_ple_conv *s=native_qwen4_ple_conv_create(dev,"mock",NULL,0);
        assert(s);
        for (unsigned i=0;i<sizeof(rows);i++) assert(!rows[i]);
        native_qwen4_ple_conv_weights w={p[3],p[4],p[5],p[6]};
#define RUN(pos) native_qwen4_ple_conv_encode(s,dev,pos,p[0],p[1],p[2],&w)
        for (Mock *b in buffers) {
            --b.length; assert(!RUN(0)); ++b.length;
            b.device=nil; assert(!RUN(0)); b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeUntracked; assert(!RUN(0));
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        Mock *h=buffers[0], *k=buffers[1];
        h.gpuAddress=k.gpuAddress-h.length+2;
        assert(!RUN(0));
        h.gpuAddress-=2;
        h.storageMode=MTLStorageModeShared;
        h.contents=rows+sizeof(rows)-2;
        assert(!RUN(0));
        h.storageMode=MTLStorageModePrivate;
        assert(!d.starts);
        for (unsigned pos=0;pos<24;pos++) {
            d.oldest=pos%10;
            assert(!RUN(pos+1) && RUN(pos) && !RUN(pos));
            assert(!native_qwen4_ple_conv_finish(s,pos,0,1));
            assert(!native_qwen4_ple_conv_finish(s,pos,1,2));
            assert(!native_qwen4_ple_conv_finish(s,pos+1,1,1));
            assert(native_qwen4_ple_conv_finish(s,pos,1,0));
            assert(!native_qwen4_ple_conv_finish(s,pos,1,1));
            assert(RUN(pos) && native_qwen4_ple_conv_finish(s,pos,1,1));
        }
        assert(d.starts==48 && d.ends==48);
        native_qwen4_ple_conv_destroy(s);
    }
}
'''

# Execute the shader body on CPU with repeating four-channel fixtures. All
# 512 lanes then contribute identical values to each two-level reduction.
CPU = r'''
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
using uint = unsigned;
struct bfloat {
    float x;
    bfloat()=default;
    bfloat(float f) {
        uint u;
        memcpy(&u,&f,4);
        u=(u+32767+((u>>16)&1))&0xffff0000;
        memcpy(&x,&u,4);
    }
    operator float() const { return x; }
};
namespace metal {
    using std::max;
    using std::abs;
    float sign(float x) { return (x>0)-(x<0); }
    namespace precise {
        using std::sqrt;
        using std::exp;
        float rsqrt(float x) { return 1/sqrt(x); }
    }
}
#define device
#define kernel
#define threadgroup
#define constant const
#define threadgroup_barrier(x)
float simd_sum(float x) {
    static uint level;
    return x*((level++%2) ? 16 : 32);
}
#include "qwen4_ple_conv.metal"

float bf(float x) { return bfloat(x); }
int main() {
    static bfloat h[8192],k[8192],v[2048],nk[8192],nq[8192],nc[8192],w[32768],ring[81920];
    float committed[9][4][4]={};
    for (int step=0;step<24;++step) {
        // First attempt rejected; second attempt uses a different value.
        for (int attempt=0;attempt<2;++attempt) {
            float next[4][4];
            for (uint g=0;g<4;g++) {
                uint base=g*2048;
                float key=g==0 ? 0 : g==1 ? -1 : 1;
                float query=2;
                float kn=bf(key/std::sqrt(key*key+1e-6f)*1.25f);
                float qn=bf(query/std::sqrt(query*query+1e-6f)*0.75f);
                float score=kn*qn*std::sqrt(2048.f);
                float gate=1/(1+std::exp(-std::copysign(std::sqrt(std::abs(score)),score)));
                float gv[4],ss=0;
                for (uint j=0;j<4;++j) {
                    uint c=base+j;
                    k[c]=key; h[c]=query; nk[c]=0.25f; nq[c]=-0.25f;
                    nc[c]=0.125f*g;
                    v[j]=float((step+3*j)%11-5.f)*(attempt ? 0.25f : -1.f);
                    gv[j]=bf(gate*v[j]);
                    ss+=gv[j]*gv[j];
                    for (uint t=0;t<4;t++) w[4*c+t]=(1+t+j)*0.125f;
                }
                qwen4_ple_conv(h,k,v,nk,nq,nc,w,ring,step%10,base/4,0,0);
                for (uint j=0;j<4;j++) {
                    uint c=base+j;
                    next[g][j]=bf(gv[j]/std::sqrt(ss/4+1e-6f)*(1+nc[c]));
                    assert(ring[((step+9)%10)*8192+c]==next[g][j]);
                    float y=next[g][j]*w[4*c+3];
                    for (uint t=0;t<3;t++) y+=committed[t*3][g][j]*w[4*c+t];
                    float expected=bf(query+bf(gv[j]+bf(y/(1+std::exp(-y)))));
                    assert(h[c]==expected);
                }
            }
            if (attempt) {
                memmove(committed,committed+1,8*sizeof(next));
                memcpy(committed[8],next,sizeof(next));
            }
        }
    }
}
'''


class PLEConvTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'mock'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_ple_conv.m', '-x', 'objective-c', '-', '-o', exe],
                           input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'cpu'
            (Path(tmp) / 'metal_stdlib').touch()
            subprocess.run(['clang++', '-std=c++17', '-Wno-unknown-attributes',
                            '-I', tmp, '-x', 'c++', '-', '-o', exe],
                           input=CPU, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_metal(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', ROOT / 'qwen4_ple_conv.metal',
                            '-o', Path(tmp) / 'ple.air'], check=True)


if __name__ == '__main__':
    unittest.main()
