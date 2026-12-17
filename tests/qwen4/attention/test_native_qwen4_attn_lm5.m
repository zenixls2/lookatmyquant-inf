#import <Metal/Metal.h>
#include "native_qwen4_attn_lm5.h"
#include <assert.h>

static void *bindings[5];
static unsigned n,m,slot,starts,ends;
static BOOL fail_encoder;

@interface Fake : NSObject
@property(weak) id device;
@property NSUInteger length,threadExecutionWidth,maxTotalThreadsPerThreadgroup;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property uint64_t gpuAddress;
@property void *contents;
@end
@implementation Fake
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqual:@"qwen4_attn_lm5"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)error {
    assert(fn==self && error);
    return self;
}
- (id)computeCommandEncoder {
    ++starts;
    slot=0;
    return fail_encoder?nil:self;
}
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    assert(slot++==i && i<5 && !off && (__bridge void *)b==bindings[i]);
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)len atIndex:(NSUInteger)i {
    assert(slot++==5 && i==5 && len==4 && *(const uint32_t *)bytes==n/32);
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    unsigned tgs=m/32,splits=(160+tgs-1)/tgs;
    assert(slot++==6 && groups.width==m/8 && threads.width==32*splits);
    assert(groups.height==1 && groups.depth==1 && threads.height==1 && threads.depth==1);
}
- (void)endEncoding { assert(slot==7); ++ends; }
@end

int main(void) {
    @autoreleasepool {
        Fake *d=[Fake new];
        d.device=d;
        void *cmd=(__bridge void *)d;
        char error[128]={0};
#define CREATE native_qwen4_attn_lm5_create(cmd,error,sizeof(error))
        d.maxTotalThreadsPerThreadgroup=96;
        d.threadExecutionWidth=16;
        assert(!CREATE && *error);
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=95;
        assert(!CREATE);
        d.maxTotalThreadsPerThreadgroup=96;
        native_qwen4_attn_lm5 *s=CREATE;
        assert(s);
        Fake *b[5];
        for (unsigned i=0;i<5;++i) {
            b[i]=[Fake new];
            b[i].device=d;
            b[i].storageMode=MTLStorageModeShared;
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i].gpuAddress=(i+1)*0x1000000;
            b[i].contents=(void *)(uintptr_t)b[i].gpuAddress;
            bindings[i]=(__bridge void *)b[i];
        }
        const unsigned shapes[][3]={{2048,8192,0},{2048,8192,16},{2048,4096,16},{4096,2048,16}};
        for (unsigned j=0;j<4;++j) {
            n=shapes[j][0]; m=shapes[j][1];
            native_qwen4_shared_projection_view p={.format=NATIVE_QWEN4_SHARED_LM5,
                .m=m,.n=n,.lora_rank=shapes[j][2],.codes=bindings[1],.lut=bindings[2],
                .scales=bindings[3]};
            size_t bytes[]={2*n,m*n*5/8,128,2*m,4*m};
            for (unsigned i=0;i<5;++i) b[i].length=bytes[i];
#define RUN native_qwen4_attn_lm5_encode(s,cmd,&p,bindings[0],bindings[4])
            p.format=NATIVE_QWEN4_SHARED_LM6; assert(!RUN); p.format=NATIVE_QWEN4_SHARED_LM5;
            p.m=512; assert(!RUN); p.m=m;
            p.n=1024; assert(!RUN); p.n=n;
            p.row_scale=bindings[3]; assert(!RUN); p.row_scale=NULL;
            d.status=MTLCommandBufferStatusCommitted; assert(!RUN);
            d.status=MTLCommandBufferStatusNotEnqueued;
            for (unsigned i=0;i<5;++i) {
                b[i].length--; assert(!RUN); b[i].length++;
                if (i>0 && i<4) { b[i].length++; assert(!RUN); b[i].length--; }
                b[i].device=nil; assert(!RUN); b[i].device=d;
                b[i].hazardTrackingMode=MTLHazardTrackingModeUntracked; assert(!RUN);
                b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            }
            b[4].contents=(char *)b[1].contents+bytes[1]-4; assert(!RUN);
            b[4].contents=(void *)(uintptr_t)b[4].gpuAddress;
            b[4].gpuAddress=b[3].gpuAddress+16; assert(!RUN);
            b[4].gpuAddress=5*0x1000000;
            assert(starts==j);
            b[0].length=8192;
            b[4].length=32768;
            b[4].storageMode=MTLStorageModePrivate;
            assert(RUN && starts==j+1 && ends==starts);
            b[4].storageMode=MTLStorageModeShared;
            if (j==3) {
                fail_encoder=YES;
                assert(!RUN && starts==5 && ends==4);
            }
        }
        native_qwen4_attn_lm5_destroy(s);
        native_qwen4_attn_lm5_destroy(NULL);
    }
}
