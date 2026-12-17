#import <Metal/Metal.h>
#include "native_qwen4_vocab.h"
#include <assert.h>
#include <math.h>

enum { V=NATIVE_QWEN4_VOCAB_SIZE };
typedef struct { float score; unsigned token; } Winner;
@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSMutableData *data;
@property(nonatomic,copy) NSString *name;
@property NSUInteger maxTotalThreadsPerThreadgroup,threadExecutionWidth;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@end

static Mock *buffers[5];
static unsigned pass,bound,fail_at;
static void *arg(unsigned i) { return (__bridge void *)buffers[i]; }
static Winner best(Winner a,Winner b) {
    return b.score>a.score || (a.score==b.score && b.token<a.token) ? b : a;
}

@implementation Mock
- (NSUInteger)length { return _data.length; }
- (void *)contents { return _data.mutableBytes; }
- (id)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(source.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)err {
    assert(err);
    Mock *p=[Mock new];
    p.device=self;
    p.name=name;
    p.threadExecutionWidth=32;
    p.maxTotalThreadsPerThreadgroup=256;
    return p;
}
- (id)buffer:(NSUInteger)i length:(NSUInteger)n {
    Mock *b=buffers[i]=[Mock new];
    b.device=self;
    b.hazardTrackingMode=MTLHazardTrackingModeTracked;
    b.storageMode=i==3 ? MTLStorageModePrivate : MTLStorageModeShared;
    b.data=[NSMutableData dataWithLength:n];
    return b;
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(n==4*V && o==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    Mock *b=[self buffer:1 length:n];
    memcpy(b.contents,p,n);
    return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(n==970*sizeof(Winner) && o==(MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked));
    return [self buffer:3 length:n];
}
- (id)computeCommandEncoder {
    assert(pass<2);
    bound=0;
    return fail_at==pass+1 ? nil : self;
}
- (void)setComputePipelineState:(Mock *)pipe {
    assert([pipe.name isEqual:pass ? @"qwen4_vocab_greedy" : @"qwen4_vocab_permute"]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    assert(!off && i==bound++ && i<(pass ? 2u : 4u) && b==buffers[3*pass+i]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width==(pass ? 1 : 970) && t.width==256 && bound==(pass ? 2 : 4));
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    Winner *groups=buffers[3].contents;
    if (!pass) {
        unsigned *inv=buffers[1].contents;
        float *packed=buffers[0].contents,*out=buffers[2].contents;
        for (unsigned i=0;i<V;++i) {
            assert(inv[i]<V);
            out[i]=packed[inv[i]];
            Winner w={out[i],i};
            groups[i/256]=i%256 ? best(groups[i/256],w) : w;
        }
    } else {
        Winner w=groups[0];
        for (unsigned i=1;i<970;++i) w=best(w,groups[i]);
        *(int *)buffers[4].contents=w.token;
    }
}
- (void)endEncoding { ++pass; }
@end

int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==3);
        Mock *dev=[Mock new],*cb=[Mock new];
        cb.device=dev;
        void *command=(__bridge void *)cb;
        char error[256]={0};
        native_qwen4_vocab *s=native_qwen4_vocab_create((__bridge void *)dev,
            argv[1],"mock",error,sizeof(error));
        if (!strcmp(argv[2],"invalid")) {
            assert(!s && error[0] && !buffers[1]);
            return 0;
        }
        assert(s);
        NSData *order=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
        assert(order.length==V*4);
        const unsigned *ids=order.bytes;
        float *packed=[[dev buffer:0 length:4*V] contents];
        float *out=[[dev buffer:2 length:4*V] contents];
        int *token=[[dev buffer:4 length:4] contents];
        assert(!native_qwen4_vocab_encode(s,command,arg(0),arg(0),arg(4)));
        buffers[4].data.length=3;
        assert(!native_qwen4_vocab_encode(s,command,arg(0),arg(2),arg(4)));
        buffers[4].data.length=4;
        token=buffers[4].contents;
        buffers[0].gpuAddress=32;
        buffers[2].gpuAddress=36;
        assert(!native_qwen4_vocab_encode(s,command,arg(0),arg(2),arg(4)));
        buffers[2].gpuAddress=0;
        assert(pass==0);
        for (unsigned i=0;i<V;++i) packed[i]=-(float)i;
        assert(native_qwen4_vocab_encode(s,command,arg(0),arg(2),arg(4)));
        assert(pass==2 && *token==(int)ids[0]);
        for (unsigned i=0;i<V;++i) assert(out[ids[i]]==packed[i]);
        assert(ids[0]>0);
        for (unsigned i=0;i<V;++i) if (ids[i]==0) packed[i]=0.0f;
        pass=0;
        assert(native_qwen4_vocab_encode(s,command,arg(0),arg(2),arg(4)));
        assert(pass==2 && *token==0);
        for (unsigned i=0;i<V;++i) packed[i]=-INFINITY;
        pass=0;
        *token=-1;
        assert(native_qwen4_vocab_encode(s,command,arg(0),arg(2),arg(4)));
        assert(pass==2 && *token==0);
        pass=0;
        fail_at=2;
        assert(!native_qwen4_vocab_encode(s,command,arg(0),arg(2),arg(4)) && pass==1);
        native_qwen4_vocab_destroy(s);
    }
}
