#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_project.h"
#include <assert.h>

// Only the small metadata buffers are CPU-readable. No Metal device is opened.
@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length, threadExecutionWidth, maxTotalThreadsPerThreadgroup;
@property MTLStorageMode storageMode;
@property void *contents;
@property unsigned starts, bindings, ends;
@property void **expected;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options
                     error:(NSError **)error {
    assert([source hasPrefix:@"// qwen4_project_v1"] && error);
    if (@available(macOS 15.0,*)) assert(options.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_project"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)error {
    assert(fn==self && error);
    return self;
}
- (id)computeCommandEncoder { ++_starts; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bindings++ && i<16 && !offset && (__bridge void *)b==_expected[i]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==16 && g.width==160 && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        const char *source="// qwen4_project_v1 512 16\n";
        char err[64];
        d.maxTotalThreadsPerThreadgroup=256;
        assert(!native_qwen4_project_create(dev,source,err,sizeof(err)) && err[0]);
        d.threadExecutionWidth=32;
        assert(!native_qwen4_project_create(dev,"bad",NULL,0));
        native_qwen4_project *p=native_qwen4_project_create(dev,source,NULL,0);
        assert(p);
        Mock *b[16];
        void *args[16];
        d.expected=args;
        for (unsigned i=0;i<16;++i) {
            b[i]=[Mock new];
            b[i].device=d;
            b[i].length=4;
            args[i]=(__bridge void *)b[i];
        }
        uint32_t meta[]={2048,2,2,160}, ids[]={0,0}, fid=4, code=0, scale=131072;
        b[14].contents=meta; b[14].length=sizeof(meta);
        b[13].contents=ids; b[13].length=sizeof(ids);
        b[3].contents=&fid; b[4].contents=&code; b[5].contents=&scale;
        b[0].length=1024;
        b[1].length=262144+4096;
        args[2]=args[1];
        b[10].length=65536;
        b[15].length=16384;
#define ENCODE() native_qwen4_project_encode(p,dev,args,args[15],160)
        for (unsigned i=0;i<16;++i) {
            void *saved=args[i];
            args[i]=NULL;
            assert(!ENCODE());
            args[i]=saved;
        }
        for (unsigned i=0;i<16;++i) {
            if (i==2 || (i>=6 && i<=12 && i!=10)) continue;
            --b[i].length;
            assert(!ENCODE());
            ++b[i].length;
        }
        meta[1]=9; assert(!ENCODE()); meta[1]=2;
        meta[2]=0; assert(!ENCODE()); meta[2]=2;
        meta[3]=1; assert(!ENCODE()); meta[3]=160;
        ids[1]=1; assert(!ENCODE()); ids[1]=0;
        code=UINT32_MAX; assert(!ENCODE()); code=0;
        fid=3; assert(!ENCODE()); fid=4;
        b[14].storageMode=MTLStorageModePrivate; assert(!ENCODE());
        b[14].storageMode=MTLStorageModeShared;
        b[1].device=nil; assert(!ENCODE()); b[1].device=d;
        assert(!native_qwen4_project_encode(p,dev,args,args[1],160));
        assert(!d.starts);
        assert(ENCODE() && d.starts==1 && d.ends==1);
        native_qwen4_project_destroy(p);
    }
    return 0;
}
