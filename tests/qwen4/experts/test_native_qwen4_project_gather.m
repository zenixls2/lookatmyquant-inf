// CPU-only device and actual hot store. Capture compiler input for offline AIR.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#define main unused_store_test
#include "test_native_qwen4_hot_store.m"
#undef main
#pragma clang diagnostic pop
#include "native_qwen4_hot_encode.h"

static NSString *directory;
@implementation Buffer (Address)
- (uint64_t)gpuAddress { return (uintptr_t)self.contents; }
@end

@interface Recorder : NSObject
@property(strong) Device *device;
@property(copy) NSString *name;
@property unsigned step,rows,packets;
@property void *signs,*slab;
@end
@implementation Device (Pipeline)
- (id)newLibraryWithSource:(NSString *)text options:(id)opts error:(NSError **)err {
    if ([text hasPrefix:@"// qwen4_project_v1"]) {
        NSString *file=[text containsString:@"v1 512"]?@"dn.metal":@"gu.metal";
        assert([text writeToFile:[directory stringByAppendingPathComponent:file]
            atomically:YES encoding:NSUTF8StringEncoding error:err]);
    }
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    Recorder *p=[Recorder new];
    p.name=name;
    p.device=self;
    return p;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err { return fn; }
@end
@implementation Recorder
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusNotEnqueued; }
- (id)computeCommandEncoder { return self; }
- (void)setComputePipelineState:(Recorder *)p {
    if (_step==1 || _step==5) {
        assert([p.name isEqual:@"qwen4_gather"]);
        _packets=0;
    }
}
- (void)setBuffer:(Buffer *)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_step!=1 && _step!=5) return;
    if (i==1 || i==2) assert((__bridge void *)b==_slab && !o);
    if (i==3) {
        assert((__bridge void *)b==_signs && o==(_step==1?2048:5120));
        const q4_gather_binding *map=(void *)((uint8_t *)b.contents+o);
        assert(!map[8].format && map[9].format==4);
        assert(map[9].word==(_step==1?0:526464/4));
        assert(map[9].scale==(_step==1?524288/2:(526464+262144)/2));
    }
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)n atIndex:(NSUInteger)i {
    const uint32_t *p=bytes;
    if (_step==1 || _step==5) {
        assert(i==4 && n==4*((_rows+1)/2));
        _packets=n/4;
        for (unsigned j=0;j<_packets;++j) {
            unsigned b=2*j+1<_rows?2*j+1:255;
            assert(p[j]==(9u | (2*j<<8) | (b<<16)));
        }
    } else if (_step==7) {
        assert(n==4*_rows);
        for (unsigned j=0;j<_rows;++j) assert(p[j]==j*9);
    }
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (_step==1 || _step==5)
        assert(g.width==(_step==1?16:32) && g.height==_packets && t.width==256);
}
- (void)endEncoding { ++_step; }
@end

int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==4);
        directory=@(argv[1]);
        Device *d=[Device new];
        d.maxBufferLength=SLAB;
        void *dev=(__bridge void *)d;
        native_qwen4_hot_index index={0};
        FILE *file=fixture(index.layers,0);
        index.layers[0].dn.disabled=0;
        const size_t bytes=8192+(q4_device_mv_enabled()?3*Q4_ROTATE_MAP_BYTES:0);
        assert(!native_qwen4_hot_store_create(dev,&index,1,SLAB+bytes-1) && errno==EFBIG);
        native_qwen4_hot_store *store=native_qwen4_hot_store_create(dev,&index,1,SLAB+bytes);
        fclose(file);
        assert(store && native_qwen4_hot_store_stats(store)->sign_bytes==bytes);
        native_qwen4_cold_chain c={.groups=160};
        for (unsigned i=0;i<2;++i) {
            NSString *text=[NSString stringWithContentsOfFile:@(argv[2+i])
                encoding:NSUTF8StringEncoding error:NULL];
            native_qwen4_project *p=native_qwen4_project_create(dev,text.UTF8String,NULL,0);
            assert(p);
            if (i) c.dn=p; else c.gu=p;
        }
        c.rotate=native_qwen4_rotate_create(dev,"rotate",NULL,0);
        c.swiglu=native_qwen4_swiglu_create(dev,"swiglu",NULL,0);
        c.scatter=native_qwen4_scatter_create(dev,"scatter",NULL,0);
        native_qwen4_gu_input *gu=native_qwen4_gu_input_create(dev,"gu",NULL,0);
        Buffer * __attribute__((objc_precise_lifetime)) keep[15];
        void *p[10];
        native_qwen4_project_slot slot;
        for (unsigned i=0;i<15;++i) {
            keep[i]=[d newBufferWithLength:i<10?262144:32
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (i<10) p[i]=(__bridge void *)keep[i];
            else slot.buffers[i-10]=(__bridge void *)keep[i];
        }
        for (unsigned i=0;i<7;++i) c.gu_luts[i]=c.dn_luts[i]=p[9];
        native_qwen4_cold_scratch s={p[2],p[3],p[4],p[5],p[6],p[7]};
        native_qwen4_project_arena arena;
        assert(!native_qwen4_project_arena_init(&arena,&slot,1));
        uint32_t ids[32]={0},expected=0;
        for (unsigned rows=1;rows<=4;++rows) {
            if (!q4_gather_enabled(rows>1)) continue;
            for (unsigned j=0;j<rows;++j) { ids[j*9]=9; expected|=1u<<(j*9); }
            for (unsigned repeat=0;repeat<2;++repeat) {
                Recorder *cb=[Recorder new];
                cb.device=d; cb.rows=rows;
                cb.signs=native_qwen4_hot_store_layer(store,0)->gu_s_in;
                cb.slab=native_qwen4_hot_store_layer(store,0)->slab;
                uint32_t mask=0;
                assert(!native_qwen4_hot_encode(store,0,ids,8*rows,rows,gu,&c,&arena,
                    (__bridge void *)cb,p[0],p[1],&s,p[8],&mask));
                assert(mask==expected && cb.step==8 && !arena.used);
            }
        }
        native_qwen4_gu_input_destroy(gu);
        native_qwen4_project_destroy(c.gu);
        native_qwen4_project_destroy(c.dn);
        native_qwen4_rotate_destroy(c.rotate);
        native_qwen4_swiglu_destroy(c.swiglu);
        native_qwen4_scatter_destroy(c.scatter);
        native_qwen4_hot_store_destroy(store);
    }
}
