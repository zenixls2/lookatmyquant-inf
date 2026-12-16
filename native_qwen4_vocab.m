#import <Metal/Metal.h>
#include "native_qwen4_vocab.h"
#include <stdio.h>
#include <stdlib.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

enum { V=NATIVE_QWEN4_VOCAB_SIZE, WIDTH=256, GROUPS=V/WIDTH };
_Static_assert(V==970*WIDTH,"update qwen4_vocab_greedy group count");

struct native_qwen4_vocab {
    __strong id<MTLComputePipelineState> permute,greedy;
    __strong id<MTLBuffer> inverse,scratch;
};

static BOOL integer(id x,uint64_t value) {
    return [x isKindOfClass:NSNumber.class] &&
        CFGetTypeID((__bridge CFTypeRef)x)==CFNumberGetTypeID() &&
        !CFNumberIsFloatType((__bridge CFNumberRef)x) && [x isEqual:@(value)];
}

static BOOL load_rows(FILE *f,NSArray *buckets,uint32_t *inverse) {
    uint64_t n;
    if (fread(&n,sizeof(n),1,f)!=1 || !n || n>8*1024*1024) return NO;
    NSMutableData *data=[NSMutableData dataWithLength:n];
    if (fread(data.mutableBytes,n,1,f)!=1 || fseeko(f,0,SEEK_END)) return NO;
    off_t end=ftello(f);
    if (end<(off_t)(8+n)) return NO;
    uint64_t payload=end-8-n;
    id header=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    if (![header isKindOfClass:NSDictionary.class]) return NO;

    // PackedQwen4LMHeadMLX: concatenate b{bucket}.rows in metadata order,
    // not the lexicographic order of tensor names in the safetensors file.
    memset(inverse,0xff,4*V);
    unsigned pos=0;
    NSMutableSet *seen=[NSMutableSet set];
    for (id b in buckets) {
        if (![b isKindOfClass:NSDictionary.class]) return NO;
        id key=b[@"bucket"],count=b[@"rows"];
        if (![key isKindOfClass:NSNumber.class] || ![count isKindOfClass:NSNumber.class]) return NO;
        unsigned k=[key unsignedIntValue],m=[count unsignedIntValue];
        if (!integer(key,k) || k>=buckets.count || [seen containsObject:key] ||
            !integer(count,m) || !m || m>V-pos) return NO;
        [seen addObject:key];
        id t=header[[NSString stringWithFormat:@"b%u.rows",k]];
        if (![t isKindOfClass:NSDictionary.class] || ![t[@"dtype"] isEqual:@"I32"]) return NO;
        id shape=t[@"shape"],offsets=t[@"data_offsets"];
        if (![shape isKindOfClass:NSArray.class] || [shape count]!=1 || !integer(shape[0],m) ||
            ![offsets isKindOfClass:NSArray.class] || [offsets count]!=2 ||
            ![offsets[0] isKindOfClass:NSNumber.class]) return NO;
        uint64_t start=[offsets[0] unsignedLongLongValue];
        if (!integer(offsets[0],start) || start>payload || 4*m>payload-start ||
            !integer(offsets[1],start+4*m) || fseeko(f,8+n+start,SEEK_SET)) return NO;
        NSMutableData *rows=[NSMutableData dataWithLength:4*m];
        if (fread(rows.mutableBytes,4,m,f)!=m) return NO;
        const uint32_t *ids=rows.bytes;
        for (unsigned j=0;j<m;++j) {
            unsigned token=ids[j];
            if (token>=V || inverse[token]!=UINT32_MAX) return NO;
            inverse[token]=pos++;
        }
    }
    return pos==V;
}

static NSData *inverse_map(NSString *root) {
    NSData *data=[NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:@"head_meta.json"]];
    if (!data.length) return nil;
    id meta=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    if (![meta isKindOfClass:NSDictionary.class]) return nil;
    NSArray *shape=meta[@"shape"],*buckets=meta[@"buckets"];
    if (![shape isKindOfClass:NSArray.class] || shape.count!=2 ||
        !integer(shape[0],V) || !integer(shape[1],2048) ||
        ![buckets isKindOfClass:NSArray.class] || buckets.count!=12) return nil;
    NSString *path=[root stringByAppendingPathComponent:@"head_packed.safetensors"];
    FILE *f=fopen(path.fileSystemRepresentation,"rb");
    if (!f) return nil;
    NSMutableData *inverse=[NSMutableData dataWithLength:4*V];
    BOOL ok=load_rows(f,buckets,inverse.mutableBytes);
    fclose(f);
    return ok ? inverse : nil;
}

native_qwen4_vocab *native_qwen4_vocab_create(void *device,const char *model_dir,
    const char *source,char *error,size_t error_bytes) {
    @autoreleasepool {
        if (!device || !model_dir || !source) return NULL;
        NSData *map=inverse_map([NSString stringWithUTF8String:model_dir]);
        if (!map) {
            if (error && error_bytes) snprintf(error,error_bytes,"invalid Qwen4 head metadata or row permutation");
            return NULL;
        }
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else return NULL;
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) return NULL;
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        NSString *names[]={@"qwen4_vocab_permute",@"qwen4_vocab_greedy"};
        id<MTLComputePipelineState> pipes[2];
        for (unsigned i=0;i<2;++i) {
            id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
            pipes[i]=fn ? [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (pipes[i].device!=dev || pipes[i].threadExecutionWidth!=32 ||
                pipes[i].maxTotalThreadsPerThreadgroup<WIDTH) {
                if (error && error_bytes) snprintf(error,error_bytes,"%s",
                    failure.localizedDescription.UTF8String ?: "unsupported Qwen4 vocab pipeline");
                return NULL;
            }
        }
        id<MTLBuffer> inverse=[dev newBufferWithBytes:map.bytes length:map.length
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        id<MTLBuffer> scratch=[dev newBufferWithLength:8*GROUPS
            options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
        if (!inverse || !scratch) return NULL;
        native_qwen4_vocab *s=calloc(1,sizeof(*s));
        if (s) {
            s->permute=pipes[0]; s->greedy=pipes[1];
            s->inverse=inverse; s->scratch=scratch;
        }
        return s;
    }
}

void native_qwen4_vocab_destroy(native_qwen4_vocab *s) {
    if (!s) return;
    s->permute=nil; s->greedy=nil;
    s->inverse=nil; s->scratch=nil;
    free(s);
}

static BOOL overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

int native_qwen4_vocab_encode(native_qwen4_vocab *s,void *command,
    void *packed,void *logits,void *token) {
    if (!s || !command) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->permute.device;
    if (cb.device!=dev) return 0;
    id<MTLBuffer> buffers[]={(__bridge id<MTLBuffer>)packed,s->inverse,
        (__bridge id<MTLBuffer>)logits,s->scratch,(__bridge id<MTLBuffer>)token};
    size_t bytes[]={4*V,4*V,4*V,8*GROUPS,4};
    uint64_t host[5]={0},gpu[5]={0};
    for (unsigned i=0;i<5;++i) {
        id<MTLBuffer> b=buffers[i];
        if (b.device!=dev || b.length<bytes[i] ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=b.gpuAddress;
        if (b.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)b.contents;
            if (!host[i]) return 0;
        } else if (b.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;++j)
            if (b==buffers[j] || overlap(host[i],host[j],b.length,buffers[j].length) ||
                overlap(gpu[i],gpu[j],b.length,buffers[j].length)) return 0;
    }
    for (unsigned pass=0;pass<2;++pass) {
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:pass ? s->greedy : s->permute];
        for (unsigned i=0;i<(pass ? 2 : 4);++i)
            [enc setBuffer:buffers[3*pass+i] offset:0 atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(pass ? 1 : GROUPS,1,1)
            threadsPerThreadgroup:MTLSizeMake(WIDTH,1,1)];
        [enc endEncoding];
    }
    return 1;
}
