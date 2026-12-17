#import "native_target_roots_metal.h"
#include "native_dense_projection_metal.h"
#include "embed_forward.h"
#include "head_forward.h"
#include "tensor_numeric.h"
#include <stdio.h>
#include <string.h>

/* Isolate the score reducer from embedding/rotation/projection and exercise
 * saturation, signed infinity, NaN and uncapped rejection directly. */
static int check_head_reduce(id<MTLDevice> device, id<MTLCommandQueue> queue,
                             id<MTLComputePipelineState> pipeline) {
    enum { T=5,M=3 };
    const float raw[T*M]={10000,20000,30000, -10000,-20000,-30000,
        INFINITY,10000,-INFINITY, NAN,0,1, -0.25f,0.25f,0.5f};
    const int32_t order[M]={2,1,0};
    const int32_t capped[T]={0,0,1,-1,0},uncapped[T]={0,2,-1,-1,0};
    id<MTLBuffer> logits=[device newBufferWithBytes:raw length:sizeof(raw) options:MTLResourceStorageModeShared];
    id<MTLBuffer> mapping=[device newBufferWithBytes:order length:sizeof(order) options:MTLResourceStorageModeShared];
    id<MTLBuffer> scores=[device newBufferWithLength:T*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ids=[device newBufferWithLength:T*4 options:MTLResourceStorageModeShared];
    for (unsigned test=0;test<2;++test) {
        struct { uint32_t tokens,n,m,k,offset; float cap; uint32_t storage; } p={T,2304,M,4,0,test?0:1,0};
        id<MTLCommandBuffer> command=[queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:logits offset:0 atIndex:0];
        [encoder setBuffer:mapping offset:0 atIndex:1];
        [encoder setBuffer:scores offset:0 atIndex:2];
        [encoder setBuffer:ids offset:0 atIndex:3];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(T,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
        if (command.status!=MTLCommandBufferStatusCompleted) return 0;
        const int32_t *want=test?uncapped:capped,*got=ids.contents;
        for (unsigned t=0;t<T;++t) if (got[t]!=want[t]) {
            fprintf(stderr,"reducer cap %.0f token %u: ID %d expected %d\n",p.cap,t,got[t],want[t]);
            return 0;
        }
    }
    return 1;
}

/* Exhaustively verify binary16 roundtrips, including signed zero, subnormal
 * and infinity, and reject non-exact or NaN values without rounding. */
static int check_exact_half(void) {
    for (uint32_t i=0;i<=UINT16_MAX;++i) {
        uint16_t input=(uint16_t)i, output=0;
        float value;
        if (tensor_f16_to_f32(&input,&value,1)) return 0;
        int nan=(i&0x7c00u)==0x7c00u && (i&0x3ffu);
        int exact=native_target_head_exact_half(&value,&output,1);
        if (nan?exact:(!exact || input!=output)) return 0;
    }
    float values[]={1.0f,1.0001f,65536.0f,0x1p-25f};
    uint16_t output[4];
    for (unsigned i=1;i<4;++i)
        if (native_target_head_exact_half(values+i,output,1)) return 0;
    return !native_target_head_exact_half(values,output,4);
}

/* Independently verify every serialized word including endian conversion and
 * the unpadded tail. Exercise all formats, all tail sizes and tiny buckets. */
static int check_interleave(void) {
    enum { H=2304, MAX_ROWS=9 };
    const unsigned widths[]={1,2,3,4,6,8};
    uint32_t src[MAX_ROWS*H/4],dst[MAX_ROWS*H/4+1];
    for (unsigned k=0;k<6;++k) {
        unsigned wpr=H*widths[k]/32;
        for (unsigned rows=1;rows<=MAX_ROWS;++rows) for (unsigned swap=0;swap<2;++swap) {
            for (unsigned j=0;j<rows*wpr;++j) src[j]=(j+1)*2654435761u;
            dst[rows*wpr]=0x12345678;
            native_target_head_interleave_words(dst,src,rows,wpr,swap);
            if (dst[rows*wpr]!=0x12345678) return 0;
            unsigned j=0;
            for (unsigned tile=0;tile<rows/4;++tile)
                for (unsigned w=0;w<wpr;++w) for (unsigned r=0;r<4;++r) {
                    uint32_t expected=src[(tile*4+r)*wpr+w];
                    if (dst[j++]!=(swap?__builtin_bswap32(expected):expected)) return 0;
                }
            for (;j<rows*wpr;++j)
                if (dst[j]!=(swap?__builtin_bswap32(src[j]):src[j])) return 0;
        }
    }
    return 1;
}

/* Exercise both row geometries with multiple persistent iterations, a partial
 * final tile, distinct row codes/scales, and multiple activation vectors. */
static int check_cached_project(id<MTLDevice> device,id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> tiled,id<MTLComputePipelineState> cached,
    id<MTLComputePipelineState> interleaved,id<MTLComputePipelineState> paired) {
    enum { H=2304,M=138,T=5 };
    const unsigned widths[]={1,2,3,4,6,8};
    id<MTLBuffer> x=[device newBufferWithLength:T*H*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> scales=[device newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> table=[device newBufferWithLength:4096*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> codes=[device newBufferWithLength:M*H options:MTLResourceStorageModeShared];
    id<MTLBuffer> packed=[device newBufferWithLength:M*H options:MTLResourceStorageModeShared];
    id<MTLBuffer> outputs[]={
        [device newBufferWithLength:T*M*4 options:MTLResourceStorageModeShared],
        [device newBufferWithLength:T*M*4 options:MTLResourceStorageModeShared],
        [device newBufferWithLength:T*M*4 options:MTLResourceStorageModeShared],
        [device newBufferWithLength:T*M*4 options:MTLResourceStorageModeShared]};
    if (!packed || !outputs[3] || !outputs[2] || !x || !scales || !table || !codes || !outputs[0] || !outputs[1]) return 0;
    for (unsigned i=0;i<T*H;++i) ((float*)x.contents)[i]=((int)(i%53)-26)*0.03125f;
    for (unsigned i=0;i<M;++i) ((float*)scales.contents)[i]=0.01f*(1+i%11);
    for (unsigned i=0;i<4096;++i) ((float*)table.contents)[i]=((int)(i%71)-35)*0.0625f;
    for (unsigned i=0;i<M*H/4;++i) ((uint32_t*)codes.contents)[i]=(i+1)*2654435761u;
    for (unsigned i=0;i<sizeof(widths)/sizeof(*widths);++i) {
        struct { uint32_t tokens,n,m,k,offset; float cap; uint32_t storage; } p={T,H,M,widths[i],0,0,0};
        native_target_head_interleave_words(packed.contents,codes.contents,M,H*p.k/32,0);
        id<MTLComputePipelineState> pipelines[]={tiled,cached,interleaved,paired};
        for (unsigned mode=0;mode<4;++mode) {
            memset(outputs[mode].contents,0xff,T*M*4);
            id<MTLCommandBuffer> command=[queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            [encoder setComputePipelineState:pipelines[mode]];
            [encoder setBuffer:x offset:0 atIndex:0];
            [encoder setBuffer:mode==2?packed:codes offset:0 atIndex:1];
            [encoder setBuffer:scales offset:0 atIndex:2];
            [encoder setBuffer:table offset:0 atIndex:3];
            [encoder setBuffer:outputs[mode] offset:0 atIndex:4];
            [encoder setBytes:&p length:sizeof(p) atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(1,mode==3?(T+1)/2:T,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
            if (command.status!=MTLCommandBufferStatusCompleted) return 0;
        }
        for (unsigned j=0;j<T*M;++j) if (!isfinite(((float*)outputs[0].contents)[j])) return 0;
        if (memcmp(outputs[0].contents,outputs[1].contents,T*M*4) ||
            memcmp(outputs[0].contents,outputs[2].contents,T*M*4) ||
            memcmp(outputs[0].contents,outputs[3].contents,T*M*4)) {
            fprintf(stderr,"persistent projection mismatch for width %u\n",widths[i]);
            return 0;
        }
    }
    return 1;
}

/* Tiny mixed-format checkpoint-shaped fixture, including reordered ties,
 * cap saturation, infinity before/after cap and NaN rejection. */
int main(int argc,char **argv) {
    int gpu=argc==2 && !strcmp(argv[1],"--gpu");
    if (argc!=1 && !gpu) return 2;
    if (!check_interleave() || !check_exact_half()) return 1;
    enum { H=2304,T=6,V=6 };
    uint32_t inverse[V]={5,4,3,2,1,0},hi[V],dims[V*6]={0};
    int32_t order[V]={5,4,3,2,1,0},tokens[T]={0,1,2,3,4,5};
    uint32_t codes[H*V/4+4]={0};
    uint16_t scales[V],levels[320],luts[4*4096];
    float signs[V*H],norm[H],expected[T*H],invalid[T*H];
    const uint32_t widths[V]={1,2,3,4,6,8};
    size_t code_offset=0;
    for (unsigned i=0;i<V;++i) {
        uint32_t k=widths[i],wpr=H*k/32;
        hi[i]=i+1; scales[i]=0x3c00;
        dims[i*6]=i<4?i+3:i+6;
        dims[i*6+1]=k; dims[i*6+2]=wpr;
        dims[i*6+3]=(uint32_t)code_offset; dims[i*6+4]=i;
        dims[i*6+5]=i==5?64:0;
        for (size_t w=0;w<wpr;++w) codes[code_offset+w]=(uint32_t)(w+1)*2654435761u;
        code_offset+=wpr;
    }
    for (unsigned i=0;i<V*H;++i) signs[i]=i%3?1:-1;
    for (unsigned i=0;i<H;++i) norm[i]=1;
    for (unsigned i=0;i<320;++i) levels[i]=0x3400+(i%32)*8;
    for (unsigned i=0;i<4*4096;++i) luts[i]=0x3000+(i%64)*8;
    embed_init embed={.hidden_size=H,.vocab_size=V,.bucket_count=V,.fast=1,.eps=1e-5,
        .inv_order=inverse,.norm={.data=norm,.count=H},.fast_codes=codes,.fast_b_hi=hi,
        .fast_b_dims=dims,.fast_scales=scales,.fast_levels=levels,.fast_rtr_luts=luts,
        .fast_signs_all=signs,.fast_codes_count=code_offset+4,.fast_scales_count=V,.fast_levels_count=320};
    if (!embed_forward(&embed,tokens,T,expected)) return 1;
    int32_t valid_tokens[T]={0,1,2,3,4,-1};
    if (embed_forward(&embed,valid_tokens,T,invalid)) return 1;
    head_bucket head[V]={0};
    float table[V][4096]={0},head_scales[V];
    uint16_t half_one=0x3c00,half_lut[4096];
    int32_t want[T];
    for (unsigned i=0;i<V;++i) {
        uint32_t k=widths[i];
        head_bucket *b=head+i;
        b->rows=1;b->offset=i;b->k=k;b->g=1;b->K=4096;
        snprintf(b->format,sizeof(b->format),i<4?"rtr%u":"lm%u",k);
        b->codes=(head_raw_tensor){.bytes=H*k/8,.data=(unsigned char *)(codes+dims[i*6+3]),
            .rank=i<4?2:1,.shape={i<4?1:H*k/8,H*k/32}};
        strcpy(b->codes.dtype,i<4?"<u4":"|u1");
        b->scales=(head_raw_tensor){.dtype="<f4",.rank=1,.shape={1},.bytes=4,.data=(unsigned char*)(head_scales+i)};
        if (i==2) b->scales=(head_raw_tensor){.dtype="<f2",.rank=1,.shape={1},.bytes=2,.data=(unsigned char*)&half_one};
        b->signs=(initialized_tensor){.data=signs+i*H,.count=H};
        b->lut=(head_raw_tensor){.dtype="<f4",.rank=1,.shape={4096},.bytes=4096*4,.data=(unsigned char*)table[i]};
        b->levels=(initialized_tensor){.data=table[i],.count=1u<<k};
        head_scales[i]=1;
    }
    initialized_head h={.hidden_size=H,.vocabulary=V,.count=V,.cap=1,.order=order,
        .inverse=(int32_t*)inverse,.buckets=head};
    float scores[T*V];
    @autoreleasepool {
        NSError *error=nil;
        id<MTLDevice> device=nil;
        id<MTLComputePipelineState> rotation=nil,embedding=nil,project=nil,tiled_project=nil,cached_project=nil,interleaved_project=nil,paired_project=nil,reduce=nil,scatter=nil;
        id<MTLCommandQueue> queue=nil;
        id<MTLBuffer> eb[NTE_BUFFER_COUNT]={nil},order_buffer=nil,rotated=nil,logits=nil,best=nil,ids=nil,full=nil;
        if (gpu) {
            device=MTLCreateSystemDefaultDevice();
            id<MTLLibrary> dl=native_dense_projection_library(device,&error);
            id<MTLLibrary> rl=native_target_roots_library(device,&error);
            rotation=[device newComputePipelineStateWithFunction:[dl newFunctionWithName:@"native_dense_rotate"] error:&error];
            embedding=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_embedding"] error:&error];
            project=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_project"] error:&error];
            tiled_project=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_project_tiled"] error:&error];
            cached_project=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_project_register_cached"] error:&error];
            interleaved_project=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_project_interleaved"] error:&error];
            paired_project=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_project_paired"] error:&error];
            reduce=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_reduce"] error:&error];
            scatter=[device newComputePipelineStateWithFunction:[rl newFunctionWithName:@"native_target_head_scatter"] error:&error];
            if (!rotation || !embedding || !project || !tiled_project || !cached_project || !interleaved_project || !paired_project || !reduce || !scatter) { NSLog(@"%@",error); return 1; }
            queue=[device newCommandQueue];
            if (!check_head_reduce(device,queue,reduce) ||
                !check_cached_project(device,queue,tiled_project,cached_project,interleaved_project,paired_project)) return 1;
            if (!native_target_embedding_upload(device,&embed,eb)) return 1;
            eb[NTE_IDS]=[device newBufferWithBytes:tokens length:sizeof(tokens) options:MTLResourceStorageModeShared];
            eb[NTE_OUTPUT]=[device newBufferWithLength:sizeof(expected) options:MTLResourceStorageModeShared];
            order_buffer=[device newBufferWithBytes:order length:sizeof(order) options:MTLResourceStorageModeShared];
            rotated=[device newBufferWithLength:sizeof(expected) options:MTLResourceStorageModePrivate];
            logits=[device newBufferWithLength:T*4 options:MTLResourceStorageModeShared];
            best=[device newBufferWithLength:T*4 options:MTLResourceStorageModeShared];
            ids=[device newBufferWithLength:T*4 options:MTLResourceStorageModeShared];
            full=[device newBufferWithLength:sizeof(scores) options:MTLResourceStorageModeShared];
        }
        native_target_embedding_config ec={T,V,V,1e-5f};
        for (unsigned test=0;test<7;++test) {
            h.cap=test==3?0:1;
            head_scales[0]=test==2 || test==3?INFINITY:test==4?NAN:1;
            head_scales[1]=test==5?1.0001f:test==0?-0.0f:test==6?0x1p-24f:1;
            /* Test 1: all finite scores tie after cap; tests 2..4: handle
             * infinity after multiplication and NaN exactly per checked head. */
            for (unsigned i=0;i<V;++i) for (unsigned j=0;j<4096;++j)
                table[i][j]=test==0?0:test==1?10000:test==5?0.0001f*(i+1)*(1.0f+(j%17)/32.0f):test==6?(j%17)*0x1p-24f:1;
            /* RTR LUTs are serialized binary16 in the real checkpoint.
             * Wider sources also exercise exact and non-exact selection. */
            if (test!=5) {
                if (!native_target_head_exact_half(table[2],half_lut,4096)) return 1;
                for (unsigned j=0;j<4096;++j) half_lut[j]=__builtin_bswap16(half_lut[j]);
                head[2].lut=(head_raw_tensor){.dtype=">f2",.rank=1,.shape={4096},.bytes=sizeof(half_lut),.data=(unsigned char*)half_lut};
            } else head[2].lut=(head_raw_tensor){.dtype="<f4",.rank=1,.shape={4096},.bytes=4096*4,.data=(unsigned char*)table[2]};
            if (!head_forward(&h,expected,T,scores)) return 1;
            for (unsigned t=0;t<T;++t) {
                want[t]=0;
                for (unsigned v=0;v<V;++v) {
                    if (!isfinite(scores[t*V+v])) { want[t]=-1; break; }
                    if (scores[t*V+v]>scores[t*V+want[t]]) want[t]=v;
                }
            }
            for (unsigned t=0;t<T;++t) {
                if (test==0 && want[t]) return 1;
                if ((test==3 || test==4) && want[t]!=-1) return 1;
            }
            if (!gpu) continue;
            for (unsigned tiled=0;tiled<5;++tiled) {
                float baseline[T*V];
                for (unsigned exact=0;exact<2;++exact) {
                    native_target_head_binding binding[V]={0};
                    for (unsigned i=0;i<V;++i) {
                        if (!native_target_head_upload_bucket_storage(device,H,head+i,binding+i,tiled==3,exact)) return 1;
                        uint32_t flags=0;
                        if (exact) {
                            if (!(test==4 && i==0) && !(test==5 && i==1)) flags|=NTH_SCALE_F16;
                            if (test!=5) flags|=NTH_TABLE_F16;
                        }
                        if (binding[i].storage!=flags || binding[i].buffers[NTH_SCALES].length!=(flags&NTH_SCALE_F16?2:4) ||
                            binding[i].buffers[NTH_TABLE].length!=(i<4?4096u:1u<<widths[i])*(flags&NTH_TABLE_F16?2:4)) return 1;
                    }
                    id<MTLCommandBuffer> command=[queue commandBuffer];
                    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
                    native_target_head_config hc={T,H,V,V,(float)h.cap,tiled};
                    if (!native_target_embedding_encode(encoder,embedding,ec,embed.fast_codes_count,V,320,eb) ||
                        !native_target_head_encode_logits(encoder,rotation,tiled==4?paired_project:tiled==3?interleaved_project:tiled==2?cached_project:tiled?tiled_project:project,reduce,hc,binding,order_buffer,
                            eb[NTE_OUTPUT],rotated,logits,best,ids,scatter,full)) return 1;
                    [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
                    if (command.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",command.error);return 1; }
                    const float *exported=full.contents;
                    if (!exact) memcpy(baseline,exported,sizeof(baseline));
                    else if (memcmp(baseline,exported,sizeof(baseline))) return 1;
                    for (unsigned i=0;i<T*V;++i) {
                        if (isnan(scores[i]) ? !isnan(exported[i]) :
                            isinf(scores[i]) ? scores[i]!=exported[i] :
                            !(fabsf(scores[i]-exported[i])<0.01f+2e-5f*fabsf(scores[i]))) {
                            fprintf(stderr,"case %u layout %u score %u: got %g expected %g\n",
                                test,tiled,i,exported[i],scores[i]);
                            return 1;
                        }
                    }
                    const float *actual=eb[NTE_OUTPUT].contents;
                    for (unsigned i=0;i<T*H;++i) if (!(fabsf(actual[i]-expected[i])<0.003f)) return 1;
                    if (memcmp(ids.contents,want,sizeof(want))) {
                        const int32_t *got=ids.contents;
                        const float *raw=logits.contents,*maximum=best.contents;
                        for (unsigned t=0;t<T;++t) if (got[t]!=want[t])
                            fprintf(stderr,"case %u token %u: ID %d expected %d; last raw %g best %g\n",
                                test,t,got[t],want[t],raw[t],maximum[t]);
                        return 1;
                    }
                }
            }
        }
        if (gpu) {
            memcpy(eb[NTE_IDS].contents,valid_tokens,sizeof(valid_tokens));
            id<MTLCommandBuffer> command=[queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            if (!native_target_embedding_encode(encoder,embedding,ec,embed.fast_codes_count,V,320,eb)) return 1;
            [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
            if (command.status!=MTLCommandBufferStatusCompleted) return 1;
            const float *out=eb[NTE_OUTPUT].contents;
            for (unsigned i=(T-1)*H;i<T*H;++i) if (!isnan(out[i])) return 1;
        }
    }
    puts(gpu?"GPU fixture passed":"CPU fixture passed");
    return 0;
}
