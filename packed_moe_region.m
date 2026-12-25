#import "native_stage_counters.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "packed_moe_region.h"
#include "packed_expert_metal_sources.h"
#include "packed_expert_pair_plan.h"
#include "native_router_metal_shader.h"
#include "lamq_metal.h"
#include "packed_moe_region_shader.h"
#include "packed_moe_matrix_shader.h"
#include "native_moe_t1_shader.h"
#include "moe_interleaved_words.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Handles own ARC objects through bridging retains. Immutable weights and
 * pipelines are separate from per-stream scratch, which is shared by layers. */
@interface RegionPipelines : NSObject
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) NSArray *plan, *route, *glue, *scalar, *paired;
@property(nonatomic,strong) NSArray *whole;
@property(nonatomic) BOOL routerPair;
@property(nonatomic,strong) NSArray *direct;
@property(nonatomic,strong) NSArray *directBins;
@property(nonatomic,strong) id<MTLComputePipelineState> binPlan;
@property(nonatomic) BOOL batchDirect;
@property(nonatomic,strong) id<MTLComputePipelineState> reduceConv;
@property(nonatomic,strong) NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *directSpecialized;
@property(nonatomic) BOOL pipelinePairs, doubleBuffer, addressInduction;
@property(nonatomic) unsigned alignedLookahead;
@property(nonatomic,strong) NSArray *quad;
@property(nonatomic,strong) NSArray *matrixProjection;
@property(nonatomic) BOOL acceptedGeometry, routeLocalGeometry;
@property(nonatomic) BOOL guWordInterleaved, dnWordInterleaved;
@property(nonatomic) BOOL guLateScale;
@property(nonatomic) BOOL guStripeRoute;
@property(nonatomic) unsigned interleavedLookahead;
@property(nonatomic) BOOL interleavedHTGroupMajor;
@property(nonatomic) BOOL interleavedHTVectorInput;
@property(nonatomic) BOOL interleavedRTRGroupMajor;
@property(nonatomic) BOOL rtr1ScalarTail, rtr1InterleavedPairLoad;
@property(nonatomic,strong) id<MTLBuffer> paley;
@end
@implementation RegionPipelines
@end
@interface RegionSlab : NSObject
@property(nonatomic,strong) id<MTLBuffer> codes, scales, lut;
@property(nonatomic,strong) id<MTLBuffer> expandedLut;
@property(nonatomic) unsigned format;
@end
@implementation RegionSlab
@end
@interface WholeSide : NSObject
@property(nonatomic,strong) NSArray *buffers;
@property(nonatomic,strong) id<MTLBuffer> signs;
@property(nonatomic) BOOL nv;
@end
@implementation WholeSide
@end
@interface RegionLayer : NSObject
@property(nonatomic,strong) NSArray<WholeSide *> *whole;
@property(nonatomic,strong) RegionPipelines *pipelines;
@property(nonatomic,strong) NSArray *slabs, *layouts, *directPipelines, *directWeights;
@property(nonatomic,strong) id<MTLBuffer> weight, bias, guSigns, dnSigns;
@property(nonatomic) float scale;
@property(nonatomic) BOOL guUnique, dnUnique;
@end
@implementation RegionLayer
@end
@interface RegionWorkspace : NSObject
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) id<MTLBuffer> logits, ids, weights, rotated, gu, activation, dn;
@property(nonatomic,strong) NSArray *locations, *mapping, *counter, *meta, *indirect;
@property(nonatomic,strong) id<MTLBuffer> binPairs, binMajor, binMinor;
@property(nonatomic) NSUInteger capacity;
@end
@implementation RegionWorkspace
@end

static NSArray *compile_set(id<MTLDevice> device, const char *source,
                            NSArray *names, BOOL safe, NSUInteger threads) {
    MTLCompileOptions *options=safe ? lamq_safe_options(NO) : [MTLCompileOptions new];
    id<MTLLibrary> lib=[device newLibraryWithSource:@(source) options:options error:NULL];
    if (!lib) return nil;
    NSMutableArray *result=[NSMutableArray array];
    for (NSString *name in names) {
        id<MTLComputePipelineState> p=lamq_pipeline(device,lib,(LamqKernel){name,threads,32},NULL);
        if (!p || p.staticThreadgroupMemoryLength>device.maxThreadgroupMemoryLength) return nil;
        [result addObject:p];
    }
    return result;
}

/* Cache by width and the exact set of reachable row-group formats. */
static id<MTLComputePipelineState> direct_pipeline_mode(RegionPipelines *p, BOOL down, unsigned mask, unsigned bin) {
    NSString *source=[NSString stringWithFormat:@"%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s#define N %uu\n#define MOE_T1_FORMAT_MASK %uu\n%s",
        native_moe_t1_defines,
        (bin==2 || p.routeLocalGeometry)?native_moe_t1_route_local_defines:
        p.acceptedGeometry?native_moe_t1_accepted_defines:"",
        bin==1?"#define MOE_T1_BIN_MAJOR 1\n":bin==2?"#define MOE_T1_BIN_MINOR 1\n":"",
        p.pipelinePairs?"#define MOE_RTR23_PAIR_PIPELINE 1\n":"",
        p.doubleBuffer?"#define MOE_REGISTER_DOUBLE_BUFFER 1\n":"",
        p.alignedLookahead==1?"#define MOE_ALIGNED_LOOKAHEAD 1\n":
        p.alignedLookahead==2?"#define MOE_ALIGNED_LOOKAHEAD 2\n":"",
        p.addressInduction?"#define MOE_ADDRESS_INDUCTION 1\n":"",
        (down?p.dnWordInterleaved:p.guWordInterleaved)?"#define MOE_GU_WORD_INTERLEAVED 1\n":"",
        (down?p.dnWordInterleaved:p.guWordInterleaved)?
            (p.interleavedLookahead==1?"#define MOE_INTERLEAVED_LOOKAHEAD 1\n":
             p.interleavedLookahead==2?"#define MOE_INTERLEAVED_LOOKAHEAD 2\n":""):"",
        (!down && p.guWordInterleaved && p.guLateScale)?"#define MOE_T1_GU_LATE_SCALE 1\n":"",
        (!down && p.guWordInterleaved && p.guStripeRoute)?"#define MOE_T1_GU_STRIPE_ROUTE 1\n":"",
        ((down?p.dnWordInterleaved:p.guWordInterleaved) && p.interleavedHTGroupMajor)?
            "#define MOE_INTERLEAVED_HT_GROUP_MAJOR 1\n":"",
        ((down?p.dnWordInterleaved:p.guWordInterleaved) && p.interleavedHTGroupMajor && p.interleavedHTVectorInput)?
            "#define MOE_INTERLEAVED_HT_VECTOR_INPUT 1\n":"",
        ((down?p.dnWordInterleaved:p.guWordInterleaved) && p.interleavedRTRGroupMajor)?
            "#define MOE_INTERLEAVED_RTR_GROUP_MAJOR 1\n":"",
        p.rtr1ScalarTail?"#define MOE_RTR1_SCALAR_TAIL 1\n":"",
        ((down?p.dnWordInterleaved:p.guWordInterleaved) && p.rtr1InterleavedPairLoad)?
            "#define MOE_RTR1_INTERLEAVED_PAIR_LOAD 1\n":"",
        p.batchDirect?"#define MOE_T1_BATCH_DIRECT 1\n":"",
        packed_header,down?1152u:2304u,mask,native_moe_t1_body];
    NSArray *a=compile_set(p.device,source.UTF8String,@[@"packed_moe_t1"],NO,
        (p.acceptedGeometry || p.routeLocalGeometry)?256:128);
    return a.firstObject;
}

static id<MTLComputePipelineState> direct_pipeline(RegionPipelines *p, BOOL down, unsigned mask) {
    return direct_pipeline_mode(p,down,mask,0);
}

static id<MTLComputePipelineState> layer_direct_pipeline(RegionPipelines *p, const expert_side *side, BOOL down) {
    if (!p.directSpecialized) return p.direct[down];
    unsigned mask=0;
    for (unsigned i=0;i<128*18;i++) mask|=1u<<side->row_groups[2*i];
    if (mask==127u) return p.direct[down];
    NSNumber *key=@(mask+128u*down);
    @synchronized (p.directSpecialized) {
        id<MTLComputePipelineState> pipeline=p.directSpecialized[key];
        if (!pipeline) {
            pipeline=direct_pipeline(p,down,mask);
            if (pipeline) p.directSpecialized[key]=pipeline;
        }
        return pipeline;
    }
}

packed_moe_region_pipelines *packed_moe_region_pipelines_create(void *device) {
    return packed_moe_region_pipelines_create_with_rotation(device,0);
}

packed_moe_region_pipelines *packed_moe_region_pipelines_create_with_rotation(
    void *device, int matrix) {
    if (!device || (matrix!=0 && matrix!=1)) return NULL;
    @autoreleasepool { @try {
        RegionPipelines *p=[RegionPipelines new];
        p.device=(__bridge id<MTLDevice>)device;
        const char *interleaved=getenv("NATIVE_METAL_T1_MOE_GU_WORD_INTERLEAVED");
        p.guWordInterleaved=interleaved && !strcmp(interleaved,"1");
        const char *late_scale=getenv("NATIVE_METAL_T1_MOE_GU_LATE_SCALE");
        p.guLateScale=late_scale && !strcmp(late_scale,"1");
        const char *stripe_route=getenv("NATIVE_METAL_T1_MOE_GU_STRIPE_ROUTE");
        p.guStripeRoute=stripe_route && !strcmp(stripe_route,"1");
        const char *dn_interleaved=getenv("NATIVE_METAL_T1_MOE_DN_WORD_INTERLEAVED");
        p.dnWordInterleaved=dn_interleaved && !strcmp(dn_interleaved,"1");
        const char *lookahead=getenv("NATIVE_METAL_MOE_INTERLEAVED_LOOKAHEAD");
        p.interleavedLookahead=lookahead && !strcmp(lookahead,"1")?1u:
                                lookahead && !strcmp(lookahead,"2")?2u:0u;
        const char *group_major=getenv("NATIVE_METAL_MOE_INTERLEAVED_HT_GROUP_MAJOR");
        p.interleavedHTGroupMajor=group_major && !strcmp(group_major,"1");
        const char *vector_input=getenv("NATIVE_METAL_MOE_INTERLEAVED_HT_VECTOR_INPUT");
        p.interleavedHTVectorInput=vector_input && !strcmp(vector_input,"1");
        const char *rtr_group_major=getenv("NATIVE_METAL_MOE_INTERLEAVED_RTR_GROUP_MAJOR");
        p.interleavedRTRGroupMajor=rtr_group_major && !strcmp(rtr_group_major,"1");
        const char *scalar_tail=getenv("NATIVE_METAL_MOE_RTR1_SCALAR_TAIL");
        p.rtr1ScalarTail=scalar_tail && !strcmp(scalar_tail,"1");
        const char *pair_load=getenv("NATIVE_METAL_MOE_RTR1_INTERLEAVED_PAIR_LOAD");
        p.rtr1InterleavedPairLoad=pair_load && !strcmp(pair_load,"1");
        const char *quad=getenv("NATIVE_METAL_MOE_REUSE4");
        BOOL reuse4=quad && !strcmp(quad,"1");
        const char *matrix_projection=getenv("NATIVE_METAL_MOE_MATRIX8");
        BOOL reuse8=matrix_projection && !strcmp(matrix_projection,"1");
        NSArray *planNames=@[@"pair_clear",@"pair_route_compact",@"pair_finalize",@"scalar_route_compact"];
        if (reuse4 || reuse8) planNames=[planNames arrayByAddingObject:@"quad_route_compact"];
        NSString *planSource=[NSString stringWithFormat:@"%s%s",
            reuse8?"#define PACKED_PLAN_WIDTH 8u\n":"",packed_expert_pair_plan_source];
        p.plan=compile_set(p.device,planSource.UTF8String,planNames,NO,32);
        const char *router_pair=getenv("NATIVE_METAL_MOE_ROUTER_PAIR");
        p.routerPair=router_pair && !strcmp(router_pair,"1");
        p.route=compile_set(p.device,native_router_metal_source,
            @[p.routerPair?@"router_logits_pair":@"router_logits",@"router_top8"],YES,32);
        p.glue=compile_set(p.device,packed_moe_region_source,
            @[@"moe_rotate_gu",@"moe_activate_rotate_dn",@"moe_reduce_down"],YES,256);
        if (!p.plan || !p.route || !p.glue) return NULL;
        if (matrix) {
            NSArray *rot=compile_set(p.device,packed_moe_region_source,
                @[@"moe_rotate_gu_matrix",@"moe_activate_rotate_dn_matrix"],YES,288);
            float values[72*72];
            native_rotation_paley72(values);
            p.paley=[p.device newBufferWithBytes:values length:sizeof(values)
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (!rot || !p.paley) return NULL;
            p.glue=[p.glue arrayByAddingObjectsFromArray:rot];
        }
        const char *fuse=getenv("NATIVE_METAL_MOE_REDUCE_CONV_T1");
        if (fuse && !strcmp(fuse,"1")) {
            p.reduceConv=compile_set(p.device,packed_moe_region_source,@[@"moe_reduce_conv_t1"],YES,256).firstObject;
            if (!p.reduceConv) return NULL;
        }
        NSMutableArray *scalar=[NSMutableArray array], *paired=[NSMutableArray array];
        for (unsigned s=0;s<2;s++) for (unsigned f=0;f<7;f++) {
            BOOL interleavedSide=s?p.dnWordInterleaved:p.guWordInterleaved;
            const char *scalarSource=interleavedSide?
                expert_metal_region_scalar_sources[s][f]:expert_metal_sources[s][f];
            const char *pairedSource=interleavedSide?
                expert_metal_region_paired_sources[s][f]:expert_metal_paired_sources[s][f];
            NSArray *a=compile_set(p.device,scalarSource,@[@"packed_expert"],NO,256);
            NSArray *b=compile_set(p.device,pairedSource,@[@"packed_expert"],NO,256);
            if (!a || !b) return NULL;
            [scalar addObject:a[0]]; [paired addObject:b[0]];
        }
        p.scalar=scalar; p.paired=paired;
        if (reuse8) {
            NSMutableArray *eight=[NSMutableArray array];
            for (unsigned s=0;s<2;s++) for (unsigned f=0;f<7;f++) {
                NSString *source=[NSString stringWithFormat:@"%s#define MOE_MATRIX_N %uu\n#define FORMAT %uu\n%s",
                    (s?p.dnWordInterleaved:p.guWordInterleaved)?"#define MOE_GU_WORD_INTERLEAVED 1\n":"",
                    s?1152u:2304u,f,packed_moe_matrix_source];
                NSArray *a=compile_set(p.device,source.UTF8String,@[@"packed_moe_matrix"],YES,256);
                if (!a) return NULL;
                [eight addObject:a[0]];
            }
            p.matrixProjection=eight;
        }
        if (reuse4) {
            NSMutableArray *four=[NSMutableArray array];
            for (unsigned s=0;s<2;s++) for (unsigned f=0;f<7;f++) {
                const char *source=(s?p.dnWordInterleaved:p.guWordInterleaved)?
                    expert_metal_region_adaptive4_sources[s][f]:expert_metal_adaptive4_sources[s][f];
                NSArray *a=compile_set(p.device,source,@[@"packed_expert"],NO,256);
                if (!a) return NULL;
                [four addObject:a[0]];
            }
            p.quad=four;
        }
        const char *direct=getenv("NATIVE_METAL_T1_MOE");
        const char *batch_direct=getenv("NATIVE_METAL_MOE_BATCH_DIRECT");
        p.batchDirect=batch_direct && !strcmp(batch_direct,"1");
        const char *pair_pipeline=getenv("NATIVE_METAL_MOE_RTR23_PAIR_PIPELINE");
        const char *register_db=getenv("NATIVE_METAL_MOE_REGISTER_DOUBLE_BUFFER");
        BOOL double_buffer=register_db && !strcmp(register_db,"1");
        const char *geometry=getenv("NATIVE_METAL_T1_MOE_ACCEPTED_GEOMETRY");
        p.acceptedGeometry=geometry && !strcmp(geometry,"1");
        const char *route_local=getenv("NATIVE_METAL_T1_MOE_ROUTE_LOCAL");
        p.routeLocalGeometry=route_local && !strcmp(route_local,"1");
        p.pipelinePairs=pair_pipeline && !strcmp(pair_pipeline,"1");
        const char *aligned=getenv("NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD");
        p.alignedLookahead=aligned && !strcmp(aligned,"1")?1u:
                           aligned && !strcmp(aligned,"2")?2u:0u;
        /* Aligned fragments and address induction use the same decoder. */
        const char *induction=getenv("NATIVE_METAL_MOE_ADDRESS_INDUCTION");
        p.addressInduction=induction && !strcmp(induction,"1");
        p.doubleBuffer=double_buffer && !p.alignedLookahead && !p.addressInduction;
        const char *specialize=getenv("NATIVE_METAL_T1_MOE_FORMAT_SPECIALIZATION");
        BOOL specialized=specialize && !strcmp(specialize,"1");
        if (p.batchDirect || p.guWordInterleaved || p.dnWordInterleaved || p.routeLocalGeometry || p.acceptedGeometry || p.pipelinePairs || p.doubleBuffer || p.alignedLookahead || p.addressInduction || specialized || (direct && !strcmp(direct,"1"))) {
            NSMutableArray *optimized=[NSMutableArray array];
            for (unsigned s=0;s<2;s++) {
                id<MTLComputePipelineState> pipeline=direct_pipeline(p,s,127u);
                if (!pipeline) return NULL;
                [optimized addObject:pipeline];
            }
            p.direct=optimized;
            if (specialized) p.directSpecialized=[NSMutableDictionary dictionary];
        }
        const char *bins=getenv("NATIVE_METAL_T1_MOE_FORMAT_BINS");
        if (bins && !strcmp(bins,"1") && p.acceptedGeometry && !p.routeLocalGeometry) {
            p.binPlan=compile_set(p.device,native_moe_t1_bin_plan,@[@"moe_t1_bin_plan"],NO,256).firstObject;
            NSMutableArray *projections=[NSMutableArray array];
            for (unsigned s=0;s<2;s++) for (unsigned bin=1;bin<=2;bin++) {
                id<MTLComputePipelineState> pipeline=direct_pipeline_mode(p,s,bin==1?8u:119u,bin);
                if (!pipeline) return NULL;
                [projections addObject:pipeline];
            }
            if (!p.binPlan) return NULL;
            p.directBins=projections;
        }
        return (__bridge_retained void *)p;
    } @catch (NSException *exception) { (void)exception; return NULL; } }
}

void packed_moe_region_pipelines_free(packed_moe_region_pipelines *p) {
    if (p) (void)CFBridgingRelease(p);
}
void packed_moe_region_layer_free(packed_moe_region_layer *p) {
    if (p) (void)CFBridgingRelease(p);
}
void packed_moe_region_workspace_free(packed_moe_region_workspace *p) {
    if (p) (void)CFBridgingRelease(p);
}

static id<MTLBuffer> upload(id<MTLDevice> dev, const void *data, size_t bytes) {
    if (!data || !bytes || bytes>dev.maxBufferLength) return nil;
    return [dev newBufferWithBytes:data length:bytes
                           options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
}

static BOOL tensor_matches(const tensor *t, const char *dtype, size_t count,
                           size_t width, size_t leading) {
    if (!t || !t->data || !t->rank || t->rank>TENSOR_MAX_RANK || t->fortran_order ||
        !memchr(t->dtype,0,sizeof(t->dtype)) || strcmp(t->dtype+1,dtype) ||
        (t->dtype[0]!='<' && t->dtype[0]!='=' && !(width==1 && t->dtype[0]=='|')) || count>SIZE_MAX/width ||
        t->bytes!=count*width || (leading && t->shape[0]!=leading)) return NO;
    size_t n=1;
    for (size_t d=0;d<t->rank;d++) {
        if (!t->shape[d] || n>SIZE_MAX/t->shape[d]) return NO;
        n*=t->shape[d];
    }
    return n==count;
}

/* Validate and concatenate packed slabs directly into tracked Metal buffers.
 * Only format metadata, offsets and the original lookup tables live on host. */
static WholeSide *load_whole(id<MTLDevice> dev, const expert_side *side,
                             const expert_fallback_side *view, unsigned n) {
    if (side->experts!=128 || side->groups!=1 || side->has_row_groups ||
        !side->fid || !side->loc || view->count>INKLING_RTR_COUNT) return nil;
    WholeSide *result=[WholeSide new];
    if (side->signs_out) {
        if (!tensor_matches(side->signs_out,"i1",2304,1,2304)) return nil;
        result.signs=upload(dev,side->signs_out->data,2304);
        if (!result.signs) return nil;
    }
    const tensor *tables[INKLING_EXPERT_COUNT]={0};
    for (size_t i=0;i<view->count;i++) {
        const expert_fallback_slab *v=&view->slabs[i];
        unsigned f=v->fid;
        if (f>=INKLING_EXPERT_COUNT || inkling_format_get(f)->rtr_slot<0 ||
            tables[f] || v->slab!=&side->slabs[f] ||
            !tensor_matches(v->lut,"f2",4096,2,4096)) return nil;
        tables[f]=v->lut;
    }
    uint32_t offsets[INKLING_EXPERT_COUNT][4]={0}, map[128][4];
    float nv[16+256+128]={0};
    size_t words=0, scales=0;
    const expert_slab *native=&side->slabs[INKLING_NVFP4];
    for (unsigned f=0;f<INKLING_EXPERT_COUNT;f++) {
        const expert_slab *b=&side->slabs[f];
        if (!b->codes) { if (tables[f]) return nil; continue; }
        if (!b->locations || b->locations>128) return nil;
        size_t rows=b->locations*2304, wpr=inkling_words_per_row(f,n);
        BOOL isNV=f==INKLING_NVFP4;
        if (!wpr || b->codes->rank!=3 || b->codes->shape[1]!=2304 ||
            b->codes->shape[2]!=(isNV?n/2:wpr) || !b->scales ||
            b->scales->rank!=(isNV?3u:2u) || b->scales->shape[1]!=2304) return nil;
        offsets[f][0]=(uint32_t)words;
        offsets[f][2]=(uint32_t)wpr;
        words+=rows*wpr;
        if (isNV) {
            if (b->scales->shape[2]!=n/16 ||
                !tensor_matches(b->codes,"u1",rows*n/2,1,b->locations) ||
                !tensor_matches(b->scales,"u1",rows*n/16,1,b->locations) ||
                !tensor_matches(b->outer,"f4",b->locations,4,b->locations) ||
                !tensor_matches(view->e2m1,"f4",16,4,16) ||
                !tensor_matches(view->e4m3,"f4",256,4,256)) return nil;
            memcpy(nv,view->e2m1->data,16*4);
            memcpy(nv+16,view->e4m3->data,256*4);
            offsets[f][3]=INKLING_RTR_COUNT;
            result.nv=YES;
        } else {
            if (!tables[f] || !tensor_matches(b->codes,"u4",rows*wpr,4,b->locations) ||
                !tensor_matches(b->scales,"f2",rows,2,b->locations)) return nil;
            offsets[f][1]=(uint32_t)scales;
            offsets[f][3]=inkling_format_get(f)->rtr_slot;
            scales+=rows;
        }
    }
    for (unsigned e=0;e<128;e++) {
        unsigned f=side->fid[e], loc=side->loc[e];
        if (f>=INKLING_EXPERT_COUNT || !offsets[f][2] || loc>=side->slabs[f].locations) return nil;
        memcpy(map[e],offsets[f],sizeof(map[e]));
        map[e][0]+=loc*2304*map[e][2];
        map[e][1]+=loc*2304*(f==INKLING_NVFP4?n/16:1);
        if (f==INKLING_NVFP4) memcpy(nv+272+e,native->outer->data+4*loc,4);
    }
    MTLResourceOptions opts=MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked;
    if (words>dev.maxBufferLength/4) return nil;
    id<MTLBuffer> codes=[dev newBufferWithLength:words*4 options:opts];
    id<MTLBuffer> scale=[dev newBufferWithLength:MAX(scales,1u)*2 options:opts];
    id<MTLBuffer> lut=[dev newBufferWithLength:INKLING_RTR_COUNT*4096*2 options:opts];
    id<MTLBuffer> bits=[dev newBufferWithLength:INKLING_RTR_COUNT*n*2 options:opts];
    id<MTLBuffer> routes=upload(dev,map,sizeof(map)), nvTable=upload(dev,nv,sizeof(nv));
    id<MTLBuffer> blocks=result.nv?upload(dev,native->scales->data,native->scales->bytes):routes;
    if (!codes || !scale || !lut || !bits || !routes || !nvTable || !blocks) return nil;
    for (unsigned f=0;f<INKLING_EXPERT_COUNT;f++) {
        const expert_slab *b=&side->slabs[f];
        if (!b->codes) continue;
        memcpy((uint32_t *)codes.contents+offsets[f][0],b->codes->data,b->codes->bytes);
        if (f==INKLING_NVFP4) continue;
        memcpy((uint16_t *)scale.contents+offsets[f][1],b->scales->data,b->scales->bytes);
        const inkling_format *fmt=inkling_format_get(f);
        memcpy((uint16_t *)lut.contents+fmt->rtr_slot*4096,tables[f]->data,4096*2);
        uint16_t *positions=(uint16_t *)bits.contents+fmt->rtr_slot*n;
        unsigned bit=0;
        for (unsigned j=n;j--;) {
            positions[j]=bit;
            bit+=fmt->widths[j%fmt->period];
        }
    }
    result.buffers=@[routes,codes,scale,lut,bits,blocks,nvTable];
    return result;
}

static NSArray *load_side(id<MTLDevice> dev, const expert_side *side,
                          const expert_fallback_side *view, BOOL down, BOOL direct, BOOL interleaved,
                          BOOL rtr1ScalarTail) {
    if (side->experts!=128 || side->groups!=18 || !side->has_row_groups ||
        !side->row_groups || view->count>7) return nil;
    static const unsigned bits[]={1,2,3,1,2,3,4};
    static const unsigned lutCounts[]={2048,2048,2048,4096,4096,4096,4096};
    static const unsigned groups[]={4,4,2,1,1,1,1};
    size_t locations[7]={0};
    NSMutableArray *slabs=[NSMutableArray array];
    for (size_t j=0;j<view->count;j++) {
        const expert_fallback_slab *v=&view->slabs[j];
        unsigned f=v->fid;
        if (f>=7 || locations[f] || v->slab!=&side->slabs[f] || !v->params ||
            v->params->k!=bits[f] || v->params->g!=groups[f] ||
            v->params->K!=lutCounts[f]/groups[f] ||
            v->params->hash_mult!=(f<3?UINT32_C(2654435761):0)) return nil;
        const expert_slab *sl=v->slab;
        size_t words=(down?1152:2304)*bits[f]/32;
        if (!sl->locations || sl->locations>UINT32_MAX/(128*words) ||
            sl->locations>SIZE_MAX/128/words) return nil;
        size_t n=sl->locations*128;
        if (!tensor_matches(sl->codes,"u4",n*words,4,sl->locations) ||
            !tensor_matches(sl->scales,"f2",n,2,sl->locations) ||
            !tensor_matches(v->lut,"f2",lutCounts[f],2,0)) return nil;
        RegionSlab *s=[RegionSlab new];
        s.format=f;
        if (interleaved) {
            if (sl->codes->bytes>dev.maxBufferLength) return nil;
            s.codes=[dev newBufferWithLength:sl->codes->bytes
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (!s.codes) return nil;
            moe_interleave_words(s.codes.contents,sl->codes->data,n,words);
        } else s.codes=upload(dev,sl->codes->data,sl->codes->bytes);
        s.scales=upload(dev,sl->scales->data,sl->scales->bytes);
        s.lut=upload(dev,v->lut->data,v->lut->bytes);
        if (!s.codes || !s.scales || !s.lut) return nil;
        if (direct && f>=3 && f<=5) {
            unsigned k=bits[f], g=f==3?3:2, stride=g==3?4:2;
            size_t rows=(size_t)1<<(12+(g-1)*k);
            size_t count=rows*stride;
            size_t tailCount=f==3 && rtr1ScalarTail?4096:0;
            uint16_t *expanded=calloc(count+tailCount,sizeof(*expanded));
            if (!expanded) return nil;
            uint16_t base[4096];
            memcpy(base,v->lut->data,sizeof(base));
            for (size_t i=0;i<rows;i++)
                for (unsigned t=0;t<g;t++)
                    expanded[i*stride+t]=base[(i>>((g-1-t)*k))&4095u];
            if (tailCount) memcpy(expanded+count,base,sizeof(base));
            s.expandedLut=upload(dev,expanded,(count+tailCount)*sizeof(*expanded));
            free(expanded);
            if (!s.expandedLut) return nil;
        }
        locations[f]=sl->locations;
        [slabs addObject:s];
    }
    for (unsigned i=0;i<128*18;i++) {
        int32_t f=side->row_groups[2*i], loc=side->row_groups[2*i+1];
        if (f<0 || f>=7 || loc<0 || (size_t)loc>=locations[f]) return nil;
    }
    return slabs;
}

/* Only use the route-level shortcut when every expert/group has a unique
 * exact format/location. The general compactor handles aliased layouts. */
static BOOL unique_layout(const expert_side *side) {
    for (unsigned i=0;i<128*18;i++) {
        const int32_t *key=side->row_groups+2*i;
        for (unsigned j=0;j<i;j++) {
            const int32_t *other=side->row_groups+2*j;
            if (key[0]==other[0] && key[1]==other[1]) return NO;
        }
    }
    return YES;
}

packed_moe_region_layer *packed_moe_region_layer_create(
    const packed_moe_region_pipelines *pipelines, const expert_init *experts,
    const expert_fallback_view *view, const moe_router_init *router, const fast_router_init *fast) {
    if (!pipelines || !experts || !view || !router || !fast || !fast->data ||
        router->hidden_size!=2304 || router->intermediate_size!=1152 ||
        router->experts!=128 || router->top_k!=8 || fast->layer!=router->layer ||
        fast->experts!=128 || fast->hidden_size!=2304 ||
        !isfinite((float)router->route_scale) || router->router_bias.count!=128 ||
        router->gu_signs_in.count!=2304 || router->dn_signs_in.count!=1152) return NULL;
    @autoreleasepool { @try {
        RegionLayer *l=[RegionLayer new];
        l.pipelines=(__bridge RegionPipelines *)(void *)pipelines;
        id<MTLDevice> dev=l.pipelines.device;
        l.weight=upload(dev,fast->data,128*2304*2);
        l.bias=upload(dev,router->router_bias.data,128*4);
        l.guSigns=upload(dev,router->gu_signs_in.data,2304*4);
        l.dnSigns=upload(dev,router->dn_signs_in.data,1152*4);
        l.scale=(float)router->route_scale;
        if (!l.weight || !l.bias || !l.guSigns || !l.dnSigns) return NULL;
        if (!experts->gu.has_row_groups || !experts->dn.has_row_groups) {
            WholeSide *gu=load_whole(dev,&experts->gu,&view->gu,2304);
            WholeSide *dn=load_whole(dev,&experts->dn,&view->dn,1152);
            if (!gu || !dn) return NULL;
            l.whole=@[gu,dn];
            @synchronized (l.pipelines) {
                if (!l.pipelines.whole)
                    l.pipelines.whole=compile_set(dev,packed_moe_region_source,
                        @[@"moe_whole",@"moe_whole_inverse",@"moe_whole_raw"],YES,256);
                if (!l.pipelines.whole) return NULL;
            }
            return (__bridge_retained void *)l;
        }
        BOOL direct=l.pipelines.direct!=nil;
        NSArray *gu=load_side(dev,&experts->gu,&view->gu,NO,direct,l.pipelines.guWordInterleaved,
                              l.pipelines.rtr1ScalarTail);
        NSArray *dn=load_side(dev,&experts->dn,&view->dn,YES,direct,l.pipelines.dnWordInterleaved,
                              l.pipelines.rtr1ScalarTail);
        if (!gu || !dn) return NULL;
        if (direct) {
            id<MTLComputePipelineState> guPipeline=layer_direct_pipeline(l.pipelines,&experts->gu,NO);
            id<MTLComputePipelineState> dnPipeline=layer_direct_pipeline(l.pipelines,&experts->dn,YES);
            if (!guPipeline || !dnPipeline) return NULL;
            l.directPipelines=@[guPipeline,dnPipeline];
        }
        if (l.pipelines.quad || l.pipelines.matrixProjection) {
            l.guUnique=unique_layout(&experts->gu);
            l.dnUnique=unique_layout(&experts->dn);
        }
        l.slabs=@[gu,dn];
        id<MTLBuffer> guLayout=upload(dev,experts->gu.row_groups,128*18*8);
        id<MTLBuffer> dnLayout=upload(dev,experts->dn.row_groups,128*18*8);
        if (!guLayout || !dnLayout) return NULL;
        l.layouts=@[guLayout,dnLayout];
        if (direct) {
            NSMutableArray *sides=[NSMutableArray array];
            for (unsigned down=0;down<2;down++) {
                NSMutableArray *weights=[NSMutableArray array];
                /* Unreachable formats still have fixed signature slots. */
                id<MTLBuffer> placeholder=l.layouts[down];
                for (unsigned f=0;f<7;f++)
                    [weights addObjectsFromArray:@[placeholder,placeholder,placeholder]];
                for (RegionSlab *s in l.slabs[down]) {
                    NSUInteger i=3*s.format;
                    weights[i]=s.codes;
                    weights[i+1]=s.scales;
                    weights[i+2]=s.expandedLut ?: s.lut;
                }
                [sides addObject:weights];
            }
            l.directWeights=sides;
        }
        return (__bridge_retained void *)l;
    } @catch (NSException *exception) { (void)exception; return NULL; } }
}

static id<MTLBuffer> scratch(id<MTLDevice> device, NSUInteger length) {
    return [device newBufferWithLength:length options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
}

packed_moe_region_workspace *packed_moe_region_workspace_create(
    const packed_moe_region_pipelines *pipelines, size_t max_tokens) {
    if (!pipelines || !max_tokens || max_tokens>8) return NULL;
    @autoreleasepool { @try {
        RegionPipelines *p=(__bridge RegionPipelines *)(void *)pipelines;
        RegionWorkspace *w=[RegionWorkspace new];
        id<MTLDevice> dev=w.device=p.device;
        w.capacity=max_tokens;
        NSUInteger slots=max_tokens*8, total=slots*18;
        w.logits=scratch(dev,max_tokens*128*2); w.ids=scratch(dev,slots*4);
        w.weights=scratch(dev,slots*4); w.rotated=scratch(dev,max_tokens*2304*4);
        w.gu=scratch(dev,slots*2304*4); w.activation=scratch(dev,slots*1152*4);
        w.dn=scratch(dev,slots*2304*4);
        if (!w.logits || !w.ids || !w.weights || !w.rotated || !w.gu || !w.activation || !w.dn) return NULL;
        if (p.binPlan) {
            w.binPairs=scratch(dev,2*1152*8);
            w.binMajor=scratch(dev,16); w.binMinor=scratch(dev,16);
            if (!w.binPairs || !w.binMajor || !w.binMinor) return NULL;
        }
        NSMutableArray *locations=[NSMutableArray array], *mapping=[NSMutableArray array],
            *counter=[NSMutableArray array], *meta=[NSMutableArray array], *indirect=[NSMutableArray array];
        for (unsigned f=0;f<7;f++) {
            id a=scratch(dev,total*4), b=scratch(dev,total*(p.matrixProjection?64:p.quad?32:16)), c=scratch(dev,4),
                d=scratch(dev,16), e=scratch(dev,12);
            if (!a || !b || !c || !d || !e) return NULL;
            [locations addObject:a]; [mapping addObject:b]; [counter addObject:c];
            [meta addObject:d]; [indirect addObject:e];
        }
        w.locations=locations; w.mapping=mapping; w.counter=counter; w.meta=meta; w.indirect=indirect;
        return (__bridge_retained void *)w;
    } @catch (NSException *exception) { (void)exception; return NULL; } }
}

static void bind(id<MTLComputeCommandEncoder> e, NSArray *buffers) {
    for (NSUInteger i=0;i<buffers.count;i++) [e setBuffer:buffers[i] offset:0 atIndex:i];
}

/* For direct dispatches, include all bound buffers, including reads which
 * the next visit may overwrite. The plan/indirect path retains its full
 * scope barriers, including the transition to indirect dispatch. */
static void end_kernel(id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> e,
                       NSArray *buffers) {
    if (e!=native_shared_encoder(command)) {
        [e endEncoding];
        return;
    }
    if (buffers.count>64) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    id<MTLBuffer> dependencies[64];
    for (NSUInteger i=0;i<buffers.count;++i) dependencies[i]=buffers[i];
    native_buffer_barrier(e,dependencies,buffers.count);
}

static BOOL encode_kernel(id<MTLCommandBuffer> command, id<MTLComputePipelineState> pipeline,
                          NSArray *buffers, const void *constants, NSUInteger length,
                          MTLSize grid, NSUInteger threads, NSString *stage) {
    id<MTLComputeCommandEncoder> e=native_stage_encoder(command,stage);
    if (!e) return NO;
    @try {
        [e setComputePipelineState:pipeline]; bind(e,buffers);
        if (length) [e setBytes:constants length:length atIndex:buffers.count];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    } @finally { end_kernel(command,e,buffers); }
    return YES;
}

static BOOL encode_side(id<MTLCommandBuffer> command, RegionLayer *l, RegionWorkspace *w,
                        id<MTLBuffer> x, id<MTLBuffer> raw, id<MTLBuffer> out,
                        uint32_t tokens, BOOL down, BOOL paired) {
    if (l.whole) {
        WholeSide *side=l.whole[down];
        uint32_t n=down?1152:2304;
        NSArray *buffers=[@[x,raw,w.ids,out] arrayByAddingObjectsFromArray:side.buffers];
        if (!encode_kernel(command,l.pipelines.whole[0],buffers,&n,sizeof(n),
            MTLSizeMake(288,tokens*8,1),256,down?@"moe_down":@"moe_gate_up")) return NO;
        return !side.signs || encode_kernel(command,l.pipelines.whole[1],
            @[out,side.signs,w.ids,side.buffers[0]],NULL,0,
            MTLSizeMake(tokens*8,1,1),256,down?@"moe_down":@"moe_gate_up");
    }
    NSArray<RegionSlab *> *slabs=l.slabs[down];
    if ((tokens==1 || l.pipelines.batchDirect) && l.pipelines.direct) {
        NSArray *buffers=[@[x,w.ids,l.layouts[down],out] arrayByAddingObjectsFromArray:l.directWeights[down]];
        if (l.pipelines.binPlan) {
            if (!w.binPairs || !w.binMajor || !w.binMinor) return NO;
            uint32_t shape[]={tokens,down?1u:0u};
            id<MTLComputeCommandEncoder> plan=native_stage_encoder(command,
                down?@"moe_down_plan":@"moe_gate_up_plan");
            if (!plan) return NO;
            @try {
                [plan setComputePipelineState:l.pipelines.binPlan];
                bind(plan,@[w.ids,l.layouts[down],w.binPairs,w.binMajor,w.binMinor]);
                [plan setBytes:shape length:sizeof(shape) atIndex:5];
                [plan dispatchThreadgroups:MTLSizeMake(1,1,1)
                    threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            } @finally { native_stage_end(command,plan); }
            id<MTLComputeCommandEncoder> e=native_stage_encoder(command,down?@"moe_down":@"moe_gate_up");
            if (!e) return NO;
            @try {
                NSArray *args=@[w.binMajor,w.binMinor];
                for (unsigned bin=0;bin<2;bin++) {
                    [e setComputePipelineState:l.pipelines.directBins[down*2+bin]];
                    bind(e,[buffers arrayByAddingObjectsFromArray:@[w.binPairs,args[bin]]]);
                    [e dispatchThreadgroupsWithIndirectBuffer:args[bin] indirectBufferOffset:0
                        threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                }
            } @finally { native_stage_end(command,e); }
            return YES;
        }
        /* 4608 four-row blocks, 16 GU or 32 DN blocks per 256-thread
         * group. Route-local owns one pair; persistent is capped at 160.
         * The optional second grid dimension repeats the exact T1 grid
         * independently for each token, without regrouping expert rows. */
        NSUInteger threads=(l.pipelines.acceptedGeometry || l.pipelines.routeLocalGeometry)?256:128;
        NSUInteger groups=l.pipelines.routeLocalGeometry?8*18:
            l.pipelines.acceptedGeometry?(down?144:160):8*18*2;
        return encode_kernel(command,l.directPipelines[down],buffers,NULL,0,
            MTLSizeMake(groups,tokens,1),threads,down?@"moe_down":@"moe_gate_up");
    }
    NSArray *plan=l.pipelines.plan;
    BOOL matrix=paired && tokens>1 && l.pipelines.matrixProjection;
    BOOL quad=paired && tokens>1 && (matrix || l.pipelines.quad);
    if (quad && [(id<MTLBuffer>)w.mapping[0] length]<w.capacity*8*18*(matrix?64:32)) return NO;
    id<MTLComputeCommandEncoder> e=native_stage_encoder(command,down?@"moe_down_plan":@"moe_gate_up_plan");
    if (!e) return NO;
    @try {
        for (RegionSlab *s in slabs) {
            [e setComputePipelineState:plan[0]]; bind(e,@[w.counter[s.format]]);
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (RegionSlab *s in slabs) {
            unsigned f=s.format;
            [e setComputePipelineState:plan[quad?4:paired?1:3]];
            bind(e,@[w.ids,l.layouts[down],w.locations[f],w.mapping[f],w.counter[f]]);
            BOOL unique=quad && (down?l.dnUnique:l.guUnique);
            uint32_t shape[]={tokens,8,18,f|(down?256u:0u)|(unique?512u:0u)};
            [e setBytes:shape length:sizeof(shape) atIndex:5];
            [e dispatchThreads:MTLSizeMake(tokens*8*18,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (RegionSlab *s in slabs) {
            unsigned f=s.format;
            [e setComputePipelineState:plan[2]]; bind(e,@[w.counter[f],w.meta[f],w.indirect[f]]);
            uint32_t shape[]={128,160};
            [e setBytes:shape length:sizeof(shape) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
    } @finally { native_stage_end(command,e); }
    e=native_stage_encoder(command,down?@"moe_down":@"moe_gate_up");
    if (!e) return NO;
    @try {
        NSArray *pipelines=matrix?l.pipelines.matrixProjection:quad?l.pipelines.quad:paired?l.pipelines.paired:l.pipelines.scalar;
        for (RegionSlab *s in slabs) {
            unsigned f=s.format;
            [e setComputePipelineState:pipelines[down*7+f]];
            bind(e,@[x,s.codes,s.scales,s.lut,w.locations[f],w.meta[f],out,w.mapping[f]]);
            [e dispatchThreadgroupsWithIndirectBuffer:w.indirect[f] indirectBufferOffset:0
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
    } @finally { native_stage_end(command,e); }
    return YES;
}

static BOOL encode_activation(id<MTLCommandBuffer> command, RegionLayer *l,
    RegionWorkspace *w, size_t tokens, const float caps[2]) {
    NSArray *glue=l.pipelines.glue;
    if (!l.pipelines.paley)
        return encode_kernel(command,glue[1],@[w.gu,l.dnSigns,w.activation],
            caps,2*sizeof(float),MTLSizeMake(tokens*8,1,1),256,@"moe_activation");
    id<MTLComputeCommandEncoder> e=native_stage_encoder(command,@"moe_activation");
    if (!e) return NO;
    @try {
        [e setComputePipelineState:glue[4]];
        bind(e,@[w.gu,l.dnSigns,w.activation]);
        [e setBytes:caps length:2*sizeof(float) atIndex:3];
        [e setBuffer:l.pipelines.paley offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(tokens*8,1,1)
            threadsPerThreadgroup:MTLSizeMake(288,1,1)];
    } @finally { end_kernel(command,e,@[w.gu,l.dnSigns,w.activation,l.pipelines.paley]); }
    return YES;
}

static int region_encode(const packed_moe_region_layer *layer,
    packed_moe_region_workspace *workspace, void *command, void *hidden, void *output,
    size_t tokens, float gate_cap, float up_cap, int paired,
    native_conv_config *conv, void *history, void *weight, void *residual) {
    if (!layer || !workspace || !command || !hidden || !output || !tokens || tokens>8 ||
        !isfinite(gate_cap) || gate_cap<=0 || !isfinite(up_cap) || up_cap<=0 ||
        (paired!=0 && paired!=1)) return 0;
    @autoreleasepool { @try {
        RegionLayer *l=(__bridge RegionLayer *)(void *)layer;
        RegionWorkspace *w=(__bridge RegionWorkspace *)workspace;
        id<MTLCommandBuffer> cmd=(__bridge id<MTLCommandBuffer>)command;
        id<MTLBuffer> x=(__bridge id<MTLBuffer>)hidden, out=(__bridge id<MTLBuffer>)output;
        id<MTLDevice> dev=l.pipelines.device;
        size_t bytes=tokens*2304*4;
        if (tokens>w.capacity || w.device!=dev || cmd.device!=dev || x.device!=dev || out.device!=dev ||
            cmd.status!=MTLCommandBufferStatusNotEnqueued || !cmd.retainedReferences ||
            x.length<bytes || out.length<bytes || x.hazardTrackingMode==MTLHazardTrackingModeUntracked ||
            out.hazardTrackingMode==MTLHazardTrackingModeUntracked) return 0;
        NSArray *convBuffers=nil;
        if (conv) {
            size_t sizes[NC_BUFFER_COUNT];
            if (!l.pipelines.reduceConv || tokens!=1 || conv->tokens!=1 || conv->channels!=2304 ||
                conv->heads || conv->hidden || !conv->residual || !native_conv_sizes(conv,1,sizes) ||
                !history || !weight || !residual) return 0;
            convBuffers=@[(__bridge id<MTLBuffer>)history,(__bridge id<MTLBuffer>)weight,
                (__bridge id<MTLBuffer>)residual,out];
            unsigned slots[]={NC_HISTORY,NC_WEIGHT,NC_RESIDUAL,NC_OUTPUT};
            for (unsigned i=0;i<4;++i) {
                id<MTLBuffer> b=convBuffers[i];
                if (b.device!=dev || b.length<sizes[slots[i]] || b.hazardTrackingMode==MTLHazardTrackingModeUntracked || b==x) return 0;
                for (unsigned j=0;j<i;++j) if (b==convBuffers[j]) return 0;
            }
        }
        NSArray *route=l.pipelines.route, *glue=l.pipelines.glue;
        float caps[]={gate_cap,up_cap}, scale=l.scale;
        uint32_t shape[]={(uint32_t)tokens,8};
        /* Router scale is argument 2, before route outputs. */
        if (!encode_kernel(cmd,route[0],@[x,l.weight,w.logits],NULL,0,
            MTLSizeMake(l.pipelines.routerPair?64:128,tokens,1),32,@"moe_router")) return 0;
        id<MTLComputeCommandEncoder> e=native_stage_encoder(cmd,@"moe_router");
        if (!e) return 0;
        @try {
            [e setComputePipelineState:route[1]]; bind(e,@[w.logits,l.bias]);
            [e setBytes:&scale length:sizeof(scale) atIndex:2];
            [e setBuffer:w.ids offset:0 atIndex:3]; [e setBuffer:w.weights offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(1,tokens,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        } @finally { end_kernel(cmd,e,@[w.logits,l.bias,w.ids,w.weights]); }
        BOOL matrix=l.pipelines.paley!=nil;
        NSArray *rotation=matrix?@[x,l.guSigns,w.rotated,l.pipelines.paley]:@[x,l.guSigns,w.rotated];
        return encode_kernel(cmd,glue[matrix?3:0],rotation,NULL,0,MTLSizeMake(tokens,1,1),matrix?288:256,@"moe_rotation") &&
            encode_side(cmd,l,w,w.rotated,x,w.gu,(uint32_t)tokens,NO,paired) &&
            encode_activation(cmd,l,w,tokens,caps) &&
            (!l.whole[1].nv || encode_kernel(cmd,l.pipelines.whole[2],
                @[w.gu,w.activation,w.ids,l.whole[1].buffers[0]],caps,sizeof(caps),
                MTLSizeMake(tokens*8,1,1),256,@"moe_activation")) &&
            encode_side(cmd,l,w,w.activation,w.activation,w.dn,(uint32_t)tokens,YES,paired) &&
            (conv ? encode_kernel(cmd,l.pipelines.reduceConv,[@[w.dn,w.weights] arrayByAddingObjectsFromArray:convBuffers],
                conv,sizeof(*conv),MTLSizeMake(9,1,1),256,@"moe_reduce_conv") :
            encode_kernel(cmd,glue[2],@[w.dn,w.weights,out],shape,sizeof(shape),MTLSizeMake(tokens*9,1,1),256,@"moe_reduce"));
    } @catch (NSException *exception) { (void)exception; return 0; } }
}

int packed_moe_region_encode(const packed_moe_region_layer *layer,
    packed_moe_region_workspace *workspace, void *command, void *hidden, void *output,
    size_t tokens, float gate_cap, float up_cap, int paired) {
    return region_encode(layer,workspace,command,hidden,output,tokens,gate_cap,up_cap,paired,NULL,NULL,NULL,NULL);
}

int packed_moe_region_encode_conv_t1(const packed_moe_region_layer *layer,
    packed_moe_region_workspace *workspace, void *command, void *hidden,
    size_t tokens, float gate_cap, float up_cap, int paired,
    native_conv_config config, void *history, void *weight, void *residual, void *output) {
    return region_encode(layer,workspace,command,hidden,output,tokens,gate_cap,up_cap,paired,&config,history,weight,residual);
}
