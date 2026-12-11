#import "native_model_checkpoint.h"
#import "native_ssd_stream_metal.h"
#include "native_ssd_adaptive.h"
#include "native_build_features.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include "native_ssd_slot.h"
#include "native_ssd_feature_predictor.h"

typedef struct {
    native_ssd_slot *slot;
    native_ssd_stage *stage;
    native_ssd_staged predicted;
    float *capture, *proxy;
    uint32_t heads, dim, width, offset;
    size_t visit;
    int ok;
} checkpoint_feature_visit;
typedef struct {
    pthread_t thread;
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    int initialized, thread_started, stop, pending, active, done, has_prediction;
    uint32_t rows, base, sink, top, max_rows, query_width;
    size_t count;
    float threshold;
    checkpoint_feature_visit *visits;
    native_ssd_feature_predictor *bank;
    native_ssd_stage *actual_stage, *index_stage;
    native_ssd_feature_replay *replay;
    native_ssd_feature_replay_stats replay_stats;
    float *queries, *training;
    double seconds;
    uint64_t read_bytes;
    native_model_ssd_feature_stats stats;
} checkpoint_feature;
static void checkpoint_feature_join(checkpoint_feature *);
static void checkpoint_feature_destroy(checkpoint_feature *);

/* Snapshot all Metal buffer addresses on the caller thread. The worker uses
 * only CPU staging and shared-memory writes, never Metal methods or commands. */
typedef struct {
    native_ssd_slot *slot;
    native_layer_ssd_history *history;
    native_kv_config config;
    void *pages, *descriptors, *selection;
    native_ssd_sink_retention *retention;
} checkpoint_ssd_prefetch_layer;
typedef struct {
    pthread_t thread;
    int active, joined, done, ok;
    uint32_t rows, base, sink, recent, resident_recent;
    size_t count;
    native_ssd_stage *stage;
    checkpoint_ssd_prefetch_layer *layers;
    double seconds;
} checkpoint_ssd_prefetch;
static int checkpoint_ssd_join(checkpoint_ssd_prefetch *job,
    native_model_ssd_prefetch_stats *stats);

@interface ModelCheckpoint : NSObject {
@public
    native_model_checkpoint_plan plan;
    native_model_metal_pipelines pipelines;
    native_model_metal_bindings bindings;
    native_model_metal_workspace workspace;
    native_model_metal_pending pending;
    native_layer_checkpoint_pipelines *layer_pipelines;
    native_layer_checkpoint_weights **weights;
    native_layer_checkpoint_scratch *scratch;
    native_model_metal_layer *layers;
    native_layer_metal_bindings *visits;
    native_kv_transaction *kv;
    native_conv_transaction (*conv)[NLC_COUNT];
    id<MTLBuffer> __unsafe_unretained *queries;
    id<MTLBuffer> __unsafe_unretained (*kv_history)[2];
    id<MTLBuffer> __unsafe_unretained (*cold_history)[2];
    native_kv_tiers *tiers;
    native_ssd_slot **ssd_slots;
    native_layer_ssd_history *ssd_history;
    native_ssd_append_source *ssd_sources;
    native_ssd_stage *ssd_stage;
    native_ssd_sink_retention *ssd_retention;
    uint32_t ssd_sink, ssd_recent, ssd_width, ssd_resident_recent, ssd_max_pages;
    native_model_ssd_ranked_stats ranked;
    size_t ssd_count;
    checkpoint_ssd_prefetch ssd_prefetch;
    native_model_ssd_prefetch_stats ssd_prefetch_stats;
    checkpoint_feature *ssd_feature;
    native_ssd_adaptive *stream_plan;
    native_ssd_stage *stream_stage;
    double *stream_upper;
    uint32_t stream_capacity, stream_chunk;
    id<MTLBuffer> stream_buffers[5];
    id<MTLComputePipelineState> stream_pipeline;
    id<MTLCommandQueue> stream_queue;
}
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) NSMutableArray *owners;
@property(nonatomic,strong) id<MTLCommandBuffer> command;
@end
@implementation ModelCheckpoint
- (void)dealloc {
    checkpoint_ssd_join(&ssd_prefetch,&ssd_prefetch_stats);
    checkpoint_feature_destroy(ssd_feature);
    native_ssd_adaptive_destroy(stream_plan);
    native_ssd_stage_destroy(stream_stage);
    free(stream_upper);
    free(ssd_prefetch.layers);
    if (weights) for (size_t i=0;i<plan.cache.layers;++i) native_layer_checkpoint_weights_free(weights[i]);
    native_layer_checkpoint_scratch_free(scratch);
    native_layer_checkpoint_pipelines_free(layer_pipelines);
    if (ssd_slots) for (size_t i=0;i<plan.cache.slot_count;++i)
        native_ssd_slot_destroy(ssd_slots[i]);
    native_ssd_stage_destroy(ssd_stage);
    free(ssd_slots); free(ssd_history); free(ssd_sources); free(ssd_retention);
    free(weights); free(layers); free(visits); free(kv); free(conv); free(queries); free(kv_history); free(cold_history); free(tiers);
    native_model_checkpoint_plan_free(&plan);
}
@end

static double checkpoint_ssd_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static int checkpoint_ssd_join(checkpoint_ssd_prefetch *job,
    native_model_ssd_prefetch_stats *stats) {
    if (!job->active) return 1;
    if (!job->joined) {
        double start=checkpoint_ssd_clock();
        if (__atomic_load_n(&job->done,__ATOMIC_ACQUIRE)) ++stats->ready_before_wait;
        if (pthread_join(job->thread,NULL)) return 0;
        stats->wait_seconds+=checkpoint_ssd_clock()-start;
        stats->worker_seconds+=job->seconds;
        ++stats->completed;
        if (!job->ok) ++stats->failures;
        job->joined=1;
    }
    return job->ok;
}
static void checkpoint_ssd_discard(ModelCheckpoint *o) {
    if (!o->ssd_prefetch.active) return;
    checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats);
    ++o->ssd_prefetch_stats.discarded;
    o->ssd_prefetch.active=0;
}

static id<MTLBuffer> buffer(ModelCheckpoint *o, size_t bytes, const void *data) {
    if (!bytes || bytes>o.device.maxBufferLength) return nil;
    id<MTLBuffer> b=data?[o.device newBufferWithBytes:data length:bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked]:
        [o.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    if (b) [o.owners addObject:b];
    return b;
}
static id<MTLBuffer> shared_buffer(ModelCheckpoint *o,size_t bytes) {
    if (!bytes || bytes>o.device.maxBufferLength) return nil;
    id<MTLBuffer> b=[o.device newBufferWithLength:bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (b) [o.owners addObject:b];
    return b;
}

static void *checkpoint_feature_worker(void *arg) {
    checkpoint_feature *f=arg;
    pthread_mutex_lock(&f->mutex);
    for (;;) {
        while (!f->pending && !f->stop) pthread_cond_wait(&f->condition,&f->mutex);
        if (f->stop) break;
        f->pending=0;
        pthread_mutex_unlock(&f->mutex);
        double start=checkpoint_ssd_clock();
        f->read_bytes=0;
        native_ssd_visibility visibility[8];
        for (uint32_t r=0;r<f->rows;++r)
            visibility[r]=(native_ssd_visibility){f->base,f->base,f->base};
        for (size_t i=0;i<f->count;++i) {
            checkpoint_feature_visit *v=&f->visits[i];
            native_ssd_stats before={0},after={0};
            native_ssd_slot_stats(v->slot,&before);
            v->ok=native_ssd_stage_run(v->stage,v->slot,v->proxy,f->rows,
                v->heads,v->dim,visibility,f->sink,f->top,&v->predicted);
            native_ssd_slot_stats(v->slot,&after);
            f->read_bytes+=after.read_bytes-before.read_bytes;
        }
        f->seconds=checkpoint_ssd_clock()-start;
        pthread_mutex_lock(&f->mutex);
        f->done=1;
        pthread_cond_broadcast(&f->condition);
    }
    pthread_mutex_unlock(&f->mutex);
    return NULL;
}
static void checkpoint_feature_join(checkpoint_feature *f) {
    if (!f || !f->active) return;
    double start=checkpoint_ssd_clock();
    pthread_mutex_lock(&f->mutex);
    while (!f->done) pthread_cond_wait(&f->condition,&f->mutex);
    pthread_mutex_unlock(&f->mutex);
    f->stats.wait_seconds+=checkpoint_ssd_clock()-start;
    f->stats.worker_seconds+=f->seconds;
    f->stats.extra_read_bytes+=f->read_bytes;
    ++f->stats.completed;
    for (size_t i=0;i<f->count;++i) if (!f->visits[i].ok) ++f->stats.failures;
    f->active=0;
}
static void checkpoint_feature_destroy(checkpoint_feature *f) {
    if (!f) return;
    checkpoint_feature_join(f);
    if (f->thread_started) {
        pthread_mutex_lock(&f->mutex);
        f->stop=1; pthread_cond_signal(&f->condition);
        pthread_mutex_unlock(&f->mutex);
        pthread_join(f->thread,NULL);
    }
    if (f->initialized) {
        pthread_cond_destroy(&f->condition); pthread_mutex_destroy(&f->mutex);
    }
    if (f->visits) for (size_t i=0;i<f->count;++i) {
        native_ssd_stage_destroy(f->visits[i].stage);
        free(f->visits[i].proxy);
    }
    native_ssd_stage_destroy(f->actual_stage); native_ssd_stage_destroy(f->index_stage);
    native_ssd_feature_replay_destroy(f->replay);
    native_ssd_feature_predictor_destroy(f->bank);
    free(f->queries); free(f->training); free(f->visits); free(f);
}
int native_model_checkpoint_ssd_feature_enable(native_model_checkpoint *owner,
    uint32_t exemplars,float threshold,uint32_t top) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->pending.command || !exemplars || exemplars>64 ||
        !top || top>16 || !isfinite(threshold) || threshold< -1 || threshold>1) return 0;
    if (!o->ssd_count) return 1;
    if (o->ranked.enabled && top!=o->ssd_recent) return 0;
    if (o->ssd_feature) return o->ssd_feature->stats.exemplar_capacity==exemplars &&
        o->ssd_feature->top==top && o->ssd_feature->threshold==threshold;
    if (!checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats)) return 0;
    checkpoint_feature *f=calloc(1,sizeof(*f));
    if (!f) return 0;
    NSMutableArray *captures=[NSMutableArray array];
    id<MTLBuffer> output=nil;
    f->max_rows=o->plan.rows; f->sink=o->ssd_sink; f->top=top; f->threshold=threshold;
    size_t slots=o->plan.cache.slot_count;
    f->visits=calloc(slots,sizeof(*f->visits));
    if (!f->visits || f->max_rows>8) goto fail;
    uint64_t width=(uint64_t)(o->ssd_sink/8+!!(o->ssd_sink%8))+top+1;
    uint64_t maxpages=8*((uint64_t)(o->ssd_sink/8+!!(o->ssd_sink%8))+
        (uint64_t)f->max_rows*top+1);
    if (width>UINT32_MAX || maxpages>UINT32_MAX) goto fail;
    for (size_t s=0;s<slots;++s) {
        size_t k=o->plan.visit_kv[s];
        if (!o->ssd_slots[k]) continue;
        native_attention_prep_config c=o->visits[s].prep;
        checkpoint_feature_visit *v=&f->visits[f->count++];
        v->slot=o->ssd_slots[k]; v->visit=s; v->heads=c.heads; v->dim=c.dim;
        v->width=c.heads*c.dim; v->offset=f->query_width;
        if (v->width>UINT32_MAX-f->query_width) goto fail;
        f->query_width+=v->width;
        size_t bytes=(size_t)f->max_rows*v->width*sizeof(float);
        id<MTLBuffer> scratch=[o.device newBufferWithLength:bytes
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        id<MTLBuffer> archive=[o.device newBufferWithLength:bytes
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!scratch || !archive) goto fail;
        [captures addObject:scratch]; [captures addObject:archive];
        v->capture=archive.contents;
        v->proxy=malloc(bytes);
        v->stage=native_ssd_stage_create(f->max_rows*c.heads,(uint32_t)width,(uint32_t)maxpages);
        if (!v->proxy || !v->stage) goto fail;
        f->stats.capture_bytes+=2*bytes;
        f->stats.allocated_bytes+=bytes+native_ssd_stage_allocated_bytes(v->stage);
    }
    if (!f->count || f->query_width>SIZE_MAX/sizeof(float)/f->max_rows) goto fail;
    f->bank=native_ssd_feature_predictor_create(2304,f->query_width,exemplars);
    size_t querybytes=(size_t)f->max_rows*f->query_width*sizeof(float);
    f->queries=malloc(querybytes); f->training=malloc(querybytes);
    f->actual_stage=native_ssd_stage_create(f->max_rows*24,(uint32_t)width,(uint32_t)maxpages);
    f->index_stage=native_ssd_stage_create(f->max_rows*24,(uint32_t)width,(uint32_t)maxpages);
    if (!f->bank || !f->queries || !f->training || !f->actual_stage || !f->index_stage) goto fail;
    output=[o.device newBufferWithLength:o->plan.row_bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (!output) goto fail;
    f->stats.capture_bytes+=o->plan.row_bytes;
    f->stats.allocated_bytes+=sizeof(*f)+slots*sizeof(*f->visits)+2*querybytes+
        native_ssd_feature_predictor_bytes(f->bank)+
        native_ssd_stage_allocated_bytes(f->actual_stage)+
        native_ssd_stage_allocated_bytes(f->index_stage)+f->stats.capture_bytes;
    /* Same hot-cache budget for observe-only and prefetch modes. Its payload is
     * reused by ordinary unchanged-policy staging, not merely advisory copies. */
    uint64_t hotpages=8*width;
    if (hotpages>UINT32_MAX || f->stats.allocated_bytes+
        hotpages*4120*o->ssd_count>(uint64_t)1024*1024*1024) goto fail;
    for (size_t s=0;s<slots;++s) if (o->ssd_slots[s]) {
        if (!native_ssd_slot_set_hot_pages(o->ssd_slots[s],(uint32_t)hotpages)) goto fail;
        f->stats.hot_cache_bytes+=native_ssd_slot_hot_allocated_bytes(o->ssd_slots[s]);
    }
    f->stats.allocated_bytes+=f->stats.hot_cache_bytes;
    if (pthread_mutex_init(&f->mutex,NULL)) goto fail;
    if (pthread_cond_init(&f->condition,NULL)) { pthread_mutex_destroy(&f->mutex); goto fail; }
    f->initialized=1;
    if (pthread_create(&f->thread,NULL,checkpoint_feature_worker,f)) goto fail;
    f->thread_started=1;
    for (size_t i=0;i<f->count;++i) {
        o->visits[f->visits[i].visit].prepared_q_capture=captures[2*i];
        o->visits[f->visits[i].visit].prepared_q_archive=captures[2*i+1];
    }
    [o.owners addObjectsFromArray:captures]; [o.owners addObject:output];
    o->workspace.output=output;
    f->stats.enabled=1; f->stats.visits=f->count;
    f->stats.top_pages=top; f->stats.exemplar_capacity=exemplars;
    o->ssd_feature=f;
    return 1;
fail:
    checkpoint_feature_destroy(f);
    return 0;
}
int native_model_checkpoint_ssd_feature_prefetch(native_model_checkpoint *owner,
    const float *features,uint32_t rows,size_t stride) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->pending.command || !rows || rows>o->plan.rows) return 0;
    checkpoint_feature *f=o->ssd_feature;
    if (!f) return 1;
    checkpoint_feature_join(f);
    f->has_prediction=0;
    f->stats.requested_rows+=rows;
    if (!checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats)) return 0;
    double start=checkpoint_ssd_clock();
    float similarities[8];
    int ok=native_ssd_feature_predictor_predict(f->bank,features,stride,rows,
        f->threshold,f->queries,f->query_width,similarities,NULL);
    f->stats.prediction_seconds+=checkpoint_ssd_clock()-start;
    if (!ok) { ++f->stats.fallback; return 1; }
    for (size_t i=0;i<f->count;++i) {
        checkpoint_feature_visit *v=&f->visits[i];
        for (uint32_t r=0;r<rows;++r)
            memcpy(v->proxy+(size_t)r*v->width,
                f->queries+(size_t)r*f->query_width+v->offset,v->width*sizeof(float));
    }
    for (uint32_t r=0;r<rows;++r) f->stats.similarity_sum+=similarities[r];
    f->rows=rows; f->base=o->conv[0][0].committed.old;
    f->has_prediction=1; f->active=1; f->done=0;
    ++f->stats.submitted; f->stats.predicted_rows+=rows;
    pthread_mutex_lock(&f->mutex);
    f->pending=1; pthread_cond_signal(&f->condition);
    pthread_mutex_unlock(&f->mutex);
    return 1;
}
int native_model_checkpoint_ssd_feature_stats(const native_model_checkpoint *owner,
    native_model_ssd_feature_stats *stats) {
    if (!owner || !stats) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    memset(stats,0,sizeof(*stats));
    checkpoint_feature *f=o->ssd_feature;
    if (!f) return 1;
    checkpoint_feature_join(f);
    if (!checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats)) return 0;
    *stats=f->stats;
    stats->exemplar_count=native_ssd_feature_predictor_count(f->bank);
    for (size_t s=0;s<o->plan.cache.slot_count;++s) if (o->ssd_slots[s]) {
        native_ssd_stats slot;
        if (!native_ssd_slot_stats(o->ssd_slots[s],&slot)) return 0;
        stats->hot_cache_hits+=slot.page_hits;
        stats->slot_read_bytes+=slot.read_bytes;
    }
    return 1;
}
int native_model_checkpoint_ssd_feature_replay_enable(native_model_checkpoint *owner) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->pending.command) return 0;
    if (!o->ssd_count) return 1;
    checkpoint_feature *f=o->ssd_feature;
    if (!f) return 0;
    if (f->replay) return 1;
    checkpoint_feature_join(f);
    if (!checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats)) return 0;
    uint32_t width=f->sink/8+!!(f->sink%8)+f->top+1;
    uint32_t pages=8*(f->sink/8+!!(f->sink%8)+f->max_rows*f->top+1);
    f->replay=native_ssd_feature_replay_create(f->max_rows*24,width,pages);
    if (!f->replay) return 0;
    if (native_ssd_feature_replay_bytes(f->replay)>
        (uint64_t)1024*1024*1024-f->stats.allocated_bytes) {
        native_ssd_feature_replay_destroy(f->replay); f->replay=NULL; return 0;
    }
    f->stats.allocated_bytes+=native_ssd_feature_replay_bytes(f->replay);
    return 1;
}
int native_model_checkpoint_ssd_feature_replay_stats(const native_model_checkpoint *owner,
    native_ssd_feature_replay_stats *stats) {
    if (!owner || !stats) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)(void *)owner;
    if (o.command || o->pending.command) return 0;
    *stats=o->ssd_feature?o->ssd_feature->replay_stats:(native_ssd_feature_replay_stats){0};
    return 1;
}
static void checkpoint_feature_finish(ModelCheckpoint *o,uint32_t accepted) {
    checkpoint_feature *f=o->ssd_feature;
    if (!f) return;
    checkpoint_feature_join(f);
    uint32_t base=o->conv[0][0].committed.old;
    uint32_t rows=o->pending.rows>1?o->pending.rows-1:0;
    if (f->has_prediction && f->base==base && rows>f->rows) rows=f->rows;
    if (rows>accepted) rows=accepted;
    double start=checkpoint_ssd_clock();
    native_ssd_visibility visibility[8];
    for (uint32_t r=0;r<rows;++r) visibility[r]=(native_ssd_visibility){base,base,base};
    if (rows) f->stats.evaluated_rows+=rows;
    int covered=f->has_prediction && f->base==base;
    for (size_t i=0;i<f->count;++i) if (!f->visits[i].ok) covered=0;
    if (covered) f->stats.covered_rows+=rows;
    for (size_t i=0;i<f->count;++i) {
        checkpoint_feature_visit *v=&f->visits[i];
        if (rows) {
            native_ssd_staged actual,index;
            native_ssd_feature_recall recall;
            if (native_ssd_stage_select(f->actual_stage,v->slot,v->capture,rows,
                v->heads,v->dim,visibility,f->sink,f->top,&actual) &&
                native_ssd_stage_select(f->index_stage,v->slot,NULL,rows,
                v->heads,v->dim,visibility,f->sink,f->top,&index) &&
                native_ssd_feature_predictor_recall(&index,&actual,rows*v->heads,f->sink,&recall)) {
                f->stats.actual_pages+=recall.actual_pages;
                f->stats.index_pages+=recall.predicted_pages;
                f->stats.index_matched_pages+=recall.matched_pages;
                if (f->has_prediction && f->base==base && v->ok &&
                    native_ssd_feature_predictor_recall(&v->predicted,&actual,
                        rows*v->heads,f->sink,&recall)) {
                    f->stats.predicted_pages+=recall.predicted_pages;
                    f->stats.matched_pages+=recall.matched_pages;
                    f->stats.covered_actual_pages+=recall.actual_pages;
                }
            } else ++f->stats.failures;
            if (f->replay) {
                native_ssd_stats before={0},after={0};
                native_ssd_slot_stats(v->slot,&before);
                native_ssd_feature_replay_run(f->replay,v->slot,v->capture,
                    covered?v->proxy:NULL,rows,v->heads,v->dim,visibility,
                    f->sink,f->top,&f->replay_stats);
                native_ssd_slot_stats(v->slot,&after);
                f->stats.diagnostic_read_bytes+=after.read_bytes-before.read_bytes;
            }
        }
        for (uint32_t r=0;r<accepted;++r)
            memcpy(f->training+(size_t)r*f->query_width+v->offset,
                v->capture+(size_t)r*v->width,v->width*sizeof(float));
    }
    f->stats.diagnostic_seconds+=checkpoint_ssd_clock()-start;
    f->has_prediction=0;
}

static int ssd_option(const char *name,uint32_t fallback,uint32_t *out) {
    const char *text=getenv(name);
    if (!text) { *out=fallback; return 1; }
    char *end=NULL;
    unsigned long value=strtoul(text,&end,10);
    if (!*text || *end || value>UINT32_MAX) return 0;
    *out=(uint32_t)value;
    return 1;
}

static int setup_ssd(ModelCheckpoint *o,id<MTLLibrary> library) {
    const char *directory=getenv("NATIVE_SSD_DIR");
    if (!directory || !*directory) return 1;
    uint32_t workers, ordered, grouped, retain_sink, ranked;
    if (!ssd_option("NATIVE_SSD_ORDERED_SPLIT_K",0,&ordered) || ordered>1 ||
        !ssd_option("NATIVE_SSD_ORDERED_GROUPED",0,&grouped) || grouped>1 ||
        (grouped && !ordered) ||
        !ssd_option("NATIVE_SSD_SINK_TOKENS",32,&o->ssd_sink) ||
        !ssd_option("NATIVE_SSD_RECENT_PAGES",128,&o->ssd_recent) ||
        !ssd_option("NATIVE_SSD_READ_WORKERS",1,&workers) ||
        !ssd_option("NATIVE_SSD_RESIDENT_RECENT",0,&o->ssd_resident_recent) ||
        !ssd_option("NATIVE_SSD_RETAIN_SINK",0,&retain_sink) ||
        !ssd_option("NATIVE_SSD_ACTUAL_Q_RANKED",0,&ranked) || ranked>1 ||
        retain_sink>1 || (retain_sink && !o->ssd_resident_recent) ||
        o->ssd_resident_recent>1 ||
        !workers || workers>NATIVE_SSD_MAX_READ_WORKERS) return 0;
    uint64_t budget=((uint64_t)o->ssd_sink+7)/8+o->ssd_recent+1;
    if (budget*8>=o->plan.capacity) return 1;
    if (ranked && (o->ssd_resident_recent || retain_sink || !o->ssd_recent ||
        o->ssd_recent>16)) return 0;
    if (o->pipelines.layer.kv_tiered_attention || budget>UINT32_MAX/8) return 0;
    o->ssd_width=o->ssd_resident_recent ?
        (uint32_t)(((uint64_t)o->ssd_sink+7)/8+1) : (uint32_t)budget;
    size_t slots=o->plan.cache.slot_count;
    o->ssd_slots=calloc(slots,sizeof(*o->ssd_slots));
    o->ssd_history=calloc(slots,sizeof(*o->ssd_history));
    o->ssd_sources=calloc(slots,sizeof(*o->ssd_sources));
    if (retain_sink && !(o->ssd_retention=calloc(slots,sizeof(*o->ssd_retention)))) return 0;
    /* Ranked rows can select different pages. Reserve the deduplicated union,
     * not just one row's selection, in both arms before execution starts. */
    uint64_t union_pages=ranked?8*(((uint64_t)o->ssd_sink+7)/8+
        (uint64_t)o->plan.rows*o->ssd_recent+1):o->ssd_width*8;
    if (union_pages>UINT32_MAX) return 0;
    o->ssd_max_pages=(uint32_t)union_pages;
    o->ranked.enabled=ranked;
    if (ranked) o->ranked.selection_hash=o->ranked.payload_hash=UINT64_C(14695981039346656037);
    o->ssd_stage=native_ssd_stage_create(o->plan.rows*24,o->ssd_width,o->ssd_max_pages);
    if (!o->ssd_slots || !o->ssd_history || !o->ssd_sources || !o->ssd_stage ||
        !native_ssd_stage_set_read_workers(o->ssd_stage,workers)) return 0;
    id<MTLFunction> f=[library newFunctionWithName:@"native_ssd_attention_ring"];
    if (!f) return 0;
    id<MTLComputePipelineState> pipeline=[o.device newComputePipelineStateWithFunction:f error:nil];
    if (!pipeline) return 0;
    [o.owners addObject:pipeline]; o->pipelines.layer.ssd_attention=pipeline;
    if (ordered) {
        // The dense ordered switch owns the shared scratch and reduction pipeline.
        if (!o->pipelines.layer.kv_partial || !o->pipelines.layer.kv_reduce) return 0;
        id<MTLFunction> compact=[library newFunctionWithName:@"native_ssd_attention_ordered_compact"];
        NSString *partial_name=grouped?@"native_ssd_attention_ordered_partial_pair":
            @"native_ssd_attention_ordered_partial";
        id<MTLFunction> partial=[library newFunctionWithName:partial_name];
        if (!compact || !partial) return 0;
        id<MTLComputePipelineState> cp=[o.device newComputePipelineStateWithFunction:compact error:nil];
        id<MTLComputePipelineState> pp=[o.device newComputePipelineStateWithFunction:partial error:nil];
        if (!cp || !pp) return 0;
        [o.owners addObjectsFromArray:@[cp,pp]];
        o->pipelines.layer.ssd_ordered_compact=cp;
        o->pipelines.layer.ssd_ordered_partial=pp;
        o->pipelines.layer.ssd_ordered_grouped=grouped;
    }
    return 1;
}

static int checkpoint_ssd_stage(checkpoint_ssd_prefetch *job) {
    uint32_t rows=job->rows,base=job->base;
    native_ssd_visibility visibility[8];
    for (uint32_t i=0;i<rows;++i) visibility[i]=(native_ssd_visibility){base,base,base};
    for (size_t s=0;s<job->count;++s) {
        checkpoint_ssd_prefetch_layer *layer=&job->layers[s];
        native_layer_ssd_history *h=layer->history;
        native_kv_config k=layer->config;
        native_ssd_staged staged;
        if (job->resident_recent) {
            uint32_t start=native_ssd_recent_start(base,job->sink,job->recent);
            h->ring_count=base-start;
            h->ring_start=start%h->ring_capacity;
            if (layer->retention) {
                if (!native_ssd_stage_sink_retained(job->stage,layer->slot,
                    rows,k.heads,k.dim,job->sink,layer->retention,
                    layer->pages,layer->descriptors,layer->selection,&staged))
                    return 0;
            } else if (!native_ssd_stage_sink(job->stage,layer->slot,rows,k.heads,k.dim,
                job->sink,&staged)) return 0;
        } else if (!native_ssd_stage_prefetch(job->stage,layer->slot,rows,k.heads,k.dim,
            visibility,job->sink,job->recent,&staged)) return 0;
        native_ssd_attention_config c={rows,k.heads,k.kv_heads,k.dim,staged.page_count,
            staged.selection_width,base,k.window,k.rel_extent,k.rel_dim,0};
        size_t bytes[8];
        if (!native_ssd_attention_sizes(&c,bytes) ||
            !native_ssd_attention_tail_validate((native_ssd_attention_tail_config){c,0},
                staged.descriptors,staged.selection)) return 0;
        if (!layer->retention) {
            if (c.pages) {
                memcpy(layer->pages,staged.pages,bytes[1]);
                memcpy(layer->descriptors,staged.descriptors,bytes[2]);
            }
            memcpy(layer->selection,staged.selection,bytes[3]);
        }
        h->history=c;
    }
    return 1;
}
static int checkpoint_ssd_snapshot(ModelCheckpoint *o,uint32_t rows) {
    checkpoint_ssd_prefetch *job=&o->ssd_prefetch;
    if (!job->layers && !(job->layers=calloc(o->ssd_count,sizeof(*job->layers)))) return 0;
    job->rows=rows; job->base=o->conv[0][0].committed.old;
    job->sink=o->ssd_sink; job->recent=o->ssd_recent;
    job->resident_recent=o->ssd_resident_recent; job->stage=o->ssd_stage;
    job->count=0;
    if (o->ssd_resident_recent)
        for (size_t i=0;i<o->ssd_count;++i)
            o->ssd_sources[i].ring_start=job->base%o->ssd_sources[i].ring_capacity;
    for (size_t s=0;s<o->plan.cache.slot_count;++s) if (o->ssd_slots[s]) {
        native_layer_ssd_history *h=&o->ssd_history[s];
        job->layers[job->count++]=(checkpoint_ssd_prefetch_layer){
            o->ssd_slots[s],h,o->kv[s].committed,h->pages.contents,
            h->descriptors.contents,h->selection.contents,
            o->ssd_retention?&o->ssd_retention[s]:NULL};
    }
    return 1;
}
static void *checkpoint_ssd_worker(void *arg) {
    checkpoint_ssd_prefetch *job=arg;
    double start=checkpoint_ssd_clock();
    job->ok=checkpoint_ssd_stage(job);
    job->seconds=checkpoint_ssd_clock()-start;
    __atomic_store_n(&job->done,1,__ATOMIC_RELEASE);
    return NULL;
}
int native_model_checkpoint_ssd_prefetch(native_model_checkpoint *owner,uint32_t rows) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (!rows || rows>o->plan.rows || rows>8 || o.command || o->pending.command) return 0;
    if (!o->ssd_count) return 1;
    checkpoint_feature_join(o->ssd_feature);
    checkpoint_ssd_prefetch *job=&o->ssd_prefetch;
    if (job->active && job->rows==rows && job->base==o->conv[0][0].committed.old) return 1;
    checkpoint_ssd_discard(o);
    if (!checkpoint_ssd_snapshot(o,rows)) return 0;
    job->joined=0; job->ok=0; __atomic_store_n(&job->done,0,__ATOMIC_RELAXED);
    if (pthread_create(&job->thread,NULL,checkpoint_ssd_worker,job)) return 0;
    job->active=1; ++o->ssd_prefetch_stats.submitted;
    return 1;
}
int native_model_checkpoint_ssd_prefetch_wait(native_model_checkpoint *owner) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    return checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats);
}
int native_model_checkpoint_ssd_prefetch_stats(const native_model_checkpoint *owner,
    native_model_ssd_prefetch_stats *stats) {
    if (!owner || !stats) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    *stats=o->ssd_prefetch_stats;
    return 1;
}
static int prepare_ssd(ModelCheckpoint *o,uint32_t rows) {
    if (!o->ssd_count) return 1;
    checkpoint_feature_join(o->ssd_feature);
    checkpoint_ssd_prefetch *job=&o->ssd_prefetch;
    if (job->active && job->rows==rows && job->base==o->conv[0][0].committed.old) {
        int ok=checkpoint_ssd_join(job,&o->ssd_prefetch_stats);
        job->active=0;
        if (ok) ++o->ssd_prefetch_stats.consumed;
        return ok;
    }
    checkpoint_ssd_discard(o);
    return checkpoint_ssd_snapshot(o,rows) && checkpoint_ssd_stage(job);
}
static uint64_t ranked_hash(uint64_t h,const void *data,size_t bytes) {
    const unsigned char *p=data;
    for (size_t i=0;i<bytes;++i) h=(h^p[i])*UINT64_C(1099511628211);
    return h;
}
int native_model_checkpoint_ssd_ranked_stats(const native_model_checkpoint *owner,
    native_model_ssd_ranked_stats *stats) {
    if (!owner || !stats) return 0;
    *stats=((__bridge ModelCheckpoint *)owner)->ranked;
    return 1;
}
int native_model_checkpoint_ssd_stream_enable(native_model_checkpoint *owner,
    id<MTLLibrary> library,id<MTLCommandQueue> queue,uint32_t chunk) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->pending.command) return 0;
    if (!o->ssd_count) return 1;
    if (!o->ranked.enabled || !o->ssd_feature || o->stream_plan ||
        !chunk || chunk>256 || library.device!=o.device || queue.device!=o.device) return 0;
    uint64_t capacity=(((uint64_t)o->plan.capacity+7)/8)*8;
    if (!capacity || capacity>UINT32_MAX) return 0;
    o->stream_pipeline=[o.device newComputePipelineStateWithFunction:
        [library newFunctionWithName:@"native_ssd_stream_attention"] error:nil];
    if (!o->stream_pipeline) return 0;
    o->stream_capacity=(uint32_t)capacity; o->stream_chunk=chunk;
    o->stream_queue=queue;
    o->stream_plan=native_ssd_adaptive_create(o->stream_capacity,chunk);
    o->stream_stage=native_ssd_stage_create(1,chunk,chunk);
    o->stream_upper=malloc((size_t)capacity*sizeof(double));
    if (!o->stream_plan || !o->stream_stage || !o->stream_upper) return 0;
    for (uint32_t i=0;i<capacity;++i) o->stream_upper[i]=INFINITY;
    size_t sizes[5]={(size_t)chunk*NATIVE_SSD_PAGE_BYTES,
        (size_t)chunk*sizeof(native_ssd_page),
        (size_t)o->plan.rows*24*(chunk+1)*sizeof(uint32_t),
        (size_t)o->plan.rows*24*128*sizeof(float),
        (size_t)o->plan.rows*24*2*sizeof(float)};
    for (unsigned i=0;i<5;++i) {
        o->stream_buffers[i]=shared_buffer(o,sizes[i]);
        if (!o->stream_buffers[i]) return 0;
        o->ranked.stream_allocated_bytes+=sizes[i];
    }
    o->ranked.stream_allocated_bytes+=(size_t)capacity*sizeof(double)+
        native_ssd_adaptive_allocated_bytes(o->stream_plan)+
        native_ssd_stage_allocated_bytes(o->stream_stage);
    o->ranked.streaming_enabled=1;
    return 1;
}
/* All shared payload consumption is completed here before slab reuse or
 * transactional continuation. Epsilon zero deliberately avoids relying on
 * an uncertified GPU partition lower bound or positional-score approximation. */
static int checkpoint_stream_ready(ModelCheckpoint *o,const native_model_event *event,
    size_t first,uint32_t rows,const native_layer_metal_bindings *visit,uint32_t base) {
    size_t k=event->mapping.kv_slot;
    native_layer_ssd_history *h=&o->ssd_history[k];
    h->streamed_attention_ready=0;
    native_kv_config kc;
    if (!native_kv_visit(&o->kv[k],rows,event->mapping.kv_commit,&kc)) return 0;
    native_ssd_stats archive;
    if (!native_ssd_slot_stats(o->ssd_slots[k],&archive) || archive.length!=base) return 0;
    uint64_t pages=(((uint64_t)base+7)/8)*8;
    if (pages>o->stream_capacity ||
        !native_ssd_adaptive_begin(o->stream_plan,o->stream_upper,NULL,(uint32_t)pages,0)) return 0;
    native_ssd_attention_config history={rows,kc.heads,kc.kv_heads,kc.dim,0,
        o->stream_chunk+1,base,kc.window,kc.rel_extent,kc.rel_dim,0};
    native_ssd_attention_ring_config config={{history,kc.align_rows},h->ring_capacity,
        h->ring_count+o->kv[k].staged,h->ring_start};
    config.tail.history.position0=kc.position0;
    id<MTLBuffer> b[14]={visit->prepared_q_capture,o->stream_buffers[0],o->stream_buffers[1],
        o->stream_buffers[2],visit->attention[NAP_OUT_SINK],visit->attention[NAP_OUT_REL],
        visit->kv[7],visit->kv[8],visit->attention[NAP_OUT_K],visit->attention[NAP_OUT_V],
        visit->kv[1],visit->kv[2],o->stream_buffers[3],o->stream_buffers[4]};
    uint32_t identity[]={(uint32_t)event->mapping.conv_slot,(uint32_t)k,(uint32_t)first,rows,(uint32_t)pages};
    o->ranked.selection_hash=ranked_hash(o->ranked.selection_hash,identity,sizeof(identity));
    id<MTLCommandBuffer> command=nil;
    int ok=0;
    @try {
        uint32_t phase=NATIVE_SSD_STREAM_RESET;
        for (;;) {
            config.tail.history.pages=0;
            if (phase==NATIVE_SSD_STREAM_CHUNK) {
                const uint32_t *keys=NULL; uint32_t count=0;
                native_ssd_adaptive_stats stats;
                if (!native_ssd_adaptive_next(o->stream_plan,-INFINITY,&keys,&count,&stats)) break;
                if (stats.finished) phase=NATIVE_SSD_STREAM_FINISH;
                else {
                    native_ssd_staged chunk;
                    if (!count || !native_ssd_stage_read_chunk(o->stream_stage,o->ssd_slots[k],
                        keys,count,kc.dim,&chunk)) break;
                    config.tail.history.pages=count;
                    size_t payload=(size_t)count*16*kc.dim*sizeof(uint16_t);
                    size_t descriptors=(size_t)count*sizeof(native_ssd_page);
                    memcpy(b[1].contents,chunk.pages,payload);
                    memcpy(b[2].contents,chunk.descriptors,descriptors);
                    o->ranked.selection_hash=ranked_hash(o->ranked.selection_hash,chunk.descriptors,descriptors);
                    o->ranked.payload_hash=ranked_hash(o->ranked.payload_hash,chunk.pages,payload);
                    uint32_t *selection=b[3].contents;
                    for (uint32_t row=0;row<rows*kc.heads;++row) {
                        uint32_t used=0,head=(row%kc.heads)/(kc.heads/kc.kv_heads);
                        for (uint32_t j=0;j<count;++j)
                            if (chunk.descriptors[j].kv_head==head)
                                selection[row*(o->stream_chunk+1)+used++]=j;
                        selection[row*(o->stream_chunk+1)+used]=NATIVE_SSD_PAGE_END;
                    }
                }
            }
            command=[o->stream_queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            int encoded=encoder && native_ssd_stream_encode(encoder,o->stream_pipeline,config,phase,b);
            if (encoder) [encoder endEncoding];
            if (!encoded) break;
            [command commit]; [command waitUntilCompleted];
            if (command.status!=MTLCommandBufferStatusCompleted) break;
            if (phase==NATIVE_SSD_STREAM_FINISH) { ok=1; break; }
            if (phase==NATIVE_SSD_STREAM_CHUNK) {
                if (!native_ssd_adaptive_complete(o->stream_plan)) break;
                ++o->ranked.stream_chunks;
                o->ranked.stream_pages+=config.tail.history.pages;
            }
            phase=NATIVE_SSD_STREAM_CHUNK;
        }
    } @catch (NSException *exception) {
        (void)exception;
    } @finally {
        if (command && command.status>MTLCommandBufferStatusNotEnqueued &&
            command.status<MTLCommandBufferStatusCompleted) [command waitUntilCompleted];
    }
    if (ok) { h->history=history; h->streamed_attention_ready=1; }
    return ok;
}
int native_model_checkpoint_ssd_ranked_ready(void *owner,const native_model_event *event,
    size_t first,uint32_t rows,const native_layer_metal_bindings *visit) {
    if (!owner || !event || !visit) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (!o->ranked.enabled || !rows || rows>o->plan.rows ||
        event->mapping.kv_slot>=o->plan.cache.slot_count ||
        event->mapping.conv_slot>=o->plan.cache.slot_count ||
        visit!=&o->visits[event->mapping.conv_slot] ||
        !visit->prepared_q_capture || !visit->ssd) return 0;
    /* Single-owner cache contract: all predicted reads finish before demand
     * stats snapshots, ranking, cache mutation, or accepted archive publication. */
    checkpoint_feature *feature=o->ssd_feature;
    if (feature && feature->active) {
        ++o->ranked.preload_joins_at_q;
        pthread_mutex_lock(&feature->mutex);
        if (!feature->done) ++o->ranked.preload_inflight_at_q;
        pthread_mutex_unlock(&feature->mutex);
    }
    double join_start=checkpoint_ssd_clock();
    checkpoint_feature_join(feature);
    o->ranked.preload_wait_at_q_seconds+=checkpoint_ssd_clock()-join_start;
    size_t k=event->mapping.kv_slot;
    native_kv_config kc=o->kv[k].committed;
    native_layer_ssd_history *h=&o->ssd_history[k];
    if (visit->ssd!=h || !o->ssd_slots[k]) return 0;
    uint32_t base=o->conv[0][0].committed.old;
    native_ssd_visibility visibility[8];
    for (uint32_t r=0;r<rows;++r)
        visibility[r]=(native_ssd_visibility){base,base,base};
    native_ssd_stats before={0},after={0};
    native_ssd_slot_stats(o->ssd_slots[k],&before);
    double start=checkpoint_ssd_clock();
    if (o->ranked.streaming_enabled) {
        int ok=checkpoint_stream_ready(o,event,first,rows,visit,base);
        native_ssd_slot_stats(o->ssd_slots[k],&after);
        o->ranked.demand_seconds+=checkpoint_ssd_clock()-start;
        o->ranked.demand_read_bytes+=after.read_bytes-before.read_bytes;
        o->ranked.demand_hits+=after.page_hits-before.page_hits;
        o->ranked.demand_misses+=(after.read_bytes-before.read_bytes)/NATIVE_SSD_PAGE_BYTES;
        if (ok) ++o->ranked.visits; else ++o->ranked.failures;
        return ok;
    }
    native_ssd_staged staged;
    int ok=native_ssd_stage_run(o->ssd_stage,o->ssd_slots[k],
        visit->prepared_q_capture.contents,rows,kc.heads,kc.dim,
        visibility,o->ssd_sink,o->ssd_recent,&staged);
    native_ssd_slot_stats(o->ssd_slots[k],&after);
    o->ranked.demand_seconds+=checkpoint_ssd_clock()-start;
    o->ranked.demand_read_bytes+=after.read_bytes-before.read_bytes;
    o->ranked.demand_hits+=after.page_hits-before.page_hits;
    o->ranked.demand_misses+=(after.read_bytes-before.read_bytes)/NATIVE_SSD_PAGE_BYTES;
    if (!ok) { ++o->ranked.failures; return 0; }
    native_ssd_attention_config c={rows,kc.heads,kc.kv_heads,kc.dim,staged.page_count,
        staged.selection_width,base,kc.window,kc.rel_extent,kc.rel_dim,0};
    size_t bytes[8];
    if (!native_ssd_attention_sizes(&c,bytes) ||
        !native_ssd_attention_tail_validate((native_ssd_attention_tail_config){c,0},
            staged.descriptors,staged.selection) ||
        h->pages.length<bytes[1] || h->descriptors.length<bytes[2] ||
        h->selection.length<bytes[3]) { ++o->ranked.failures; return 0; }
    if (c.pages) {
        memcpy(h->pages.contents,staged.pages,bytes[1]);
        memcpy(h->descriptors.contents,staged.descriptors,bytes[2]);
    }
    memcpy(h->selection.contents,staged.selection,bytes[3]);
    h->history=c;
    uint32_t identity[]={(uint32_t)event->mapping.conv_slot,(uint32_t)k,(uint32_t)first,rows,
        c.pages,c.selection_width};
    o->ranked.selection_hash=ranked_hash(o->ranked.selection_hash,identity,sizeof(identity));
    if (c.pages)
        o->ranked.selection_hash=ranked_hash(o->ranked.selection_hash,staged.descriptors,bytes[2]);
    o->ranked.selection_hash=ranked_hash(o->ranked.selection_hash,staged.selection,bytes[3]);
    if (c.pages)
        o->ranked.payload_hash=ranked_hash(o->ranked.payload_hash,staged.pages,bytes[1]);
    ++o->ranked.visits;
    return 1;
}
static id<MTLBuffer> upload_tensor(ModelCheckpoint *o, const initialized_tensor *t) {
    return buffer(o,t->count*sizeof(float),t->data);
}
static int arithmetic(ModelCheckpoint *o, id<MTLLibrary> library) {
    if (!library || library.device!=o.device) return 0;
    const char *depth=getenv("NATIVE_DECODER_DEPTH_SIMD");
    BOOL depth_simd=depth && !strcmp(depth,"1");
    const char *reuse=getenv("NATIVE_DECODER_DEPTH_REUSE");
    BOOL depth_reuse=reuse && !strcmp(reuse,"1");
    const char *rank64=getenv("NATIVE_DECODER_MESSAGE_RANK64");
    BOOL message_rank64=rank64 && !strcmp(rank64,"1");
    const char *half=getenv("NATIVE_DECODER_MESSAGE_FP16");
    BOOL message_half=half && !strcmp(half,"1");
    NSArray *depth_names;
    if (depth_reuse)
        depth_names=@[depth_simd?@"native_decoder_depth_scores_simd":@"native_decoder_depth_scores",
            depth_simd?@"native_decoder_depth_prepare_simd":@"native_decoder_depth_prepare",
            @"native_decoder_depth_blend_prepared"];
    else
        depth_names=depth_simd?@[@"native_decoder_depth_scores_simd",@"native_decoder_depth_blend_simd"]:
            @[@"native_decoder_depth_scores",@"native_decoder_depth_blend"];
    NSArray *names=@[@[@"native_decoder_copy"],@[@"native_decoder_add"],@[@"native_decoder_rms"],
        depth_names,
        message_half?@[@"native_decoder_message_half_cat",@"native_decoder_message_half_down",
            @"native_decoder_message_half_up",@"native_decoder_message_half_norm"]:
        @[@"native_decoder_message_cat",@"native_decoder_message_down",
            message_rank64?@"native_decoder_message_blend_rank64":@"native_decoder_message_blend"]];
    for (unsigned i=0;i<names.count;++i) {
        NSArray *ops=names[i];
        for (unsigned j=0;j<ops.count;++j) {
            id<MTLFunction> f=[library newFunctionWithName:ops[j]];
            if (!f) return 0;
            id<MTLComputePipelineState> p;
            if ((i==ND_DEPTH && (depth_simd || depth_reuse)) || (i==ND_MESSAGE && message_half)) {
                MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
                descriptor.computeFunction=f;
                descriptor.label=ops[j];
                p=[o.device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
                    reflection:nil error:nil];
            } else p=[o.device newComputePipelineStateWithFunction:f error:nil];
            if (!p) return 0;
            [o.owners addObject:p]; o->pipelines.arithmetic[i][j]=p;
        }
    }
    const char *depth_fused=getenv("NATIVE_DECODER_DEPTH_FUSED");
    if (depth_fused && !strcmp(depth_fused,"1")) {
        MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
        descriptor.label=@"native_decoder_depth_fused";
        descriptor.computeFunction=[library newFunctionWithName:descriptor.label];
        if (!descriptor.computeFunction) return 0;
        id<MTLComputePipelineState> p=[o.device newComputePipelineStateWithDescriptor:descriptor
            options:MTLPipelineOptionNone reflection:nil error:nil];
        if (!p) return 0;
        [o.owners addObject:p]; o->pipelines.arithmetic[ND_DEPTH][3]=p;
    }
    const char *rms_simd=getenv("NATIVE_DECODER_RMS_SIMD");
    const char *rms_cache=getenv("NATIVE_DECODER_RMS_REGISTER_CACHE");
    NSString *cache_name=nil;
    if (rms_cache && !strcmp(rms_cache,"1")) cache_name=@"native_decoder_rms_cached_2304";
    if (rms_cache && !strcmp(rms_cache,"mlx")) cache_name=@"native_decoder_rms_cached_mlx_2304";
    if (cache_name) {
        MTLComputePipelineDescriptor *descriptor=[MTLComputePipelineDescriptor new];
        descriptor.computeFunction=[library newFunctionWithName:cache_name];
        descriptor.label=cache_name;
        if (!descriptor.computeFunction) return 0;
        id<MTLComputePipelineState> p=[o.device newComputePipelineStateWithDescriptor:descriptor
            options:MTLPipelineOptionNone reflection:nil error:nil];
        if (!p) return 0;
        [o.owners addObject:p]; o->pipelines.arithmetic[ND_RMS][1]=p;
    }
    if (rms_simd && rms_simd[0]=='1' && !rms_simd[1]) {
        id<MTLFunction> f=[library newFunctionWithName:@"native_decoder_rms_simd"];
        if (!f) return 0;
        id<MTLComputePipelineState> p=[o.device newComputePipelineStateWithFunction:f error:nil];
        if (!p) return 0;
        [o.owners addObject:p]; o->pipelines.arithmetic[ND_RMS][cache_name?2:1]=p;
    }
    return 1;
}
static id<MTLBuffer> upload_gate_half(ModelCheckpoint *o, const message_gate_tensor *a,
    const message_gate_tensor *b) {
    size_t count=a->count+(b?b->count:0);
    _Float16 *half=malloc(count*sizeof(*half));
    if (!half) return nil;
    const message_gate_tensor *t[]={a,b};
    size_t offset=0;
    for (unsigned j=0;j<(b?2:1);++j) {
        for (size_t i=0;i<t[j]->count;++i) {
            uint32_t bits=(uint32_t)t[j]->data[i]<<16;
            float value;
            memcpy(&value,&bits,sizeof(value));
            half[offset+i]=(_Float16)value;
        }
        offset+=t[j]->count;
    }
    id<MTLBuffer> result=buffer(o,count*sizeof(*half),half);
    free(half);
    return result;
}
static int layer_arithmetic(ModelCheckpoint *o, const initialized_model *m, size_t i) {
    native_model_metal_layer *l=&o->layers[i];
    const attention_steering *a=&m->attention[i]; const decoder_norms *n=&m->norms[i];
    if (a->has_attn_in_q && !(l->attention_query=upload_tensor(o,&a->attn_in_q))) return 0;
    l->mlp_query=upload_tensor(o,&a->mlp_in_q);
    if (!l->mlp_query) return 0;
    if (n->is_sliding) {
        l->norms[0]=l->norms[1]=l->norms[2]=upload_tensor(o,&n->in_ln);
    } else {
        l->norms[0]=upload_tensor(o,&n->q_in_ln); l->norms[1]=upload_tensor(o,&n->k_in_ln); l->norms[2]=upload_tensor(o,&n->v_in_ln);
    }
    l->norms[3]=upload_tensor(o,&n->post_attn_ln);
    for (unsigned j=0;j<4;++j) if (!l->norms[j]) return 0;
    const message_gate_state *g=&m->message_gates[i];
    if (g->is_loop) {
        const message_gate_weights *gs[]={&g->q,&g->k,&g->v,&g->mlp};
        for (unsigned j=0;j<4;++j) {
            const message_gate_weights *w=gs[j];
            if ([o->pipelines.arithmetic[ND_MESSAGE][0].label isEqualToString:@"native_decoder_message_half_cat"]) {
                if (w->down_proj.shape[0]!=64) return 0;
                l->gates[j]=(native_model_metal_gate){64,upload_gate_half(o,&w->down_proj,NULL),
                    upload_gate_half(o,&w->forget_proj,&w->message_proj),nil};
                if (!l->gates[j].down || !l->gates[j].forget) return 0;
                continue;
            }
            l->gates[j]=(native_model_metal_gate){(uint32_t)w->down_proj.shape[0],
                buffer(o,w->down_proj.count*2,w->down_proj.data),
                buffer(o,w->forget_proj.count*2,w->forget_proj.data),
                buffer(o,w->message_proj.count*2,w->message_proj.data)};
            if (!l->gates[j].down || !l->gates[j].forget || !l->gates[j].message) return 0;
        }
    }
    return 1;
}
static int allocate_workspace(ModelCheckpoint *o) {
    native_model_metal_workspace *w=&o->workspace;
    size_t row=o->plan.row_bytes, block=o->plan.block_bytes;
    #define ALLOC(field, bytes) if (!(w->field=buffer(o,bytes,NULL))) return 0
    ALLOC(hidden,row); ALLOC(saved,row); ALLOC(previous,row); ALLOC(output,row);
    ALLOC(blocks,block); ALLOC(previous_blocks,block); ALLOC(depth_raw,3*row);
    ALLOC(messages,4*row); ALLOC(scores,o->plan.score_bytes); ALLOC(gated,row);
    ALLOC(cat,2*row); ALLOC(down,o->plan.down_bytes); ALLOC(residual,row);
    for (unsigned i=0;i<3;++i) { ALLOC(qkv[i],row); }
    #undef ALLOC
    return 1;
}
static int resources(ModelCheckpoint *o, const initialized_model *m, int paired) {
    native_model_checkpoint_plan *p=&o->plan;
    size_t count=p->cache.layers, slots=p->cache.slot_count, messages=p->cache.loop_end-p->cache.loop_start;
    o->weights=calloc(count,sizeof(*o->weights)); o->layers=calloc(count,sizeof(*o->layers));
    o->visits=calloc(slots,sizeof(*o->visits)); o->kv=calloc(slots,sizeof(*o->kv));
    o->conv=calloc(slots,sizeof(*o->conv)); o->kv_history=(__unsafe_unretained id<MTLBuffer> (*)[2])calloc(slots,sizeof(*o->kv_history));
    BOOL tiered=o->pipelines.layer.kv_tiered_attention!=nil;
    if (tiered) {
        o->tiers=calloc(slots,sizeof(*o->tiers));
        o->cold_history=(__unsafe_unretained id<MTLBuffer> (*)[2])calloc(slots,sizeof(*o->cold_history));
        if (!o->tiers || !o->cold_history) return 0;
    }
    o->queries=messages?(__unsafe_unretained id<MTLBuffer> *)calloc(messages,sizeof(*o->queries)):NULL;
    if (!o->weights || !o->layers || !o->visits || !o->kv || !o->conv || !o->kv_history || (messages && !o->queries)) return 0;
    for (size_t i=0;i<count;++i) {
        if (!layer_arithmetic(o,m,i)) return 0;
        o->weights[i]=native_layer_checkpoint_weights_create(o->layer_pipelines,m,i,p->rows,p->capacity);
        if (!o->weights[i]) return 0;
    }
    o->scratch=native_layer_checkpoint_scratch_create(o->layer_pipelines,&p->layers[0]);
    if (!o->scratch) return 0;
    for (size_t s=0;s<slots;++s) if (p->kv_used[s]) {
        native_kv_config c=p->layers[p->visit_layers[s]].kv;
        size_t bytes[9];
        if (!native_kv_sizes(&c,1,bytes)) return 0;
        o->kv[s].committed=c;
        if (o->ssd_slots && !c.window) {
            native_layer_ssd_history *h=&o->ssd_history[s];
            o->ssd_slots[s]=native_ssd_slot_create(getenv("NATIVE_SSD_DIR"),p->capacity,0,1);
            h->ring_capacity=o->ssd_resident_recent?o->ssd_recent*8+7+p->rows:p->rows;
            h->pages=shared_buffer(o,(size_t)o->ssd_max_pages*NATIVE_SSD_PAGE_BYTES);
            h->descriptors=shared_buffer(o,(size_t)o->ssd_max_pages*sizeof(native_ssd_page));
            h->selection=shared_buffer(o,(size_t)p->rows*c.heads*o->ssd_width*sizeof(uint32_t));
            if (!o->ssd_slots[s] || !h->pages || !h->descriptors || !h->selection) return 0;
            for (unsigned i=0;i<2;++i)
                if (!(o->kv_history[s][i]=shared_buffer(o,(size_t)h->ring_capacity*c.kv_heads*c.dim*2))) return 0;
            o->ssd_sources[o->ssd_count++]=(native_ssd_append_source){o->ssd_slots[s],
                o->kv_history[s][0].contents,o->kv_history[s][1].contents,c.dim,h->ring_capacity,0};
            continue;
        }
        if (tiered && !c.window) {
            if (!native_kv_tiers_init(c,256,&o->tiers[s])) return 0;
            native_kv_tiers t=o->tiers[s];
            bytes[1]=bytes[2]=(size_t)t.hot_capacity*c.kv_heads*c.dim*2;
            size_t cold_bytes=(size_t)t.cold_capacity*c.kv_heads*c.dim;
            for (unsigned i=0;i<2;++i)
                if (!(o->cold_history[s][i]=buffer(o,cold_bytes,NULL))) return 0;
        }
        for (unsigned i=0;i<2;++i) if (!(o->kv_history[s][i]=buffer(o,bytes[i+1],NULL))) return 0;
    }
    for (size_t s=0;s<slots;++s) {
        size_t layer=p->visit_layers[s];
        id<MTLBuffer> conv_history[NLC_COUNT];
        for (unsigned i=0;i<NLC_COUNT;++i) {
            native_conv_config c=p->layers[layer].conv[i]; size_t bytes[NC_BUFFER_COUNT];
            if (!native_conv_sizes(&c,1,bytes)) return 0;
            o->conv[s][i].committed=c;
            if (!(conv_history[i]=buffer(o,bytes[NC_HISTORY],NULL))) return 0;
        }
        id<MTLBuffer> kv_history[2]={o->kv_history[p->visit_kv[s]][0],o->kv_history[p->visit_kv[s]][1]};
        size_t k=p->visit_kv[s];
        if (o->ssd_slots && o->ssd_slots[k]) {
            if (!native_layer_checkpoint_bind_ssd(&o->visits[s],o->weights[layer],o->scratch,
                kv_history,&o->ssd_history[k],conv_history,paired)) return 0;
        } else if (tiered && o->tiers[k].recent) {
            id<MTLBuffer> cold[2]={o->cold_history[k][0],o->cold_history[k][1]};
            if (!native_layer_checkpoint_bind_tiered(&o->visits[s],o->weights[layer],o->scratch,
                kv_history,cold,o->tiers[k],conv_history,paired)) return 0;
        } else if (!native_layer_checkpoint_bind(&o->visits[s],o->weights[layer],o->scratch,kv_history,conv_history,paired)) return 0;
    }
    for (size_t i=0;i<messages;++i) {
        if (!(o->queries[i]=buffer(o,4*2304*sizeof(float),m->global.message_in_q.data+i*4*2304))) return 0;
    }
    o->bindings=(native_model_metal_bindings){2304,p->eps,o->layers,o->visits,o->queries,messages,
        upload_tensor(o,&m->global.final_in_q),upload_tensor(o,&m->global.final_norm_w)};
    return o->bindings.final_query && o->bindings.final_norm && allocate_workspace(o);
}
native_model_checkpoint *native_model_checkpoint_create(id<MTLDevice> device,
    id<MTLLibrary> decoder,id<MTLLibrary> attention,id<MTLLibrary> kv,id<MTLLibrary> conv,
    const initialized_model *model,uint32_t rows,uint32_t capacity,int shared,int paired) {
    if (!device || (paired!=0 && paired!=1)) return NULL;
    @autoreleasepool { @try {
        ModelCheckpoint *o=[ModelCheckpoint new]; o.device=device; o.owners=[NSMutableArray array];
        if (!native_model_checkpoint_plan_init(&o->plan,model,rows,capacity,shared) || !arithmetic(o,decoder)) return NULL;
        o->layer_pipelines=native_layer_checkpoint_pipelines_create(device,attention,kv,conv);
        if (!o->layer_pipelines) return NULL;
        o->pipelines.layer=*native_layer_checkpoint_pipeline_view(o->layer_pipelines);
        if (!setup_ssd(o,kv) || !resources(o,model,paired)) return NULL;
        return (__bridge_retained void *)o;
    } @catch (NSException *e) { (void)e; return NULL; } }
}
void native_model_checkpoint_free(native_model_checkpoint *owner) { (void)CFBridgingRelease(owner); }
const native_model_checkpoint_plan *native_model_checkpoint_geometry(const native_model_checkpoint *owner) {
    return owner?&((__bridge ModelCheckpoint *)(void *)owner)->plan:NULL;
}
id<MTLBuffer> native_model_checkpoint_output(native_model_checkpoint *owner) {
    return owner?((__bridge ModelCheckpoint *)owner)->workspace.output:nil;
}
id<MTLBuffer> native_model_checkpoint_enable_dflash_taps(native_model_checkpoint *owner) {
    if (!owner) return nil;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->plan.cache.slot_count!=48) return nil;
    if (!o->workspace.dflash_taps) {
        id<MTLBuffer> taps=[o.device newBufferWithLength:4*o->plan.row_bytes
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!taps) return nil;
        [o.owners addObject:taps];
        o->workspace.dflash_taps=taps;
    }
    return o->workspace.dflash_taps;
}
uint32_t native_model_checkpoint_position(const native_model_checkpoint *owner) {
    return owner?((__bridge ModelCheckpoint *)(void *)owner)->conv[0][0].committed.old:0;
}
int native_model_checkpoint_kv_memory(const native_model_checkpoint *owner, native_model_kv_memory *result) {
    if (!owner || !result) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)(void *)owner;
    native_model_kv_memory memory={0};
    checkpoint_feature_join(o->ssd_feature);
    if (!checkpoint_ssd_join(&o->ssd_prefetch,&o->ssd_prefetch_stats)) return 0;
    memory.ssd_slots=(uint32_t)o->ssd_count;
    memory.ssd_sink_tokens=o->ssd_sink;
    memory.ssd_recent_pages=o->ssd_recent;
    memory.ssd_resident_recent=o->ssd_resident_recent;
    memory.ssd_cpu_staging_bytes=native_ssd_stage_allocated_bytes(o->ssd_stage);
    for (size_t s=0;s<o->plan.cache.slot_count;++s) {
        if (!o->plan.kv_used[s]) continue;
        uint64_t bytes=o->kv_history[s][0].length+o->kv_history[s][1].length;
        if (o->kv[s].committed.window) memory.sliding_bytes+=bytes;
        else memory.global_bytes+=bytes;
        if (o->cold_history)
            memory.cold_bytes+=o->cold_history[s][0].length+o->cold_history[s][1].length;
        if (o->ssd_slots && o->ssd_slots[s]) {
            native_ssd_stats stats;
            if (!native_ssd_slot_stats(o->ssd_slots[s],&stats)) return 0;
            native_layer_ssd_history *h=&o->ssd_history[s];
            memory.ssd_ring_bytes+=bytes;
            memory.ssd_staging_bytes+=h->pages.length+h->descriptors.length+h->selection.length;
            memory.ssd_index_allocated_bytes+=((uint64_t)o->plan.capacity+7)/8*
                NATIVE_SSD_HEADS*NATIVE_SSD_DIM*sizeof(uint16_t);
            memory.ssd_archive_bytes+=stats.file_bytes;
            memory.ssd_read_bytes+=stats.read_bytes;
            memory.ssd_write_bytes+=stats.write_bytes;
        }
    }
    *result=memory;
    return 1;
}
id<MTLBuffer> native_model_checkpoint_enable_visit_trace(native_model_checkpoint *owner) {
#if NATIVE_DISABLE_DEBUG
    (void)owner;
    return nil;
#else
    if (!owner) return nil;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->plan.cache.slot_count>SIZE_MAX/3/o->plan.row_bytes) return nil;
    if (!o->workspace.visit_trace) {
        id<MTLBuffer> trace=[o.device newBufferWithLength:3*o->plan.cache.slot_count*o->plan.row_bytes
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!trace) return nil;
        [o.owners addObject:trace];
        o->workspace.visit_trace=trace;
    }
    return o->workspace.visit_trace;
#endif
}
int native_model_checkpoint_reset(native_model_checkpoint *owner) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o.command || o->pending.command) return 0;
    checkpoint_ssd_discard(o);
    checkpoint_feature_join(o->ssd_feature);
    if (o->ssd_feature) {
        native_ssd_feature_predictor_reset(o->ssd_feature->bank);
        o->ssd_feature->has_prediction=0;
    }
    for (size_t i=0;i<o->plan.cache.slot_count;++i) {
        if (o->kv[i].active) return 0;
        for (unsigned j=0;j<NLC_COUNT;++j)
            if (o->conv[i][j].active) return 0;
    }
    for (size_t i=0;i<o->plan.cache.slot_count;++i) {
        if (o->ssd_retention) o->ssd_retention[i]=(native_ssd_sink_retention){0};
        if (o->ssd_slots && o->ssd_slots[i] && !native_ssd_slot_truncate(o->ssd_slots[i],0)) return 0;
        o->kv[i].committed.origin=0;
        o->kv[i].committed.old=0;
        o->kv[i].committed.position0=0;
        for (unsigned j=0;j<NLC_COUNT;++j) o->conv[i][j].committed.old=0;
    }
    return 1;
}
int native_model_checkpoint_encode(native_model_checkpoint *owner,id<MTLCommandBuffer> command,id<MTLBuffer> initial,uint32_t rows) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (o->ranked.enabled) return 0; /* Actual Q requires the explicit split API. */
    if (!rows || rows>o->plan.rows || command.device!=o.device || o.command) return 0;
    @try {
        if (!prepare_ssd(o,rows)) return 0;
        if (!native_model_metal_encode(&o->plan.cache,o->plan.passes,o->plan.flags,rows,&o->pipelines,
            &o->bindings,&o->workspace,command,initial,o->kv,o->conv,&o->pending)) return 0;
    } @catch (NSException *exception) {
        (void)exception;
        if (o->pending.command) native_model_metal_finish(&o->pending,0);
        return 0;
    }
    o.command=command; return 1;
}
int native_model_checkpoint_encode_split(native_model_checkpoint *owner,
    id<MTLCommandBuffer> command,id<MTLCommandQueue> queue,id<MTLBuffer> initial,
    uint32_t rows,native_model_split_ready_fn ready,void *user,
    id<MTLCommandBuffer> __strong *final_command) {
    if (!final_command) return 0;
    *final_command=nil;
    if (!owner || !ready) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    if (!rows || rows>o->plan.rows || command.device!=o.device || o.command) return 0;
    @try {
        if (o->ranked.enabled) {
            if (ready!=native_model_checkpoint_ssd_ranked_ready || user!=owner ||
                !o->ssd_feature || o->ssd_feature->top!=o->ssd_recent ||
                o->ssd_feature->replay || o->ssd_prefetch.active) return 0;
            /* Advisory reads may overlap the initial GPU prefix. No slot/cache
             * access here; the completed-Q callback joins the sole slot reader. */
            for (size_t k=0;k<o->plan.cache.slot_count;++k) if (o->ssd_slots[k]) {
                o->ssd_history[k].ring_count=0;
                o->ssd_history[k].ring_start=0;
            }
        } else if (!prepare_ssd(o,rows)) return 0;
        if (!native_model_metal_encode_split(&o->plan.cache,o->plan.passes,o->plan.flags,
            rows,&o->pipelines,&o->bindings,&o->workspace,command,queue,initial,
            o->kv,o->conv,&o->pending,ready,user,final_command)) return 0;
        o.command=*final_command;
        return 1;
    } @catch (NSException *exception) {
        (void)exception;
        // The model split executor drains its submitted segments before return.
        if (o->pending.command) native_model_metal_finish(&o->pending,0);
        *final_command=nil;
        return 0;
    }
}
static int checkpoint_archive_append(ModelCheckpoint *o,uint32_t accepted) {
    uint64_t before=0,after=0;
    native_ssd_stats stats;
    if (o->ranked.enabled)
        for (size_t i=0;i<o->ssd_count;++i) {
            if (!native_ssd_slot_stats(o->ssd_sources[i].slot,&stats)) return 0;
            before+=stats.read_bytes;
        }
    int ok=native_ssd_slot_group_append(o->ssd_sources,o->ssd_count,
        o->conv[0][0].committed.old,accepted);
    if (o->ranked.enabled) {
        for (size_t i=0;i<o->ssd_count;++i) {
            if (!native_ssd_slot_stats(o->ssd_sources[i].slot,&stats)) return 0;
            after+=stats.read_bytes;
        }
        o->ranked.archive_read_bytes+=after-before;
    }
    return ok;
}
int native_model_checkpoint_finish(native_model_checkpoint *owner,uint32_t accepted) {
    if (!owner) return 0;
    ModelCheckpoint *o=(__bridge ModelCheckpoint *)owner;
    checkpoint_ssd_discard(o);
    checkpoint_feature_join(o->ssd_feature);
    if (o.command.status==MTLCommandBufferStatusCompleted && accepted<=o->pending.rows)
        checkpoint_feature_finish(o,accepted);
    if (o->ssd_count && accepted && o.command.status==MTLCommandBufferStatusCompleted &&
        accepted<=o->pending.rows &&
        !checkpoint_archive_append(o,accepted)) {
        native_model_metal_finish(&o->pending,0);
        o.command=nil;
        return 0;
    }
    int ok=native_model_metal_finish(&o->pending,accepted);
    if (ok && accepted && o->ssd_feature) {
        if (!native_ssd_feature_predictor_observe(o->ssd_feature->bank,
            o->workspace.output.contents,2304,o->ssd_feature->training,
            o->ssd_feature->query_width,accepted)) ++o->ssd_feature->stats.failures;
        else o->ssd_feature->stats.observed_rows+=accepted;
    }
    if (!o->pending.command) o.command=nil;
    return ok;
}
