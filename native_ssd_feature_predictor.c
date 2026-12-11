#include "native_ssd_feature_predictor.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>

struct native_ssd_feature_replay {
    native_ssd_stage *baseline, *preload, *demand;
};
static double replay_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
void native_ssd_feature_replay_destroy(native_ssd_feature_replay *r) {
    if (!r) return;
    native_ssd_stage_destroy(r->baseline);
    native_ssd_stage_destroy(r->preload);
    native_ssd_stage_destroy(r->demand);
    free(r);
}
native_ssd_feature_replay *native_ssd_feature_replay_create(
    uint32_t rows,uint32_t width,uint32_t pages) {
    native_ssd_feature_replay *r=calloc(1,sizeof(*r));
    if (!r) return NULL;
    r->baseline=native_ssd_stage_create(rows,width,pages);
    r->preload=native_ssd_stage_create(rows,width,pages);
    r->demand=native_ssd_stage_create(rows,width,pages);
    if (!r->baseline || !r->preload || !r->demand) {
        native_ssd_feature_replay_destroy(r); return NULL;
    }
    return r;
}
uint64_t native_ssd_feature_replay_bytes(const native_ssd_feature_replay *r) {
    return r?sizeof(*r)+native_ssd_stage_allocated_bytes(r->baseline)+
        native_ssd_stage_allocated_bytes(r->preload)+
        native_ssd_stage_allocated_bytes(r->demand):0;
}
static int replay_stage(native_ssd_stage *stage,native_ssd_slot *slot,
    const float *q,uint32_t tokens,uint32_t heads,uint32_t dim,
    const native_ssd_visibility *visibility,uint32_t sink,uint32_t top,
    native_ssd_staged *out,uint64_t *bytes,uint64_t *hits,uint64_t *misses,double *seconds) {
    native_ssd_stats before,after;
    if (!native_ssd_slot_stats(slot,&before)) return 0;
    double start=replay_clock();
    int ok=native_ssd_stage_run(stage,slot,q,tokens,heads,dim,visibility,sink,top,out);
    *seconds+=replay_clock()-start;
    if (!native_ssd_slot_stats(slot,&after)) return 0;
    *bytes+=after.read_bytes-before.read_bytes;
    *hits+=after.page_hits-before.page_hits;
    if (ok) *misses+=(after.read_bytes-before.read_bytes)/NATIVE_SSD_PAGE_BYTES;
    return ok;
}
int native_ssd_feature_replay_run(native_ssd_feature_replay *r,native_ssd_slot *slot,
    const float *actual,const float *predicted,uint32_t tokens,uint32_t heads,
    uint32_t dim,const native_ssd_visibility *visibility,uint32_t sink,uint32_t top,
    native_ssd_feature_replay_stats *stats) {
    if (!r || !slot || !actual || !visibility || !stats) { errno=EINVAL; return 0; }
    native_ssd_staged baseline,preload,demand;
    ++stats->visits;
    int ok=native_ssd_slot_clear_hot(slot) &&
        replay_stage(r->baseline,slot,actual,tokens,heads,dim,visibility,sink,top,
            &baseline,&stats->baseline_read_bytes,&stats->baseline_cache_hits,
            &stats->baseline_cache_misses,&stats->baseline_seconds) && native_ssd_slot_clear_hot(slot);
    if (ok && predicted)
        ok=replay_stage(r->preload,slot,predicted,tokens,heads,dim,visibility,sink,top,
            &preload,&stats->preload_read_bytes,&stats->preload_cache_hits,
            &stats->preload_cache_misses,&stats->preload_seconds);
    if (ok) ok=replay_stage(r->demand,slot,actual,tokens,heads,dim,visibility,sink,top,
        &demand,&stats->demand_read_bytes,&stats->demand_cache_hits,
        &stats->demand_cache_misses,&stats->demand_seconds);
    if (ok && (baseline.page_count!=demand.page_count ||
        baseline.selection_width!=demand.selection_width ||
        memcmp(baseline.descriptors,demand.descriptors,
            (size_t)baseline.page_count*sizeof(native_ssd_page)) ||
        memcmp(baseline.selection,demand.selection,
            (size_t)tokens*heads*baseline.selection_width*sizeof(uint32_t)) ||
        memcmp(baseline.pages,demand.pages,
            (size_t)baseline.page_count*2*8*dim*sizeof(uint16_t)))) {
        ++stats->parity_failures; errno=EIO; ok=0;
    }
    int saved=errno;
    native_ssd_slot_clear_hot(slot);
    if (!ok) ++stats->failures;
    errno=saved;
    return ok;
}

struct native_ssd_feature_predictor {
    uint32_t feature_width, query_width, capacity, count, next;
    float *features, *queries;
    double *norms;
    size_t bytes;
};

static int span(uint32_t rows,size_t stride,uint32_t width) {
    return !rows || (stride>=width && stride<=SIZE_MAX/sizeof(float) &&
        (size_t)(rows-1)<=(SIZE_MAX/sizeof(float)-width)/stride);
}
static int norm(const float *v,uint32_t n,double *value) {
    double sum=0;
    for (uint32_t i=0;i<n;++i) {
        if (!isfinite(v[i])) return 0;
        sum+=(double)v[i]*v[i];
    }
    if (!(sum>0) || !isfinite(sum)) return 0;
    *value=sqrt(sum);
    return 1;
}
native_ssd_feature_predictor *native_ssd_feature_predictor_create(
    uint32_t feature_width,uint32_t query_width,uint32_t capacity) {
    if (!feature_width || !query_width || !capacity ||
        (size_t)capacity>SIZE_MAX/sizeof(float)/feature_width ||
        (size_t)capacity>SIZE_MAX/sizeof(float)/query_width ||
        (size_t)capacity>SIZE_MAX/sizeof(double)) return NULL;
    size_t f=(size_t)capacity*feature_width*sizeof(float);
    size_t q=(size_t)capacity*query_width*sizeof(float);
    size_t n=(size_t)capacity*sizeof(double);
    if (f>SIZE_MAX-q || f+q>SIZE_MAX-n ||
        f+q+n>SIZE_MAX-sizeof(native_ssd_feature_predictor)) return NULL;
    native_ssd_feature_predictor *p=calloc(1,sizeof(*p));
    if (!p) return NULL;
    p->feature_width=feature_width; p->query_width=query_width; p->capacity=capacity;
    p->features=malloc(f); p->queries=malloc(q); p->norms=malloc(n);
    if (!p->features || !p->queries || !p->norms) {
        native_ssd_feature_predictor_destroy(p);
        return NULL;
    }
    p->bytes=sizeof(*p)+f+q+n;
    return p;
}
void native_ssd_feature_predictor_destroy(native_ssd_feature_predictor *p) {
    if (!p) return;
    free(p->features); free(p->queries); free(p->norms); free(p);
}
void native_ssd_feature_predictor_reset(native_ssd_feature_predictor *p) {
    if (p) p->count=p->next=0;
}
uint32_t native_ssd_feature_predictor_count(const native_ssd_feature_predictor *p) {
    return p?p->count:0;
}
size_t native_ssd_feature_predictor_bytes(const native_ssd_feature_predictor *p) {
    return p?p->bytes:0;
}
int native_ssd_feature_predictor_observe(native_ssd_feature_predictor *p,
    const float *features,size_t fs,const float *queries,size_t qs,uint32_t rows) {
    if (!p || !span(rows,fs,p->feature_width) || !span(rows,qs,p->query_width) ||
        (rows && (!features || !queries))) return 0;
    /* Validate the entire accepted batch before changing the exemplar ring. */
    for (uint32_t r=0;r<rows;++r) {
        double value;
        if (!norm(features+(size_t)r*fs,p->feature_width,&value)) return 0;
        for (uint32_t i=0;i<p->query_width;++i)
            if (!isfinite(queries[(size_t)r*qs+i])) return 0;
    }
    for (uint32_t r=0;r<rows;++r) {
        uint32_t i=p->next;
        norm(features+(size_t)r*fs,p->feature_width,&p->norms[i]);
        memcpy(p->features+(size_t)i*p->feature_width,features+(size_t)r*fs,
            (size_t)p->feature_width*sizeof(float));
        memcpy(p->queries+(size_t)i*p->query_width,queries+(size_t)r*qs,
            (size_t)p->query_width*sizeof(float));
        p->next=(i+1)%p->capacity;
        if (p->count<p->capacity) ++p->count;
    }
    return 1;
}
static int nearest(const native_ssd_feature_predictor *p,const float *f,
    float threshold,uint32_t *index,float *similarity) {
    double length;
    if (!norm(f,p->feature_width,&length)) return 0;
    double best=-2;
    uint32_t chosen=0;
    /* Newest wins ties, making stationary/duplicate exemplars track latest Q. */
    for (uint32_t k=0;k<p->count;++k) {
        uint32_t i=(uint32_t)(((uint64_t)p->next+p->capacity-1-k)%p->capacity);
        const float *old=p->features+(size_t)i*p->feature_width;
        double dot=0;
        for (uint32_t j=0;j<p->feature_width;++j) dot+=(double)f[j]*old[j];
        double cosine=dot/(length*p->norms[i]);
        if (cosine>1) cosine=1;
        if (cosine< -1) cosine=-1;
        if (cosine>best) { best=cosine; chosen=i; }
    }
    if (best<threshold) return 0;
    *index=chosen; *similarity=(float)best;
    return 1;
}
int native_ssd_feature_predictor_predict(const native_ssd_feature_predictor *p,
    const float *features,size_t fs,uint32_t rows,float threshold,
    float *queries,size_t qs,float *similarities,uint32_t *indices) {
    if (!p || !p->count || !rows || !features || !queries ||
        !isfinite(threshold) || threshold< -1 || threshold>1 ||
        !span(rows,fs,p->feature_width) || !span(rows,qs,p->query_width)) return 0;
    /* Two passes avoid allocations and leave outputs untouched on fallback.
     * Inputs/outputs must be nonoverlapping, as documented by the caller's
     * distinct feature and query slabs. */
    for (uint32_t r=0;r<rows;++r) {
        uint32_t index; float similarity;
        if (!nearest(p,features+(size_t)r*fs,threshold,&index,&similarity)) return 0;
    }
    for (uint32_t r=0;r<rows;++r) {
        uint32_t index; float similarity;
        nearest(p,features+(size_t)r*fs,threshold,&index,&similarity);
        memcpy(queries+(size_t)r*qs,p->queries+(size_t)index*p->query_width,
            (size_t)p->query_width*sizeof(float));
        if (similarities) similarities[r]=similarity;
        if (indices) indices[r]=index;
    }
    return 1;
}
static int valid_staged(const native_ssd_staged *s,uint32_t rows) {
    if (!s || !s->selection || !s->selection_width ||
        (s->page_count && !s->descriptors) ||
        (size_t)rows>SIZE_MAX/sizeof(uint32_t)/s->selection_width) return 0;
    for (size_t i=0;i<(size_t)rows*s->selection_width;++i)
        if (s->selection[i]!=NATIVE_SSD_PAGE_END && s->selection[i]>=s->page_count) return 0;
    return 1;
}
int native_ssd_feature_predictor_recall(const native_ssd_staged *predicted,
    const native_ssd_staged *actual,uint32_t rows,uint32_t sink_tokens,
    native_ssd_feature_recall *out) {
    if (!out || !rows || !valid_staged(predicted,rows) || !valid_staged(actual,rows))
        return 0;
    native_ssd_feature_recall stats={0};
    uint64_t sink_end=((uint64_t)sink_tokens+7)/8*8;
    for (uint32_t r=0;r<rows;++r) {
        const uint32_t *p=predicted->selection+(size_t)r*predicted->selection_width;
        const uint32_t *a=actual->selection+(size_t)r*actual->selection_width;
        for (uint32_t i=0;i<predicted->selection_width;++i)
            if (p[i]!=NATIVE_SSD_PAGE_END && predicted->descriptors[p[i]].position>=sink_end &&
                predicted->descriptors[p[i]].count==8)
                ++stats.predicted_pages;
        for (uint32_t i=0;i<actual->selection_width;++i) {
            if (a[i]==NATIVE_SSD_PAGE_END) continue;
            native_ssd_page wanted=actual->descriptors[a[i]];
            if (wanted.position<sink_end || wanted.count<8) continue;
            ++stats.actual_pages;
            for (uint32_t j=0;j<predicted->selection_width;++j) {
                if (p[j]==NATIVE_SSD_PAGE_END) continue;
                native_ssd_page candidate=predicted->descriptors[p[j]];
                if (wanted.position==candidate.position && wanted.kv_head==candidate.kv_head) {
                    ++stats.matched_pages;
                    break;
                }
            }
        }
    }
    *out=stats;
    return 1;
}
