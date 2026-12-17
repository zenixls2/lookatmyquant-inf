#include "native_ssd_feature_predictor.h"
#include "native_ssd_slot.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void replay_geometry(const char *directory,uint32_t dim,uint32_t heads,
    uint32_t rows,uint32_t base) {
    native_ssd_slot *slot=native_ssd_slot_create(directory,base+8,256,0);
    native_ssd_feature_replay *replay=native_ssd_feature_replay_create(rows*heads,4,128);
    _Float16 *kv=calloc((size_t)2*8*base*NATIVE_SSD_DIM,sizeof(*kv));
    float *q=calloc((size_t)rows*heads*dim,sizeof(*q));
    assert(slot && replay && kv && q);
    for (uint32_t h=0;h<8;++h)
        for (uint32_t t=0;t<base;++t) {
            kv[((size_t)h*base+t)*NATIVE_SSD_DIM]=(_Float16)((int)(t/8%3)-1);
            kv[((size_t)(8+h)*base+t)*NATIVE_SSD_DIM]=(_Float16)(t+h);
        }
    assert(native_ssd_slot_append(slot,0,base,(const uint16_t *)kv));
    native_ssd_visibility visibility[8];
    for (uint32_t r=0;r<rows;++r) {
        visibility[r]=(native_ssd_visibility){base,base,base};
        for (uint32_t h=0;h<heads;++h)
            q[((size_t)r*heads+h)*dim]=(r+h)%2?1:-1;
    }
    native_ssd_feature_replay_stats stats={0};
    uint64_t bytes=native_ssd_feature_replay_bytes(replay);
    for (unsigned repeat=0;repeat<3;++repeat)
        assert(native_ssd_feature_replay_run(replay,slot,q,q,rows,heads,dim,
            visibility,8,2,&stats));
    assert(stats.visits==3 && !stats.failures && !stats.parity_failures);
    assert(stats.baseline_read_bytes && !stats.demand_read_bytes);
    assert(stats.demand_cache_hits==stats.preload_cache_misses);
    assert(!stats.demand_cache_misses && !stats.preload_cache_hits);
    assert(native_ssd_feature_replay_bytes(replay)==bytes);
    native_ssd_stats before,after;
    assert(native_ssd_slot_stats(slot,&before) && native_ssd_slot_clear_hot(slot));
    assert(native_ssd_slot_stats(slot,&after));
    assert(before.length==base && after.length==base);
    assert(before.page_hits==after.page_hits && before.read_bytes==after.read_bytes);
    /* Capacity rejection remains bounded and is reported, never partial parity. */
    native_ssd_feature_replay *small=native_ssd_feature_replay_create(1,1,1);
    assert(small && !native_ssd_feature_replay_run(small,slot,q,q,rows,heads,dim,
        visibility,8,2,&stats));
    assert(stats.failures==1 && !stats.parity_failures);
    native_ssd_feature_replay_destroy(small);
    native_ssd_feature_replay_destroy(replay);
    native_ssd_slot_destroy(slot);
    free(kv); free(q);
}

int main(int argc,char **argv) {
    assert(argc==2);
    replay_geometry(argv[1],64,16,3,35);
    replay_geometry(argv[1],128,24,7,67);
    enum { HEADS=8, DIM=64, Q=HEADS*DIM };
    native_ssd_feature_predictor *p=native_ssd_feature_predictor_create(2,Q,2);
    assert(p && native_ssd_feature_predictor_count(p)==0);
    size_t bytes=native_ssd_feature_predictor_bytes(p);
    float features[3][3]={{1,0,99},{0,1,99},{-1,0,99}};
    float queries[3][Q],out[2][Q],cosines[2];
    uint32_t indices[2];
    for (unsigned r=0;r<3;++r)
        for (unsigned j=0;j<Q;++j)
            queries[r][j]=j%DIM==0?(r==0?1:-1):0;
    memset(out,0,sizeof(out));
    assert(!native_ssd_feature_predictor_predict(p,features[0],3,1,0,
        out[0],Q,NULL,NULL)); /* Cold-start fallback. */
    assert(out[0][0]==0);
    assert(native_ssd_feature_predictor_observe(p,features[0],3,queries[0],Q,2));
    assert(native_ssd_feature_predictor_predict(p,features[0],3,2,0.9f,
        out[0],Q,cosines,indices));
    assert(cosines[0]==1 && cosines[1]==1 && indices[0]!=indices[1]);
    assert(memcmp(out,queries,2*Q*sizeof(float))==0);
    /* An invalid accepted batch is not partially incorporated. */
    float bad[2][2]={{1,1},{NAN,0}};
    assert(!native_ssd_feature_predictor_observe(p,bad[0],2,queries[0],Q,2));
    assert(native_ssd_feature_predictor_count(p)==2);
    float weak[2][2]={{1,0},{-1,-1}};
    memset(out,0,sizeof(out));
    assert(!native_ssd_feature_predictor_predict(p,weak[0],2,2,0.5f,
        out[0],Q,cosines,indices));
    assert(out[0][0]==0 && out[1][0]==0); /* No partial output on fallback. */
    float zero[2]={0};
    assert(!native_ssd_feature_predictor_observe(p,zero,2,queries[0],Q,1));
    assert(!native_ssd_feature_predictor_predict(p,features[0],1,1,0,
        out[0],Q,NULL,NULL));
    /* Tie picks newest paired Q rather than an arbitrary duplicate feature. */
    assert(native_ssd_feature_predictor_observe(p,features[0],3,queries[1],Q,1));
    assert(native_ssd_feature_predictor_predict(p,features[0],3,1,1,
        out[0],Q,NULL,NULL));
    assert(out[0][0]==-1);
    assert(native_ssd_feature_predictor_bytes(p)==bytes); /* Bounded ring. */
    native_ssd_feature_predictor_reset(p);
    assert(native_ssd_feature_predictor_count(p)==0);
    assert(native_ssd_feature_predictor_observe(p,features[0],3,queries[0],Q,2));

    /* Real native rank-stage integration: transferred exemplar Q selects an
     * older page unlike newest-first policy. This is synthetic evidence of
     * feature conditioning, not a claim of target-model prediction accuracy. */
    native_ssd_slot *slot=native_ssd_slot_create(argv[1],32,0,0);
    native_ssd_stage *stage=native_ssd_stage_create(HEADS,1,HEADS);
    assert(slot && stage);
    _Float16 *kv=calloc(2*8*16*NATIVE_SSD_DIM,sizeof(*kv));
    assert(kv);
    for (unsigned h=0;h<8;++h)
        for (unsigned t=0;t<16;++t)
            kv[(h*16+t)*NATIVE_SSD_DIM]=t<8?1:-1;
    assert(native_ssd_slot_append(slot,0,16,(const uint16_t *)kv));
    native_ssd_visibility vis={16,16,16};
    native_ssd_staged result;
    assert(native_ssd_feature_predictor_predict(p,features[0],3,1,0.9f,
        out[0],Q,NULL,NULL));
    assert(native_ssd_stage_run(stage,slot,out[0],1,HEADS,DIM,&vis,0,1,&result));
    for (unsigned h=0;h<HEADS;++h)
        assert(result.descriptors[result.selection[h]].position==0);
    assert(native_ssd_feature_predictor_predict(p,features[1],3,1,0.9f,
        out[0],Q,NULL,NULL));
    assert(native_ssd_stage_run(stage,slot,out[0],1,HEADS,DIM,&vis,0,1,&result));
    for (unsigned h=0;h<HEADS;++h)
        assert(result.descriptors[result.selection[h]].position==8);
    /* Metadata ranking neither reads payloads nor warms/changes the hot cache. */
    native_ssd_stats before,after;
    assert(native_ssd_slot_stats(slot,&before));
    assert(native_ssd_stage_select(stage,slot,queries[0],1,HEADS,DIM,&vis,0,1,&result));
    assert(result.pages==NULL);
    for (unsigned h=0;h<HEADS;++h)
        assert(result.descriptors[result.selection[h]].position==0);
    assert(native_ssd_slot_stats(slot,&after));
    assert(before.read_bytes==after.read_bytes && before.page_hits==after.page_hits);
    /* Prefetched payloads genuinely satisfy later unchanged-policy loads. */
    assert(native_ssd_slot_set_hot_pages(slot,16));
    assert(native_ssd_slot_hot_allocated_bytes(slot)>=16*NATIVE_SSD_PAGE_BYTES);
    /* Captured-Q replay is a payload-read comparison, not only recall.
     * Correct predictor saves every demand read; wrong predictor saves none.
     * Counters distinguish demand hits from preload hits and prior slot hits. */
    native_ssd_feature_replay *replay=native_ssd_feature_replay_create(HEADS,1,HEADS);
    native_ssd_feature_replay_stats rs={0};
    assert(replay);
    uint64_t replay_bytes=native_ssd_feature_replay_bytes(replay);
    uint64_t hot_bytes=native_ssd_slot_hot_allocated_bytes(slot);
    assert(native_ssd_feature_replay_run(replay,slot,queries[0],queries[0],
        1,HEADS,DIM,&vis,0,1,&rs));
    assert(rs.visits==1 && !rs.failures && !rs.parity_failures);
    assert(rs.baseline_read_bytes==HEADS*NATIVE_SSD_PAGE_BYTES);
    assert(rs.preload_read_bytes==rs.baseline_read_bytes && !rs.demand_read_bytes);
    assert(!rs.baseline_cache_hits && !rs.preload_cache_hits && rs.demand_cache_hits==HEADS);
    assert(rs.baseline_cache_misses==HEADS && rs.preload_cache_misses==HEADS &&
        rs.demand_cache_misses==0);
    memset(&rs,0,sizeof(rs));
    assert(native_ssd_feature_replay_run(replay,slot,queries[0],queries[1],
        1,HEADS,DIM,&vis,0,1,&rs));
    assert(rs.baseline_read_bytes==rs.demand_read_bytes && !rs.demand_cache_hits);
    assert(rs.preload_read_bytes==rs.demand_read_bytes && !rs.parity_failures);
    assert(rs.demand_cache_misses==HEADS);
    memset(&rs,0,sizeof(rs));
    assert(native_ssd_feature_replay_run(replay,slot,queries[0],NULL,
        1,HEADS,DIM,&vis,0,1,&rs));
    assert(!rs.preload_read_bytes && !rs.preload_cache_hits);
    assert(rs.baseline_read_bytes==rs.demand_read_bytes && !rs.demand_cache_hits);
    assert(native_ssd_feature_replay_bytes(replay)==replay_bytes);
    assert(native_ssd_slot_hot_allocated_bytes(slot)==hot_bytes);
    native_ssd_feature_replay_destroy(replay);
    assert(native_ssd_stage_run(stage,slot,queries[1],1,HEADS,DIM,&vis,0,1,&result));
    assert(native_ssd_slot_stats(slot,&before));
    assert(native_ssd_stage_prefetch(stage,slot,1,HEADS,DIM,&vis,0,1,&result));
    assert(native_ssd_slot_stats(slot,&after));
    assert(after.read_bytes==before.read_bytes && after.page_hits==before.page_hits+HEADS);
    assert(native_ssd_slot_set_hot_pages(slot,0));
    assert(native_ssd_stage_prefetch(stage,slot,1,HEADS,DIM,&vis,0,1,&result));
    for (unsigned h=0;h<HEADS;++h)
        assert(result.descriptors[result.selection[h]].position==8);
    /* Recall excludes policy-mandated sink pages and compares page identity,
     * not result-local descriptor indices. All-zero/miss cases are explicit. */
    native_ssd_page pd[2]={{0,8,0},{8,8,0}},ad[2]={{16,8,0},{0,8,0}};
    uint32_t ps[2]={0,1},as[2]={1,0};
    native_ssd_staged predicted={2,2,NULL,pd,ps},actual={2,2,NULL,ad,as};
    native_ssd_feature_recall recall;
    assert(native_ssd_feature_predictor_recall(&predicted,&actual,1,0,&recall));
    assert(recall.actual_pages==2 && recall.predicted_pages==2 && recall.matched_pages==1);
    assert(native_ssd_feature_predictor_recall(&predicted,&actual,1,8,&recall));
    assert(recall.actual_pages==1 && recall.predicted_pages==1 && recall.matched_pages==0);
    ad[0].count=3; /* Boundary partial tail is mandatory, not ranked. */
    assert(native_ssd_feature_predictor_recall(&predicted,&actual,1,8,&recall));
    assert(recall.actual_pages==0 && recall.matched_pages==0);
    as[0]=99;
    assert(!native_ssd_feature_predictor_recall(&predicted,&actual,1,8,&recall));
    free(kv);
    native_ssd_stage_destroy(stage);
    native_ssd_slot_destroy(slot);
    native_ssd_feature_predictor_destroy(p);
    return 0;
}
