#include "native_target_checkpoint.h"

int native_target_checkpoint_plan_init(native_target_checkpoint_plan *dst,
    const initialized_model *model, uint32_t max_rows) {
    if (!dst || !model || !max_rows || max_rows>8) return 0;
    const embed_init *e=&model->embedding;
    const initialized_head *h=&model->head;
    float eps=(float)e->eps, cap=(float)h->cap;
    if (!e->fast || e->hidden_size!=2304 || h->hidden_size!=2304 ||
        !e->vocab_size || e->vocab_size>INT32_MAX || !h->vocabulary || h->vocabulary>e->vocab_size ||
        !e->bucket_count || e->bucket_count>UINT32_MAX/2304 ||
        !e->fast_codes_count || e->fast_codes_count>UINT32_MAX ||
        e->fast_scales_count!=e->vocab_size || !e->fast_levels_count ||
        e->fast_levels_count>UINT32_MAX || e->norm.count!=2304 ||
        !e->inv_order || !e->fast_b_hi || !e->fast_b_dims || !e->fast_codes ||
        !e->fast_scales || !e->fast_levels || !e->fast_rtr_luts || !e->fast_signs_all ||
        !e->norm.data || !isfinite(eps) || eps<=0 || !isfinite(cap) ||
        !h->count || h->count>h->vocabulary || !h->buckets || !h->order) return 0;
    native_target_checkpoint_plan p={
        {max_rows,(uint32_t)e->vocab_size,(uint32_t)e->bucket_count,eps},
        {max_rows,2304,(uint32_t)h->vocabulary,(uint32_t)h->count,cap,0},
        e->fast_codes_count,e->fast_scales_count,e->fast_levels_count,0};
    size_t offset=0;
    for (size_t i=0;i<h->count;++i) {
        const head_bucket *b=&h->buckets[i];
        if (b->offset!=offset || b->rows>h->vocabulary-offset || b->k>8) return 0;
        native_target_head_bucket shape={(uint32_t)b->rows,(uint32_t)b->k};
        size_t bytes[NTH_BUCKET_BUFFER_COUNT];
        if (!native_target_head_sizes(p.head,shape,bytes) || b->codes.bytes!=bytes[NTH_CODES]) return 0;
        offset+=b->rows;
        if (b->rows>p.max_bucket_rows) p.max_bucket_rows=b->rows;
    }
    if (offset!=h->vocabulary) return 0;
    *dst=p;
    return 1;
}
