#include "native_decoder_layer_checkpoint.h"

static int matrix(const initialized_tensor *t, size_t rows, size_t cols) {
    return t->data && t->rank==2 && t->shape[0]==rows && t->shape[1]==cols &&
        t->count==rows*cols;
}

static const unsigned linear_slots[NLP_COUNT]={0,1,2,5,4,3};

int native_layer_checkpoint_plan_init(native_layer_checkpoint_plan *dst,
    const initialized_model *model, size_t layer, const decoder_linears *linears,
    uint32_t tokens, uint32_t capacity) {
    if (!dst || !model || !linears || layer>=model->count || !model->weights.layers ||
        !model->weights.config || !model->convolutions || !model->attention ||
        !tokens || tokens>8 || capacity<tokens) return 0;
    json_object *cfg=model->weights.config;
    int fast=0;
    if (!checkpoint_config_use_fast_metal(cfg,&fast) || !fast) return 0;
    int64_t post=json_object_get_int64(json_object_object_get(cfg,"conv_kernel_size"));
    int64_t floor=json_object_get_int64(json_object_object_get(cfg,"log_scaling_n_floor"));
    if (post<=0 || post>UINT32_MAX || floor<=0 || floor>INT32_MAX) return 0;
    const model_layer_weights *lw=&model->weights.layers[layer];
    const attention_steering *a=&model->attention[layer];
    const initialized_conv_layer *c=&model->convolutions[layer];
    if (a->layer_idx!=layer || c->layer_index!=layer || c->is_sliding!=lw->is_local ||
        !matrix(&a->q_scale,24,128) || !matrix(&a->rel_scale,24,16) ||
        !matrix(&a->rel_proj,16,1024) || !matrix(&a->sink_w,24,2304) ||
        !matrix(&c->post_attn_conv,(size_t)post,2304) || !matrix(&c->post_mlp_conv,(size_t)post,2304)) return 0;
    if (lw->is_local) {
        if (!matrix(&c->k_conv,4,1024) || !matrix(&c->v_conv,4,1024)) return 0;
    } else if (!matrix(&c->k_dyn_static,4,1024) || !matrix(&c->v_dyn_static,4,1024) ||
               !matrix(&c->k_dyn_proj,32,2304) || !matrix(&c->v_dyn_proj,32,2304)) return 0;
    native_layer_checkpoint_plan p={0};
    p.prep=(native_attention_prep_config){tokens,24,8,128,16,2304,0,
        lw->is_local?0:(uint32_t)floor,
        json_object_get_double(json_object_object_get(cfg,"qk_l2_clip_threshold")),
        json_object_get_double(json_object_object_get(cfg,"rel_l2_clip_threshold")),
        json_object_get_double(json_object_object_get(cfg,"rms_norm_eps")),
        json_object_get_double(json_object_object_get(cfg,"log_scaling_alpha"))};
    p.kv=(native_kv_config){tokens,24,8,128,capacity,0,0,0,lw->is_local?1024:0,1024,16,0,0};
    p.gate_cap=json_object_get_double(json_object_object_get(cfg,"mlp_gate_softcap"));
    p.up_cap=json_object_get_double(json_object_object_get(cfg,"mlp_up_softcap"));
    size_t sizes[NAP_BUFFER_COUNT];
    if (!native_attention_prep_sizes(p.prep,sizes) || !native_kv_sizes(&p.kv,1,sizes) ||
        !isfinite(p.gate_cap) || p.gate_cap<=0 || !isfinite(p.up_cap) || p.up_cap<=0) return 0;
    const uint32_t widths[NLP_COUNT]={3072,1024,1024,384,3072,2304};
    for (unsigned i=0;i<NLP_COUNT;++i) {
        const initialized_linear *l=&linears->items[linear_slots[i]];
        if (l->n!=(i==NLP_OUT?3072:2304) || l->m!=widths[i] || l->k>8 || l->g>4) return 0;
        p.projection[i]=(native_dense_projection_config){tokens,(uint32_t)l->n,(uint32_t)l->m,
            (uint32_t)l->k,(uint32_t)l->g,(uint32_t)l->out_rot,0};
        if (!native_dense_projection_sizes(p.projection[i],sizes) ||
            l->codes.bytes!=sizes[NDP_CODES] || l->scales.bytes!=sizes[NDP_SCALES] ||
            !l->codes.data || !l->scales.data || l->codes.dtype[0]=='>' || l->scales.dtype[0]=='>' ||
            (l->g?(l->lut.bytes!=sizes[NDP_TABLE] || !l->lut.data || l->lut.dtype[0]=='>'):
                  (l->levels.count!=sizes[NDP_TABLE]/4 || !l->levels.data)) ||
            l->signs_in.count!=sizes[NDP_SIGNS_IN]/4 || !l->signs_in.data ||
            (l->out_rot && (l->signs_out.count!=sizes[NDP_SIGNS_OUT]/4 || !l->signs_out.data))) return 0;
    }
    for (unsigned i=0;i<NLC_COUNT;++i) {
        int dynamic=i<=NLC_V && !lw->is_local;
        p.conv[i]=(native_conv_config){tokens,i<=NLC_V?1024:2304,i<=NLC_V?4:(uint32_t)post,
            capacity,0,dynamic?8:0,dynamic?2304:0,
            i==NLC_MOE || (i==NLC_ATTENTION && !lw->is_block_boundary),0,0};
        uint64_t ring=(uint64_t)p.conv[i].kernel-1+tokens;
        if (ring<capacity) p.conv[i].ring_rows=(uint32_t)ring;
        if (!native_conv_sizes(&p.conv[i],1,sizes)) return 0;
    }
    *dst=p;
    return 1;
}
