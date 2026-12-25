#include "initialized_model.h"
#include <stdlib.h>
#ifdef NATIVE_MLX_EMBED
#include "runtime_mlx/native_embed_binding/forward.h"
#endif
#ifdef NATIVE_MLX_HEAD
#include "runtime_mlx/native_fallback_head_binding/forward.h"
#endif
#ifdef NATIVE_MLX_LINEAR
#include "runtime_mlx/native_fallback_linear_binding/forward.h"
#endif
#ifdef NATIVE_PACKED_EXPERT_METAL
#include "packed_expert_metal.h"
#endif
#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
#include "runtime_mlx/native_fallback_gate_binding/binding.h"
#endif

void initialized_model_free(initialized_model *m) {
    if (!m) return;
#ifdef NATIVE_MLX_EMBED
    lamq_packed_embed_gpu_free(m->gpu_embed);
#endif
#ifdef NATIVE_MLX_HEAD
    lamq_packed_head_gpu_free(m->gpu_head);
#endif
#ifdef NATIVE_MLX_LINEAR
    for (size_t i = 0; m->gpu_linears && i < m->count; ++i)
        lamq_packed_linear_gpu_free(m->gpu_linears[i]);
    free(m->gpu_linears);
#endif
#ifdef NATIVE_PACKED_EXPERT_METAL
    for (size_t i = 0; m->metal_experts && i < m->count; ++i)
        packed_expert_metal_free(m->metal_experts[i]);
    free(m->metal_experts);
#endif
#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
    for (size_t i = 0; m->fp32_gate_bindings && i < m->count; ++i)
        lamq_mlx_fallback_gate_binding_free(m->fp32_gate_bindings[i]);
    free(m->fp32_gate_bindings);
#endif

    for (size_t i = 0; m->norms && i < m->count; ++i)
        decoder_norms_free(&m->norms[i]);
    for (size_t i = 0; m->routers && i < m->count; ++i)
        moe_router_init_free(&m->routers[i]);
    for (size_t i = 0; m->fast_routers && i < m->count; ++i)
        fast_router_init_free(&m->fast_routers[i]);
    for (size_t i = 0; m->convolutions && i < m->count; ++i)
        conv_layer_free(&m->convolutions[i]);
    for (size_t i = 0; m->attention && i < m->count; ++i)
        attention_steering_free(&m->attention[i]);
    for (size_t i = 0; m->fast_attention && i < m->count; ++i)
        fast_attention_free(&m->fast_attention[i]);
    for (size_t i = 0; m->experts && i < m->count; ++i)
        expert_init_free(&m->experts[i]);
    for (size_t i = 0; m->linears && i < m->count; ++i)
        decoder_linears_free(&m->linears[i]);
    for (size_t i = 0; m->message_gates && i < m->count; ++i)
        message_gate_free(&m->message_gates[i]);
    for (size_t i = 0; m->fast_gates && i < m->count; ++i)
        fast_gate_free(&m->fast_gates[i]);
    for (size_t i = 0; m->qkv_stages && i < m->count; ++i)
        dense_stage_free(&m->qkv_stages[i]);
    for (size_t i = 0; m->output_stages && i < m->count; ++i)
        dense_stage_free(&m->output_stages[i]);
    for (size_t i = 0; m->gu_layouts && i < m->count; ++i)
        unified_moe_free(&m->gu_layouts[i]);
    for (size_t i = 0; m->dn_layouts && i < m->count; ++i)
        unified_moe_free(&m->dn_layouts[i]);
    for (size_t i = 0; m->nvfp && i < m->count; ++i)
        nvfp_slabs_free(&m->nvfp[i]);
    free(m->norms);
    free(m->routers);
    free(m->fast_routers);
    free(m->convolutions);
    free(m->attention);
    free(m->fast_attention);
    free(m->expert_fallbacks);
    free(m->experts);
    free(m->linears);
    free(m->message_gates);
    free(m->fast_gates);
    free(m->qkv_stages);
    free(m->output_stages);
    free(m->decoder_rotations);
    free(m->gu_layouts);
    free(m->dn_layouts);
    free(m->nvfp);
    lut_init_free(&m->fast_luts);
    global_steering_free(&m->global);
    head_free(&m->head);
    fast_head_free(&m->fast_head);
    embed_init_free(&m->embedding);
    steering_overlay_view_free(&m->effective_steering);
    model_weights_free(&m->weights);
    *m = (initialized_model){0};
}

int initialized_model_load(initialized_model *dst, const char *directory,
                           int fast_norms) {
    return initialized_model_load_with_override(dst, directory, fast_norms, NULL);
}

/* Expert maps contain numeric IDs. Refuse a different numbering scheme even
 * when its slab names and row sizes happen to coincide with known formats. */
static int valid_format_ids(json_object *manifest) {
    json_object *ids;
    if (!json_object_object_get_ex(manifest,"fmt_ids",&ids)) return 1;
    if (!json_object_is_type(ids,json_type_object)) return 0;
    json_object_object_foreach(ids,name,value) {
        int fid=inkling_format_id(name);
        if (fid<0 || fid>=INKLING_EXPERT_COUNT ||
            !json_object_is_type(value,json_type_int) ||
            json_object_get_int64(value)!=fid) return 0;
    }
    return 1;
}

/* Stacks reserve zero slots for unused formats. A referenced slot must have
 * a real checkpoint table, including on the fast path that bypasses linears. */
static int valid_linear_tables(const checkpoint_part *layer,const lut_init *luts) {
    json_object *linears=json_object_object_get(layer->metadata,"linears");
    if (!json_object_is_type(linears,json_type_object)) return 0;
    json_object_object_foreach(linears,key,meta) {
        (void)key;
        json_object *name=json_object_object_get(meta,"fmt");
        if (!json_object_is_type(name,json_type_string)) return 0;
        int fid=inkling_format_id(json_object_get_string(name));
        const inkling_format *fmt=inkling_format_get(fid);
        if (!fmt || fid==INKLING_NVFP4) return 0;
        if (fmt->rtr_slot>=0 && !(luts->rtr_mask & (1u<<fid))) return 0;
        if (fid<3 && luts->table[LUT_HT1+fid].count!=2048) return 0;
    }
    return 1;
}

int initialized_model_load_with_override(initialized_model *dst, const char *directory,
                                         int fast_norms, const char *override_path) {
    initialized_model m = {0};
    if (!dst || !directory || (fast_norms != 0 && fast_norms != 1 &&
                                fast_norms != INITIALIZED_MODEL_AUTO)) return 0;
    if (!model_weights_load_with_override(&m.weights, directory, override_path)) goto fail;
    if (!valid_format_ids(m.weights.checkpoint.manifest)) goto fail;
    checkpoint_part steering = *m.weights.steering;
    if (!steering_overlay_view_load(&m.effective_steering, &steering.weights,
                                    override_path)) goto fail;
    steering.weights = m.effective_steering.items;
    json_object *cfg = m.weights.config;
    if (fast_norms == INITIALIZED_MODEL_AUTO &&
        !checkpoint_config_use_fast_metal(cfg, &fast_norms)) goto fail;
    size_t hidden = (size_t)json_object_get_int64(json_object_object_get(cfg, "hidden_size"));
    double eps = json_object_get_double(json_object_object_get(cfg, "rms_norm_eps"));
    double cap = json_object_get_double(json_object_object_get(cfg, "final_logit_softcapping"));
    size_t loop_start = (size_t)json_object_get_int64(json_object_object_get(cfg, "loop_start"));
    size_t loop_end = (size_t)json_object_get_int64(json_object_object_get(cfg, "loop_end"));
    int64_t intermediate = json_object_get_int64(json_object_object_get(cfg, "intermediate_size"));
    int64_t experts = json_object_get_int64(json_object_object_get(cfg, "n_routed_experts"));
    int64_t top_k = json_object_get_int64(json_object_object_get(cfg, "num_experts_per_tok"));
    int64_t heads = json_object_get_int64(json_object_object_get(cfg, "num_key_value_heads"));
    int64_t head_dim = json_object_get_int64(json_object_object_get(cfg, "head_dim"));
    int64_t kv_kernel = json_object_get_int64(json_object_object_get(cfg, "sconv_kernel_size"));
    int64_t post_kernel = json_object_get_int64(json_object_object_get(cfg, "conv_kernel_size"));
    int64_t attention_heads = json_object_get_int64(json_object_object_get(cfg, "num_attention_heads"));
    int64_t d_rel = json_object_get_int64(json_object_object_get(cfg, "d_rel"));
    int64_t rel_extent = json_object_get_int64(json_object_object_get(cfg, "rel_extent"));
    int64_t gate_rank = json_object_get_int64(json_object_object_get(cfg, "loop_gate_rank"));
    if (intermediate <= 0 || experts <= 0 || top_k <= 0 ||
        heads <= 0 || head_dim <= 0 || kv_kernel <= 0 || post_kernel <= 0 ||
        attention_heads <= 0 || d_rel <= 0 || rel_extent <= 0 || gate_rank <= 0 ||
        (uint64_t)intermediate > SIZE_MAX || (uint64_t)experts > SIZE_MAX ||
        (uint64_t)top_k > SIZE_MAX || (uint64_t)heads > SIZE_MAX ||
        (uint64_t)head_dim > SIZE_MAX || (uint64_t)kv_kernel > SIZE_MAX ||
        (uint64_t)post_kernel > SIZE_MAX || (uint64_t)attention_heads > SIZE_MAX ||
        (uint64_t)d_rel > SIZE_MAX || (uint64_t)rel_extent > SIZE_MAX ||
        (uint64_t)gate_rank > SIZE_MAX ||
        (size_t)heads > SIZE_MAX / (size_t)head_dim ||
        (size_t)attention_heads > SIZE_MAX / (size_t)head_dim ||
        (size_t)intermediate > SIZE_MAX / 2) goto fail;
    double route_scale = json_object_get_double(json_object_object_get(cfg, "route_scale"));
    const tensor *norm = tensor_store_find(&steering.weights,
                                          "model.embed_tokens.embed_norm.weight");
    if (!norm || norm->rank != 1 || norm->shape[0] != hidden ||
        !embed_init_load(&m.embedding, m.weights.embedding, m.weights.luts, norm, eps) ||
        !head_init(&m.head, m.weights.head, m.weights.luts, cap, hidden) ||
        (fast_norms && !fast_head_init(&m.fast_head, m.weights.head, cap, hidden)) ||
        !global_steering_init(&m.global, &steering, hidden,
                              loop_end - loop_start) ||
        !lut_init_load(&m.fast_luts, m.weights.luts)) goto fail;
    m.count = m.weights.count;
    if (m.count > SIZE_MAX / sizeof(*m.norms) ||
        m.count > SIZE_MAX / sizeof(*m.routers) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.fast_routers)) ||
        m.count > SIZE_MAX / sizeof(*m.convolutions) ||
        m.count > SIZE_MAX / sizeof(*m.attention) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.fast_attention)) ||
        m.count > SIZE_MAX / sizeof(*m.experts) ||
        m.count > SIZE_MAX / sizeof(*m.expert_fallbacks) ||
        (!fast_norms && m.count > SIZE_MAX / sizeof(*m.linears)) ||
        m.count > SIZE_MAX / sizeof(*m.message_gates) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.fast_gates)) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.qkv_stages)) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.output_stages)) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.decoder_rotations)) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.gu_layouts)) ||
        (fast_norms && m.count > SIZE_MAX / sizeof(*m.dn_layouts)) ||
        m.count > SIZE_MAX / sizeof(*m.nvfp)) goto fail;
    m.norms = calloc(m.count, sizeof(*m.norms));
    m.routers = calloc(m.count, sizeof(*m.routers));
    if (fast_norms) m.fast_routers = calloc(m.count, sizeof(*m.fast_routers));
    m.convolutions = calloc(m.count, sizeof(*m.convolutions));
    m.attention = calloc(m.count, sizeof(*m.attention));
    if (fast_norms) m.fast_attention = calloc(m.count, sizeof(*m.fast_attention));
    m.experts = calloc(m.count, sizeof(*m.experts));
    m.expert_fallbacks = calloc(m.count, sizeof(*m.expert_fallbacks));
    if (!fast_norms) m.linears = calloc(m.count, sizeof(*m.linears));
    m.message_gates = calloc(m.count, sizeof(*m.message_gates));
    if (fast_norms) m.fast_gates = calloc(m.count, sizeof(*m.fast_gates));
    if (fast_norms) m.qkv_stages = calloc(m.count, sizeof(*m.qkv_stages));
    if (fast_norms) m.output_stages = calloc(m.count, sizeof(*m.output_stages));
    if (fast_norms) m.decoder_rotations = calloc(m.count, sizeof(*m.decoder_rotations));
    if (fast_norms) m.gu_layouts = calloc(m.count, sizeof(*m.gu_layouts));
    if (fast_norms) m.dn_layouts = calloc(m.count, sizeof(*m.dn_layouts));
    m.nvfp = calloc(m.count, sizeof(*m.nvfp));
    if (!m.norms || !m.routers || !m.convolutions || !m.attention ||
        !m.experts || !m.expert_fallbacks || (!fast_norms && !m.linears) || !m.message_gates || !m.nvfp ||
        (fast_norms && (!m.fast_routers || !m.fast_gates || !m.qkv_stages || !m.output_stages || !m.decoder_rotations ||
                        !m.gu_layouts || !m.dn_layouts || !m.fast_attention))) goto fail;
    for (size_t i = 0; i < m.count; ++i)
        if (!valid_linear_tables(m.weights.layers[i].packed,&m.fast_luts) ||
            !decoder_norms_init(&m.norms[i], &steering, i, hidden,
                                m.weights.layers[i].is_local, fast_norms) ||
             !moe_router_init_load(&m.routers[i], &steering,
                                  m.weights.layers[i].packed, i, hidden,
                                  (size_t)intermediate, (size_t)experts,
                                   (size_t)top_k, route_scale) ||
             (fast_norms && !fast_router_init_load(&m.fast_routers[i], &m.routers[i])) ||
             !conv_layer_init(&m.convolutions[i], &steering, i,
                             m.weights.layers[i].is_local, hidden,
                             (size_t)heads * (size_t)head_dim, (size_t)heads,
                             (size_t)kv_kernel, (size_t)post_kernel) ||
             !attention_steering_init(&m.attention[i], &steering, i,
                                      hidden, (size_t)attention_heads,
                                      (size_t)head_dim, (size_t)d_rel,
                                      (size_t)rel_extent) ||
             (fast_norms && !fast_attention_init(&m.fast_attention[i],
                                                  &m.attention[i],
                                                  &m.convolutions[i])) ||
             !expert_init_load(&m.experts[i], m.weights.layers[i].packed,
                               (size_t)experts) ||
             !expert_fallback_bind(&m.expert_fallbacks[i], &m.experts[i],
                                   m.weights.luts) ||
             (!fast_norms && !decoder_linears_init(&m.linears[i],
                                                    m.weights.layers[i].packed,
                                                    m.weights.luts)) ||
             !message_gate_init(&m.message_gates[i], &steering, i,
                                m.weights.layers[i].is_loop, hidden,
                                (size_t)gate_rank) ||
             (fast_norms && !fast_gate_init(&m.fast_gates[i],
                                             &m.message_gates[i], hidden,
                                             (size_t)gate_rank)) ||
             (fast_norms && !dense_stage_layer_init(&m.qkv_stages[i],
                                                     m.weights.layers[i].packed,
                                                     0, hidden)) ||
              (fast_norms && !dense_stage_layer_init(&m.output_stages[i],
                                                      m.weights.layers[i].packed,
                                                      1, (size_t)attention_heads *
                                                         (size_t)head_dim)) ||
              (fast_norms && !decoder_rotation_view_init(&m.decoder_rotations[i],
                                                         &m.qkv_stages[i],
                                                         &m.output_stages[i])) ||
             (fast_norms && !unified_moe_init(&m.gu_layouts[i],
                                               &m.experts[i].gu,
                                               2 * (size_t)intermediate, hidden)) ||
             (fast_norms && !unified_moe_init(&m.dn_layouts[i],
                                               &m.experts[i].dn, hidden,
                                               (size_t)intermediate)) ||
            !nvfp_slabs_init(&m.nvfp[i], m.weights.layers[i].packed, hidden,
                             (size_t)intermediate, (size_t)experts)) goto fail;
#if defined(NATIVE_MLX_GATE) && defined(NATIVE_GATE_FP32)
    if (!fast_norms) {
        m.fp32_gate_bindings = calloc(m.count, sizeof(*m.fp32_gate_bindings));
        if (!m.fp32_gate_bindings) goto fail;
        for (size_t i = 0; i < m.count; ++i)
            if (m.message_gates[i].is_loop &&
                !lamq_mlx_fallback_gate_binding_create_fp32(&m.fp32_gate_bindings[i],
                                                           &m.message_gates[i])) goto fail;
    }
#endif
#ifdef NATIVE_MLX_LINEAR
    if (!fast_norms) {
        m.gpu_linears = calloc(m.count, sizeof(*m.gpu_linears));
        for (size_t i = 0; m.gpu_linears && i < m.count; ++i)
            lamq_packed_linear_gpu_create(&m.gpu_linears[i], &m.linears[i]);
    }
#endif
#ifdef NATIVE_PACKED_EXPERT_METAL
    if (!fast_norms) {
        m.metal_experts = calloc(m.count, sizeof(*m.metal_experts));
        for (size_t i = 0; m.metal_experts && i < m.count; ++i)
            packed_expert_metal_create(&m.metal_experts[i], &m.experts[i],
                &m.expert_fallbacks[i], &m.routers[i]);
    }
#endif
    initialized_model_free(dst);
    *dst = m;
#ifdef NATIVE_MLX_EMBED
    /* The owner borrows the final embedding address, not temporary m.embedding. */
    if (dst->embedding.fast)
        lamq_packed_embed_gpu_create(&dst->gpu_embed, &dst->embedding);
#endif
#ifdef NATIVE_MLX_HEAD
    /* The owner borrows the final head address, not the temporary m.head. */
    if (!fast_norms)
        lamq_packed_head_gpu_create(&dst->gpu_head, &dst->head);
#endif
    return 1;
fail:
    initialized_model_free(&m);
    return 0;
}
