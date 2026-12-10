#include "native_attention_forward.h"
#include "conv_forward.h"
#include "message_gate_forward.h"
#include "native_gqa_reference.h"
#include "native_norm_reference.h"
#include "packed_linear_forward.h"
#include "native_gpu_lane.h"
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE)
#include "runtime_mlx/native_metal_bridge/attention.h"
#endif
#ifdef NATIVE_MLX_LINEAR
#include "runtime_mlx/native_fallback_linear_binding/forward.h"
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct lamq_packed_linear_gpu;

static int project(const struct lamq_packed_linear_gpu *gpu,
    const initialized_linear *p, size_t i, const float *x, size_t tokens, float *y) {
#ifdef NATIVE_MLX_LINEAR
    if (gpu)
        return lamq_packed_linear_gpu_forward(gpu, p+i, (lamq_fallback_linear_id)i, x, tokens, y);
#else
    (void)gpu;
#endif
    int ok=packed_linear_forward(p+i, x, tokens, y);
    if (ok) LINEAR_PATH_RECORD(LINEAR_CPU);
    return ok;
}


static int vector(const initialized_tensor *w, size_t width) {
    return w->data && w->rank == 1 && w->shape[0] == width && w->count == width;
}

static int matrix(const initialized_tensor *w, size_t rows, size_t cols) {
    return w->data && w->rank == 2 && w->shape[0] == rows &&
        w->shape[1] == cols && w->count == rows * cols;
}

static int fits(size_t a, size_t b) {
    return a && b && a <= SIZE_MAX / sizeof(float) / b;
}

static float *buffer(size_t rows, size_t width) {
    return malloc(rows * width * sizeof(float));
}

/* Work on private convolution history so a failed later projection cannot
 * advance either committed slot. Only the bounded kernel history is copied. */
static int history_copy(const conv_history *src, conv_history *dst) {
    if (conv_history_init(dst, src->batch, src->channels, src->kernel,
                          src->max_chunk) != KV_SLAB_OK) return 0;
    if (src->history) {
        size_t bytes = src->batch * (src->kernel - 1) * src->channels * sizeof(float);
        dst->history = malloc(bytes);
        if (!dst->history) return 0;
        memcpy(dst->history, src->history, bytes);
    }
    return 1;
}

#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
static int convolve_root(conv_history *h, const initialized_tensor *w,
    const lamq_mlx_array *input, size_t tokens, int commit, lamq_mlx_array **out) {
    if (!h->kernel || tokens>h->max_chunk || !matrix(w,h->kernel,h->channels)) return 0;
    size_t prior=(h->kernel-1)*h->channels;
    float *next=commit && prior ? malloc(prior*sizeof(float)) : NULL;
    if (commit && prior && !next) return 0;
    int ok=native_mlx_short_conv_root(input,w->data,
        (const float *)h->history,tokens,h->channels,h->kernel,next,out);
    if (ok && next) { free(h->history); h->history=(unsigned char *)next; }
    else free(next);
    return ok;
}
#endif

static void scaled(float *x, size_t tokens, size_t width, const float *w) {
    for (size_t t = 0; t < tokens; ++t)
        for (size_t i = 0; i < width; ++i) x[t * width + i] *= w[i];
}

static void append_heads(float *dst, const float *prefix, const float *tail,
                         size_t old, size_t tokens, size_t heads, size_t dim) {
    for (size_t h = 0; h < heads; ++h) {
        float *plane = dst + h * (old + tokens) * dim;
        if (old) memcpy(plane, prefix + h * old * dim, old * dim * sizeof(float));
        for (size_t t = 0; t < tokens; ++t)
            memcpy(plane + (old + t) * dim, tail + (t * heads + h) * dim,
                   dim * sizeof(float));
    }
}

#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
static int batch_roots(const struct lamq_packed_linear_gpu *gpu, const void *weights,
    size_t id, const lamq_mlx_array *const *inputs, size_t count, lamq_mlx_array **roots)
{
    return lamq_packed_linear_gpu_forward_batched_arrays(gpu, weights,
        (lamq_fallback_linear_id)id, inputs, count, roots);
}

static int cohort_project(native_model_root_stage stage,
    const struct lamq_packed_linear_gpu *gpu, const initialized_linear *p,
    lamq_fallback_linear_id id, const lamq_mlx_array *input,
    float *host, lamq_mlx_array **root)
{
    if (!stage.forward || p->out_rot ||
        !lamq_packed_linear_gpu_accepts_array(gpu,p,id)) return 0;
    if (!stage.forward(stage.user,batch_roots,gpu,p,id,input,root)) {
        lamq_mlx_array_destroy(*root);
        *root = NULL;
        return 0;
    }
    if (!host) return 1;
    int ok = NATIVE_MLX_STAGE(MLX_PROJECTION,
        !lamq_mlx_array_copy_to_host(*root,host,p->m*sizeof(float)));
    lamq_mlx_array_destroy(*root);
    *root = NULL;
    return ok;
}

static int make_rms_root(const float *hidden, const float *weight, size_t tokens,
    size_t width, float eps, lamq_mlx_array **root) {
    int32_t dims[]={(int32_t)tokens,(int32_t)width};
    lamq_mlx_array *x=NULL,*w=NULL;
    int ok=!lamq_mlx_array_from_host(hidden,tokens*width*sizeof(float),
            (lamq_mlx_shape){dims,2,LAMQ_F32},&x) &&
        !lamq_mlx_array_from_host(weight,width*sizeof(float),
            (lamq_mlx_shape){dims+1,1,LAMQ_F32},&w) &&
        !lamq_mlx_array_rms_norm(x,w,eps,LAMQ_MLX_GPU,root);
    lamq_mlx_array_destroy(x);
    lamq_mlx_array_destroy(w);
    return ok;
}

static int project_rms(const struct lamq_packed_linear_gpu *gpu, const decoder_linears *linears,
    const lamq_packed_linear_request requests[5], const float *const hidden[3],
    const initialized_tensor *const norm[3], size_t tokens, size_t width, float eps,
    int sliding, float *prepared[3], lamq_mlx_array *outputs[5],
    native_model_root_stage stage) {
    if (tokens > INT32_MAX || width > INT32_MAX) return 0;
    for (size_t i=0; i<5; ++i)
        if (!lamq_packed_linear_gpu_accepts_array(gpu,&linears->items[requests[i].id],requests[i].id)) return 0;
    lamq_mlx_array *roots[3]={0};
    size_t bytes=tokens*width*sizeof(float);
    int ok=0;
    for (size_t i=0; i<3; ++i) {
        if (i && hidden[i]==hidden[0] && norm[i]==norm[0]) {
            roots[i]=roots[0];
            continue;
        }
        const float *x=hidden[i], *w=norm[i]->data;
        lamq_mlx_array **dst=&roots[i];
        if (!NATIVE_MLX_STAGE(MLX_RMS_ROOT,make_rms_root(x,w,tokens,width,eps,dst))) goto done;
    }
    const lamq_mlx_array *inputs[]={roots[0],roots[1],roots[2],roots[0],roots[0]};
    int projected = stage.forward && tokens == 1;
    if (projected) {
        for (size_t i=0; i<5; ++i) {
            const initialized_linear *p=&linears->items[requests[i].id];
            if (!cohort_project(stage,gpu,p,requests[i].id,inputs[i],requests[i].y,&outputs[i]) &&
                !lamq_packed_linear_gpu_forward_many_arrays(gpu,linears,requests+i,1,tokens,
                    inputs+i,outputs+i)) {
                projected=0;
                break;
            }
        }
        if (!projected) for (size_t i=0; i<5; ++i) {
            lamq_mlx_array_destroy(outputs[i]);
            outputs[i]=NULL;
        }
    }
    if (!projected && !lamq_packed_linear_gpu_forward_many_arrays(gpu,linears,requests,5,tokens,inputs,outputs)) goto done;
    /* Sink logits and global dynamic convolutions still consume host rows. */
    for (size_t i=0; i<(sliding ? 1u : 3u); ++i) {
        lamq_mlx_array *root=roots[i];
        float *dst=prepared[i];
        if (!NATIVE_MLX_STAGE(MLX_RMS_READBACK,!lamq_mlx_array_copy_to_host(root,dst,bytes))) goto done;
    }
    ok=1;
done:
    for (size_t i=1; i<3; ++i)
        if (roots[i]!=roots[0]) lamq_mlx_array_destroy(roots[i]);
    lamq_mlx_array_destroy(roots[0]);
    if (!ok) for (size_t i=0; i<5; ++i) {
        lamq_mlx_array_destroy(outputs[i]); outputs[i]=NULL;
    }
    return ok;
}
#endif

static int attention_forward(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const message_gate_state *gates,
    const float *const hidden[3], const float *const messages[3], int normalized,
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output, const struct lamq_packed_linear_gpu *gpu,
    struct native_mlx_device_kv *device_kv, const decoder_norms *input_norms,
    native_model_root_stage root_stage) {
#if !defined(NATIVE_MLX_ATTENTION) || defined(NATIVE_RMS_PAIRWISE) || !defined(NATIVE_MLX_LINEAR)
    (void)root_stage;
#endif
#if !defined(NATIVE_MLX_ATTENTION) || defined(NATIVE_RMS_PAIRWISE)
    (void)device_kv;
#endif
    int resident_segment = 0;
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE)
    resident_segment = native_mlx_attention_segment_enabled();
#endif
    if (!c || !linears || !s || !conv || !hidden || !kh || !vh || kh == vh ||
        !new_k || !new_v || !output || !tokens || position0 < 0 ||
        tokens - 1 > (size_t)(INT32_MAX - position0) || old > (size_t)position0 ||
        (old && (!prefix_k || !prefix_v) && !(resident_segment && device_kv && !prefix_k && !prefix_v)) ||
        (commit_conv != 0 && commit_conv != 1) ||
        !fits(c->heads, c->head_dim) || !fits(c->kv_heads, c->head_dim) ||
        !fits(c->heads, c->d_rel) || !fits(c->heads, c->rel_extent) ||
        !fits(c->d_rel, c->rel_extent) || !fits(c->heads, c->hidden) ||
        c->heads % c->kv_heads || !isfinite(c->eps) || c->eps <= 0 ||
        !isfinite(c->qk_clip) || c->qk_clip < 0 ||
        !isfinite(c->rel_clip) || c->rel_clip < 0 ||
        (conv->is_sliding ? (!c->window || old > c->window) :
         (c->window || old != (size_t)position0 || !isfinite(c->log_alpha) || c->log_floor <= 0)))
        return 0;
    size_t qwidth = c->heads * c->head_dim, kvwidth = c->kv_heads * c->head_dim;
    size_t rwidth = c->heads * c->d_rel, logits = c->heads * c->rel_extent;
    size_t total = old + tokens;
    /* Only causal distances inside the live KV span can be observed.
     * Keep the packed projection stride unchanged, but materialize a
     * compact relative bias table for short contexts. */
    const char *compact = getenv("NATIVE_COMPACT_REL_BIAS");
    int compact_bias = compact && !strcmp(compact, "1");
    size_t bias_extent = c->rel_extent;
    if (compact_bias) {
        if (bias_extent > total) bias_extent = total;
        if (c->window && bias_extent > c->window) bias_extent = c->window;
        logits = c->heads * bias_extent;
    }
    if (!fits(tokens, c->hidden) || !fits(tokens, qwidth) || !fits(total, kvwidth) ||
        !fits(tokens, rwidth) || !fits(tokens, logits) ||
        !matrix(&s->q_scale, c->heads, c->head_dim) ||
        !matrix(&s->rel_scale, c->heads, c->d_rel) ||
        !matrix(&s->rel_proj, c->d_rel, c->rel_extent) ||
        !matrix(&s->sink_w, c->heads, c->hidden) ||
        kh->batch != 1 || vh->batch != 1 || kh->channels != kvwidth || vh->channels != kvwidth)
        return 0;
    const initialized_linear *p = linears->items;
    const size_t m[] = {qwidth, kvwidth, kvwidth, c->hidden, qwidth, rwidth};
    for (size_t i = 0; i < 6; ++i)
        if (p[i].m != m[i] || p[i].n != (i == 3 ? qwidth : c->hidden)) return 0;
    const initialized_tensor *norm[] = {
        conv->is_sliding ? &conv->in_ln : &conv->q_in_ln,
        conv->is_sliding ? &conv->in_ln : &conv->k_in_ln,
        conv->is_sliding ? &conv->in_ln : &conv->v_in_ln};
    if (input_norms) {
        norm[0] = input_norms->is_sliding ? &input_norms->in_ln : &input_norms->q_in_ln;
        norm[1] = input_norms->is_sliding ? &input_norms->in_ln : &input_norms->k_in_ln;
        norm[2] = input_norms->is_sliding ? &input_norms->in_ln : &input_norms->v_in_ln;
    }
    for (size_t i = 0; i < 3; ++i)
        if (!hidden[i] || (!normalized && !vector(norm[i], c->hidden)) ||
            (messages && !messages[i])) return 0;
    if (messages && (!gates || gates->q.forget_proj.shape[0] != c->hidden ||
                     gates->k.forget_proj.shape[0] != c->hidden ||
                     gates->v.forget_proj.shape[0] != c->hidden)) return 0;
    if (!conv->is_sliding && (conv->k_dyn_proj.shape[1] != c->hidden ||
                              conv->v_dyn_proj.shape[1] != c->hidden)) return 0;

    float *prepared[3] = {0};
    const float *in[3] = {hidden[0], hidden[1], hidden[2]};
    if (!normalized) {
        for (size_t i = 0; i < 3; ++i) {
            prepared[i] = buffer(tokens,c->hidden);
            in[i] = prepared[i];
        }
    }
    float *q = buffer(tokens,qwidth), *k = buffer(tokens,kvwidth), *v = buffer(tokens,kvwidth);
    float *kc = buffer(tokens,kvwidth), *vc = buffer(tokens,kvwidth);
    float *all_k = resident_segment ? NULL : buffer(total,kvwidth);
    float *all_v = resident_segment ? NULL : buffer(total,kvwidth);
    float *rel = buffer(tokens,rwidth), *bias = resident_segment ? NULL : buffer(tokens,logits);
    float *sink = resident_segment ? NULL : buffer(tokens,c->heads);
    float *attn = buffer(tokens,qwidth);
    float *gate = buffer(tokens,qwidth), *out = buffer(tokens,c->hidden);
    int32_t *pos = malloc(tokens * sizeof(*pos));
    float *q_tau = resident_segment ? buffer(tokens,1) : NULL;
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
    lamq_mlx_array *resident_attn = NULL;
    lamq_mlx_array **resident_dst = &resident_attn;
    lamq_mlx_array *projection_roots[5] = {0}, *k_conv_root=NULL, *v_conv_root=NULL;
    const char *conv_mode=getenv("NATIVE_MLX_CONV_RESIDENT");
    int resident_conv=conv->is_sliding && conv_mode && !strcmp(conv_mode,"1");
    int rms_projected = 0;
#endif
    conv_history kt = {0}, vt = {0};
    int ok = 0;
    if (!in[0] || !in[1] || !in[2] || !q || !k || !v || !kc || !vc ||
        (!resident_segment && (!all_k || !all_v || !bias || !sink)) ||
        !rel || !attn || !gate || !out || !pos || (resident_segment && !q_tau) ||
        !history_copy(kh, &kt) || !history_copy(vh, &vt)) goto done;
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
    if (input_norms && gpu) {
        int keep_roots = resident_segment && lamq_packed_linear_gpu_accepts_array(gpu,p+3,LAMQ_FALLBACK_LINEAR_O);
        const lamq_packed_linear_request requests[] = {
            {LAMQ_FALLBACK_LINEAR_Q,NULL,keep_roots && !p[0].out_rot ? NULL : q},
            {LAMQ_FALLBACK_LINEAR_K,NULL,keep_roots && resident_conv && !p[1].out_rot ? NULL : k},
            {LAMQ_FALLBACK_LINEAR_V,NULL,keep_roots && resident_conv && !p[2].out_rot ? NULL : v},
            {LAMQ_FALLBACK_LINEAR_REL,NULL,rel},
            {LAMQ_FALLBACK_LINEAR_O_GATE,NULL,keep_roots && !p[4].out_rot ? NULL : gate}};
        rms_projected = project_rms(gpu,linears,requests,hidden,norm,tokens,c->hidden,c->eps,
             conv->is_sliding,prepared,projection_roots,root_stage);
    }
    if (!rms_projected)
#endif
    for (size_t i = 0; !normalized && i < 3; ++i) {
        const float *src = hidden[i];
        if (messages) {
            if (!message_gate_forward(gates, (message_gate_kind)i, src, messages[i], tokens, prepared[i])) goto done;
            src = in[i];
        }
        if (!native_rms_norm(src, tokens, c->hidden, norm[i]->data, c->eps, prepared[i])) goto done;
    }
    for (size_t t = 0; t < tokens; ++t) pos[t] = position0 + (int32_t)t;
#ifdef NATIVE_MLX_LINEAR
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE)
    if (rms_projected) { /* Projections and host norm consumers are ready. */ }
    else
#endif
    if (gpu) {
        const lamq_packed_linear_request requests[] = {
            {LAMQ_FALLBACK_LINEAR_Q,in[0],q}, {LAMQ_FALLBACK_LINEAR_K,in[1],k},
            {LAMQ_FALLBACK_LINEAR_V,in[2],v}, {LAMQ_FALLBACK_LINEAR_REL,in[0],rel},
            {LAMQ_FALLBACK_LINEAR_O_GATE,in[0],gate}};
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE)
        int projected = 0;
        if (resident_segment && (!p[0].out_rot || !p[4].out_rot ||
            (resident_conv && (!p[1].out_rot || !p[2].out_rot))) &&
            lamq_packed_linear_gpu_accepts_array(gpu,p+3,LAMQ_FALLBACK_LINEAR_O)) {
            const lamq_packed_linear_request resident_requests[] = {
                {LAMQ_FALLBACK_LINEAR_Q,in[0],p[0].out_rot?q:NULL},
                {LAMQ_FALLBACK_LINEAR_K,in[1],resident_conv && !p[1].out_rot?NULL:k},
                {LAMQ_FALLBACK_LINEAR_V,in[2],resident_conv && !p[2].out_rot?NULL:v}, {LAMQ_FALLBACK_LINEAR_REL,in[0],rel},
                {LAMQ_FALLBACK_LINEAR_O_GATE,in[0],p[4].out_rot?gate:NULL}};
            projected = lamq_packed_linear_gpu_forward_many_roots(gpu,linears,
                resident_requests,5,tokens,projection_roots);
        }
        if (!projected)
#endif
            if (!lamq_packed_linear_gpu_forward_many(gpu,linears,requests,5,tokens)) goto done;
    } else
#endif
    if (!project(gpu, p, 0, in[0], tokens, q) ||
        !project(gpu, p, 1, in[1], tokens, k) ||
        !project(gpu, p, 2, in[2], tokens, v) ||
        !project(gpu, p, 5, in[0], tokens, rel) ||
        !project(gpu, p, 4, in[0], tokens, gate)) goto done;
    if (!resident_segment) scaled(q, tokens, qwidth, s->q_scale.data);
    scaled(rel, tokens, rwidth, s->rel_scale.data);
    if ((!resident_segment && !native_l2_clip(q,tokens*c->heads,c->head_dim,c->qk_clip,q)) ||
        !native_l2_clip(rel,tokens*c->heads,c->d_rel,c->rel_clip,rel)) goto done;
    if (!conv->is_sliding &&
        ((!resident_segment && !native_log_scale(q,pos,tokens,c->heads,c->head_dim,c->log_alpha,c->log_floor,q)) ||
         !native_log_scale(rel,pos,tokens,c->heads,c->d_rel,c->log_alpha,c->log_floor,rel))) goto done;
    if (conv->is_sliding) {
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
        if (projection_roots[1]) {
            if (!convolve_root(&kt,&conv->k_conv,projection_roots[1],tokens,commit_conv,&k_conv_root)) goto done;
        } else
#endif
        if (short_conv_forward(&kt,&conv->k_conv,k,tokens,commit_conv,kc) != KV_SLAB_OK) goto done;
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
        if (projection_roots[2]) {
            if (!convolve_root(&vt,&conv->v_conv,projection_roots[2],tokens,commit_conv,&v_conv_root)) goto done;
        } else
#endif
        if (short_conv_forward(&vt,&conv->v_conv,v,tokens,commit_conv,vc) != KV_SLAB_OK) goto done;
    } else {
        if (dynamic_short_conv_forward(&kt,&conv->k_dyn_static,&conv->k_dyn_proj,c->kv_heads,k,in[1],tokens,commit_conv,kc) != KV_SLAB_OK ||
            dynamic_short_conv_forward(&vt,&conv->v_dyn_static,&conv->v_dyn_proj,c->kv_heads,v,in[2],tokens,commit_conv,vc) != KV_SLAB_OK) goto done;
    }
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE)
    if (resident_segment) {
        for (size_t t=0;t<tokens;++t) q_tau[t]=1.0f;
        if (!conv->is_sliding && !native_log_scale(q_tau,pos,tokens,1,1,c->log_alpha,c->log_floor,q_tau)) goto done;
        const float *q_input = in[0];
#ifdef NATIVE_MLX_LINEAR
        if (lamq_packed_linear_gpu_accepts_array(gpu,p+3,LAMQ_FALLBACK_LINEAR_O)) {
            const lamq_mlx_array *q_root=projection_roots[0], *gate_root=projection_roots[4];
            if (!native_mlx_attention_segment_convolved(q,s->q_scale.data,q_tau,kc,vc,prefix_k,prefix_v,old,
                rel,s->rel_proj.data,q_input,s->sink_w.data,gate,pos,tokens,c->heads,
                c->kv_heads,c->head_dim,c->d_rel,c->rel_extent,c->hidden,
                position0-(int32_t)old,c->window,c->qk_clip,c->eps,NULL,device_kv,resident_dst,
                q_root,gate_root,k_conv_root,v_conv_root)) goto done;
            lamq_mlx_array *output_root=NULL;
            if ((tokens == 1 && cohort_project(root_stage,gpu,p+3,LAMQ_FALLBACK_LINEAR_O,
                    resident_attn,out,&output_root)) ||
                lamq_packed_linear_gpu_forward_array(gpu,p+3,LAMQ_FALLBACK_LINEAR_O,resident_attn,tokens,out))
                goto projection_done;
            if (!NATIVE_MLX_STAGE(MLX_ATTENTION_READBACK, !lamq_mlx_array_copy_to_host(resident_attn,attn,tokens*qwidth*sizeof(float)))) goto done;
            goto output_projection;
        }
#endif
        if (!native_mlx_attention_segment_cached(q,s->q_scale.data,q_tau,kc,vc,prefix_k,prefix_v,old,
            rel,s->rel_proj.data,q_input,s->sink_w.data,gate,pos,tokens,c->heads,
            c->kv_heads,c->head_dim,c->d_rel,c->rel_extent,c->hidden,
            position0-(int32_t)old,c->window,c->qk_clip,c->eps,attn,device_kv)) goto done;
        goto output_projection;
    }
#endif
    if (!native_l2_clip(kc,tokens*c->kv_heads,c->head_dim,c->qk_clip,kc) ||
        !native_rms_norm(vc,tokens*c->kv_heads,c->head_dim,NULL,c->eps,vc)) goto done;
    append_heads(all_k,prefix_k,kc,old,tokens,c->kv_heads,c->head_dim);
    append_heads(all_v,prefix_v,vc,old,tokens,c->kv_heads,c->head_dim);
    for (size_t r = 0; r < tokens*c->heads; ++r) {
        if (compact_bias) {
            float *row = bias + r*bias_extent;
            memset(row, 0, bias_extent*sizeof(float));
            for (size_t d = 0; d < c->d_rel; ++d) {
                const float *weight = s->rel_proj.data + d*c->rel_extent;
                float value = rel[r*c->d_rel+d];
                for (size_t j = 0; j < bias_extent; ++j)
                    row[j] += value * weight[j];
            }
        } else {
            for (size_t j = 0; j < bias_extent; ++j) {
                float sum = 0;
                for (size_t d = 0; d < c->d_rel; ++d)
                    sum += rel[r*c->d_rel+d] * s->rel_proj.data[d*c->rel_extent+j];
                bias[r*bias_extent+j] = sum;
            }
        }
        float sum = 0;
        for (size_t d = 0; d < c->hidden; ++d)
            sum += in[0][(r/c->heads)*c->hidden+d] * s->sink_w.data[(r%c->heads)*c->hidden+d];
        sink[r] = sum;
    }
    if (!native_gqa_attention(q,all_k,all_v,bias,sink,pos,tokens,c->heads,total,
        c->kv_heads,total,c->head_dim,bias_extent,position0-(int32_t)old,c->window,attn)) goto done;
    for (size_t i = 0; i < tokens*qwidth; ++i) attn[i] /= 1.0f + expf(-gate[i]);
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE)
output_projection:
#endif
    if (!project(gpu, p, 3,attn,tokens,out)) goto done;
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
projection_done:
#endif
    if (commit_conv) {
        conv_history_free(kh); *kh = kt; kt = (conv_history){0};
        conv_history_free(vh); *vh = vt; vt = (conv_history){0};
    }
    append_heads(new_k,NULL,kc,0,tokens,c->kv_heads,c->head_dim);
    append_heads(new_v,NULL,vc,0,tokens,c->kv_heads,c->head_dim);
    memcpy(output,out,tokens*c->hidden*sizeof(float));
    ok = 1;
done:
#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
    lamq_mlx_array_destroy(resident_attn);
    lamq_mlx_array_destroy(k_conv_root);
    lamq_mlx_array_destroy(v_conv_root);
    for (size_t i=0; i<5; ++i) lamq_mlx_array_destroy(projection_roots[i]);
#endif
    conv_history_free(&kt); conv_history_free(&vt);
    for (size_t i = 0; i < 3; ++i) free(prepared[i]);
    free(q); free(k); free(v); free(kc); free(vc); free(all_k); free(all_v);
    free(rel); free(bias); free(sink); free(attn); free(gate); free(out); free(pos); free(q_tau);
    return ok;
}

int native_attention_forward(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const message_gate_state *gates,
    const float *const hidden[3], const float *const messages[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output) {
    return attention_forward(c, linears, s, conv, gates, hidden, messages, 0,
        tokens, position0, prefix_k, prefix_v, old, kh, vh, commit_conv,
        new_k, new_v, output, NULL, NULL, NULL, (native_model_root_stage){0});
}

int native_attention_forward_normalized(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output) {
    return attention_forward(c, linears, s, conv, NULL, qkv, NULL, 1,
        tokens, position0, prefix_k, prefix_v, old, kh, vh, commit_conv,
        new_k, new_v, output, NULL, NULL, NULL, (native_model_root_stage){0});
}

#ifdef NATIVE_MLX_LINEAR
int native_attention_forward_normalized_gpu(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu) {
    return attention_forward(c, linears, s, conv, NULL, qkv, NULL, 1,
        tokens, position0, prefix_k, prefix_v, old, kh, vh, commit_conv,
        new_k, new_v, output, gpu, NULL, NULL, (native_model_root_stage){0});
}
#endif

#ifdef NATIVE_MLX_ATTENTION
int native_attention_forward_normalized_cached(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu, struct native_mlx_device_kv *device_kv) {
    return attention_forward(c,linears,s,conv,NULL,qkv,NULL,1,tokens,position0,
        prefix_k,prefix_v,old,kh,vh,commit_conv,new_k,new_v,output,gpu,device_kv,NULL,
        (native_model_root_stage){0});
}
#endif

#if defined(NATIVE_MLX_ATTENTION) && !defined(NATIVE_RMS_PAIRWISE) && defined(NATIVE_MLX_LINEAR)
int native_attention_forward_input_rms_cached(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const decoder_norms *norms, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu, struct native_mlx_device_kv *device_kv) {
    if (!norms || !conv || norms->is_sliding != conv->is_sliding) return 0;
    return attention_forward(c,linears,s,conv,NULL,qkv,NULL,0,tokens,position0,
        prefix_k,prefix_v,old,kh,vh,commit_conv,new_k,new_v,output,gpu,device_kv,norms,
        (native_model_root_stage){0});
}

int native_attention_forward_cohort_cached(const native_attention_config *c,
    const decoder_linears *linears, const attention_steering *s,
    const initialized_conv_layer *conv, const decoder_norms *norms, const float *const qkv[3],
    size_t tokens, int32_t position0,
    const float *prefix_k, const float *prefix_v, size_t old,
    conv_history *kh, conv_history *vh, int commit_conv,
    float *new_k, float *new_v, float *output,
    const struct lamq_packed_linear_gpu *gpu, struct native_mlx_device_kv *device_kv,
    native_model_root_stage root_stage) {
    if (norms && (!conv || norms->is_sliding != conv->is_sliding)) return 0;
    return attention_forward(c,linears,s,conv,NULL,qkv,NULL,!norms,tokens,position0,
        prefix_k,prefix_v,old,kh,vh,commit_conv,new_k,new_v,output,gpu,device_kv,norms,root_stage);
}
#endif
