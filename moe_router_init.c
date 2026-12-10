#include "moe_router_init.h"
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef NATIVE_MLX_ROUTER
#include "runtime_mlx/native_metal_bridge/bridge.h"
#endif

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "binary32 required");

/* Round to nearest-even. NaNs retain sign and high payload and are quieted;
 * device-specific NaN payloads are not asserted to match MLX. */
static uint16_t router_half(const float *f) {
    uint32_t x;
    memcpy(&x, f, sizeof(x));
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    uint32_t e = (x >> 23) & 255u, m = x & 0x7fffffu;
    if (e == 255) return (uint16_t)(sign | 0x7c00u | (m ? (m >> 13) | 0x200u : 0));
    if (e > 142) return (uint16_t)(sign | 0x7c00u);
    if (e < 102) return sign;
    if (e <= 112) {
        unsigned shift = 126u - e;
        uint32_t sig = m | 0x800000u, q = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1), mid = 1u << (shift - 1);
        q += rem > mid || (rem == mid && (q & 1));
        return (uint16_t)(sign | q);
    }
    uint32_t q = ((e - 112) << 10) | (m >> 13), rem = m & 0x1fffu;
    q += rem > 0x1000u || (rem == 0x1000u && (q & 1));
    return (uint16_t)(sign | q);
}

void fast_router_init_free(fast_router_init *dst) {
    if (!dst) return;
    free(dst->data);
    *dst = (fast_router_init){0};
}

int fast_router_init_load(fast_router_init *dst, const moe_router_init *src) {
    if (!dst || !src || !src->experts || !src->hidden_size ||
        src->experts > SIZE_MAX / src->hidden_size) return 0;
    size_t count = src->experts * src->hidden_size;
    const initialized_tensor *w = &src->router_w;
    if (count > SIZE_MAX / sizeof(uint16_t) || count > SIZE_MAX / sizeof(float) ||
        w->rank != 2 || w->shape[0] != src->experts ||
        w->shape[1] != src->hidden_size || w->count != count || !w->data) return 0;
    fast_router_init tmp = {src->layer, src->experts, src->hidden_size, NULL};
    tmp.data = malloc(count * sizeof(*tmp.data));
    if (!tmp.data) return 0;
    for (size_t i = 0; i < count; ++i) tmp.data[i] = router_half(&w->data[i]);
    fast_router_init_free(dst);
    *dst = tmp;
    return 1;
}

void moe_router_init_free(moe_router_init *m) {
    if (!m) return;
#ifdef NATIVE_MLX_ROUTER
    lamq_mlx_array_destroy(m->gpu_weight);
#endif
    tensor_init_free(&m->router_w); tensor_init_free(&m->router_bias);
    tensor_init_free(&m->mlp_in_q); tensor_init_free(&m->post_attn_ln);
    tensor_init_free(&m->gu_signs_in); tensor_init_free(&m->dn_signs_in);
    *m=(moe_router_init){0};
}

static int convert(initialized_tensor *dst, const tensor *t, size_t rank,
                   size_t dim0, size_t dim1) {
    if (!t || t->rank!=rank || t->shape[0]!=dim0 ||
        (rank==2 && t->shape[1]!=dim1) || t->fortran_order ||
        (t->bytes && !t->data)) return 0;
    tensor_init_dtype dtype;
    const uint16_t host_one=1;
    int host_little=*(const unsigned char *)&host_one;
    int little=1;
    if (!strcmp(t->dtype,"BF16")) dtype=TENSOR_INIT_BF16;
    else if (!strcmp(t->dtype,"F16")) dtype=TENSOR_INIT_F16;
    else if (!strcmp(t->dtype,"F32")) dtype=TENSOR_INIT_F32;
    else if (strchr("<>=",t->dtype[0]) && !strcmp(t->dtype+1,"f2")) {
        dtype=TENSOR_INIT_F16; little=t->dtype[0]=='=' ? host_little : t->dtype[0]=='<';
    } else if (strchr("<>=",t->dtype[0]) && !strcmp(t->dtype+1,"f4")) {
        dtype=TENSOR_INIT_F32; little=t->dtype[0]=='=' ? host_little : t->dtype[0]=='<';
    } else if (!strcmp(t->dtype,"|i1") || !strcmp(t->dtype,"I8")) dtype=TENSOR_INIT_I8;
    else if (!strcmp(t->dtype,"|u1") || !strcmp(t->dtype,"U8")) dtype=TENSOR_INIT_U8;
    else return 0;
    return tensor_init_f32_shaped(dst,t->data,t->bytes,dtype,little,rank,t->shape)==0;
}

static const tensor *steer(const checkpoint_part *p, size_t layer, const char *suffix) {
    char name[160];
    int n=snprintf(name,sizeof(name),"model.layers.%zu.%s",layer,suffix);
    if (n<0 || (size_t)n>=sizeof(name)) return NULL;
    return tensor_store_find(&p->weights,name);
}

int moe_router_init_load(moe_router_init *dst, const checkpoint_part *steering,
                         const checkpoint_part *layer_packed, size_t layer,
                         size_t hidden, size_t intermediate, size_t experts,
                         size_t top_k, double route_scale) {
    moe_router_init m={0};
    if (!dst || !steering || !layer_packed || !hidden || !intermediate ||
        !experts || !top_k || top_k>experts || !isfinite(route_scale)) return 0;
    json_object *layer_id;
    if (!json_object_is_type(layer_packed->metadata,json_type_object) ||
        !json_object_object_get_ex(layer_packed->metadata,"layer",&layer_id) ||
        !json_object_is_type(layer_id,json_type_int) ||
        json_object_get_int64(layer_id)<0 ||
        (uint64_t)json_object_get_int64(layer_id)!=(uint64_t)layer) return 0;
    m.layer=layer; m.hidden_size=hidden; m.intermediate_size=intermediate;
    m.experts=experts; m.top_k=top_k; m.route_scale=route_scale;
    if (!convert(&m.router_w,steer(steering,layer,"mlp.gate.weight"),2,experts,hidden) ||
        !convert(&m.router_bias,steer(steering,layer,"mlp.gate.e_score_correction_bias"),1,experts,0) ||
        !convert(&m.mlp_in_q,steer(steering,layer,"mlp_input.query"),1,hidden,0) ||
        !convert(&m.post_attn_ln,steer(steering,layer,"post_attention_layernorm.weight"),1,hidden,0) ||
        !convert(&m.gu_signs_in,tensor_store_find(&layer_packed->weights,"gu_signs_in"),1,hidden,0) ||
        !convert(&m.dn_signs_in,tensor_store_find(&layer_packed->weights,"dn_signs_in"),1,intermediate,0)) {
        moe_router_init_free(&m); return 0;
    }
#ifdef NATIVE_MLX_ROUTER
    if (hidden <= INT32_MAX && experts <= INT32_MAX) {
        int32_t dims[] = {(int32_t)experts, (int32_t)hidden};
        int32_t axes[] = {1, 0};
        lamq_mlx_array *weight = NULL;
        if (!lamq_mlx_array_from_host(m.router_w.data,
                m.router_w.count * sizeof(float),
                (lamq_mlx_shape){dims, 2, LAMQ_F32}, &weight))
            lamq_mlx_array_transpose(weight, axes, 2, LAMQ_MLX_GPU,
                                     &m.gpu_weight);
        lamq_mlx_array_destroy(weight);
    }
#endif
    moe_router_init_free(dst); *dst=m; return 1;
}
