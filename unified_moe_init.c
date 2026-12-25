#include "unified_moe_init.h"
#include "tensor_numeric.h"
#include <stdlib.h>
#include <string.h>

void unified_moe_free(unified_moe_layout *d) {
    if (!d) return;
    free(d->codes); free(d->scales); free(d->expert_fid); free(d->kernel_fid);
    free(d->code_offset); free(d->scale_offset);
    free(d->nv_scales); free(d->nv_scale_offset); free(d->nv_outer);
    *d = (unified_moe_layout){0};
}

static int mul(size_t a, size_t b, size_t *r) {
    if (b && a > SIZE_MAX / b) return 0;
    *r = a * b;
    return 1;
}

static int native_dtype(const tensor *t, const char *type) {
    const uint16_t one = 1;
    char host = *(const unsigned char *)&one ? '<' : '>';
    return t && !t->fortran_order && t->data &&
           (t->dtype[0] == host || t->dtype[0] == '=') &&
           strcmp(t->dtype + 1, type) == 0;
}

static int byte_dtype(const tensor *t) {
    return t && t->data && !t->fortran_order &&
           (t->dtype[0] == '|' || t->dtype[0] == '=' ||
            t->dtype[0] == '<' || t->dtype[0] == '>') &&
           (!strcmp(t->dtype + 1, "u1") || !strcmp(t->dtype + 1, "i1"));
}

int unified_moe_init(unified_moe_layout *dst, const expert_side *s,
                     size_t m, size_t n) {
    unified_moe_layout v = {0};
    size_t cb[INKLING_EXPERT_COUNT] = {0}, sb[INKLING_EXPERT_COUNT] = {0};
    size_t wpr[INKLING_EXPERT_COUNT] = {0}, locs[INKLING_EXPERT_COUNT] = {0};
    size_t cc = 0, sc = 0, pairs, rows;
    size_t nv_count = 0;
    const expert_slab *nv;
    if (!dst || !s || s->experts != 128 || !s->groups || !m || !n ||
        m % s->groups || !s->fid || !s->loc ||
        (s->groups > 1 && (!s->has_row_groups || !s->row_groups)) ||
        !mul(128, s->groups, &pairs) ||
        pairs > SIZE_MAX / sizeof(uint32_t)) return 0;
    nv = &s->slabs[7];
    rows = m / s->groups;
    for (size_t f = 0; f < INKLING_EXPERT_COUNT; ++f) {
        if (f == INKLING_NVFP4) continue;
        const expert_slab *b = &s->slabs[f];
        const tensor *c = b->codes, *t = b->scales;
        if (!c) { if (t || b->outer) return 0; continue; }
        size_t count, bytes, scale_count;
        if (!native_dtype(c, "u4") || !native_dtype(t, "f2") ||
            c->rank != 3 || t->rank != 2 || !c->shape[0] ||
            c->shape[0] != b->locations || c->shape[1] != rows ||
            !c->shape[2] || (f>=8 && c->shape[2]!=inkling_words_per_row(f,n)) ||
            t->shape[0] != c->shape[0] ||
            t->shape[1] != rows ||
            !mul(c->shape[0], rows, &scale_count) ||
            !mul(scale_count, c->shape[2], &count) ||
            !mul(count, 4, &bytes) || c->bytes != bytes ||
            !mul(scale_count, 2, &bytes) || t->bytes != bytes ||
            count > UINT32_MAX - cc || scale_count > UINT32_MAX - sc)
            return 0;
        cb[f] = cc; sb[f] = sc; wpr[f] = c->shape[2]; locs[f] = c->shape[0];
        cc += count; sc += scale_count; v.format_mask |= 1u << f;
    }
    if (nv->codes) {
        const tensor *c = nv->codes, *t = nv->scales, *o = nv->outer;
        size_t fullrows, codebytes, outerbytes;
        int half = native_dtype(o, "f2");
        if (n % 16 || !byte_dtype(c) || !byte_dtype(t) ||
            (!half && !native_dtype(o, "f4")) ||
            c->rank != 3 || t->rank != 3 || o->rank != 1 ||
            !c->shape[0] || c->shape[0] != nv->locations ||
            c->shape[1] != m || c->shape[2] != n/2 ||
            t->shape[0] != c->shape[0] || t->shape[1] != m ||
            t->shape[2] != n/16 || o->shape[0] != c->shape[0] ||
            !mul(c->shape[0], m, &fullrows) ||
            !mul(fullrows, n/2, &codebytes) || c->bytes != codebytes ||
            !mul(fullrows, n/16, &nv_count) || t->bytes != nv_count ||
            !mul(c->shape[0], half ? 2 : 4, &outerbytes) ||
            o->bytes != outerbytes || !mul(c->shape[0], s->groups, &locs[7]) ||
            codebytes/4 > UINT32_MAX - cc || sc > UINT32_MAX - 64 ||
            nv_count > UINT32_MAX - 64) return 0;
        /* UnifiedMoESide concatenates by ascending fid, placing the NV
         * codes and dummy 64-half scale span before periodic slabs. */
        cb[7] = cc; sb[7] = sc; wpr[7] = n/8;
        for (unsigned f=8;f<INKLING_EXPERT_COUNT;f++) {
            if (!locs[f]) continue;
            if (cb[f]<cb[7]) cb[7]=cb[f];
            if (sb[f]<sb[7]) sb[7]=sb[f];
            cb[f]+=codebytes/4;
            sb[f]+=64;
        }
        cc += codebytes/4; sc += 64; v.format_mask |= 1u << 7;
        v.has_nvfp4 = 1; v.nv_scale_count = nv_count + 64;
    } else if (nv->scales || nv->outer) return 0;
    if (!v.format_mask || cc > UINT32_MAX - 4 || sc > UINT32_MAX - 64)
        return 0;
    v.m_rows = m; v.n_cols = n; v.groups = s->groups;
    v.code_count = cc + 4; v.scale_count = sc + 64;
    if (v.code_count > SIZE_MAX / sizeof(uint32_t) ||
        v.scale_count > SIZE_MAX / sizeof(uint16_t)) return 0;
    v.codes = calloc(v.code_count, sizeof(uint32_t));
    v.scales = calloc(v.scale_count, sizeof(uint16_t));
    v.expert_fid = malloc(128 * sizeof(uint32_t));
    v.kernel_fid = malloc(pairs * sizeof(uint32_t));
    v.code_offset = malloc(pairs * sizeof(uint32_t));
    v.scale_offset = malloc(pairs * sizeof(uint32_t));
    if (v.has_nvfp4) {
        v.nv_scales = calloc(v.nv_scale_count, 1);
        v.nv_scale_offset = calloc(128, sizeof(uint32_t));
        v.nv_outer = calloc(128, sizeof(float));
    }
    if (!v.codes || !v.scales || !v.expert_fid || !v.kernel_fid ||
        !v.code_offset || !v.scale_offset ||
        (v.has_nvfp4 && (!v.nv_scales || !v.nv_scale_offset || !v.nv_outer))) goto fail;
    for (size_t f = 0; f < INKLING_EXPERT_COUNT; ++f) {
        if (f == INKLING_NVFP4) continue;
        const expert_slab *b = &s->slabs[f];
        if (!b->codes) continue;
        memcpy(v.codes + cb[f], b->codes->data, b->codes->bytes);
        memcpy(v.scales + sb[f], b->scales->data, b->scales->bytes);
    }
    if (v.has_nvfp4) {
        memcpy(v.codes + cb[7], nv->codes->data, nv->codes->bytes);
        memcpy(v.nv_scales, nv->scales->data, nv_count);
    }
    for (size_t e = 0; e < 128; ++e) {
        for (size_t g = 0; g < s->groups; ++g) {
            size_t i = e * s->groups + g;
            int32_t f = s->groups > 1 ? s->row_groups[2*i] : s->fid[e];
            int64_t loc = s->groups > 1 ? s->row_groups[2*i+1] : s->loc[e];
            if (f < 0 || f >= INKLING_EXPERT_COUNT || loc < 0 || (uint64_t)loc >= locs[f]) goto fail;
            v.kernel_fid[i] = (uint32_t)f;
            v.code_offset[i] = (uint32_t)(cb[f] + (size_t)loc * rows * wpr[f]);
            if (f == 7 && s->groups == 1) {
                v.scale_offset[i] = (uint32_t)sb[7];
                v.nv_scale_offset[e] = (uint32_t)((size_t)loc * m * (n/16));
                if (native_dtype(nv->outer, "f2")) {
                    uint16_t h;
                    memcpy(&h, nv->outer->data + (size_t)loc*2, 2);
                    tensor_f16_to_f32(&h, &v.nv_outer[e], 1);
                    /* Deterministic policy: retain sign and shifted payload,
                     * but quiet NaNs. NumPy conversion behavior varies by
                     * version/backend; inference only requires a NaN here. */
                    if ((h & 0x7c00u) == 0x7c00u && (h & 0x03ffu)) {
                        uint32_t bits;
                        memcpy(&bits, &v.nv_outer[e], 4);
                        bits |= 0x00400000u;
                        memcpy(&v.nv_outer[e], &bits, 4);
                    }
                } else {
                    memcpy(&v.nv_outer[e], nv->outer->data + (size_t)loc*4, 4);
                }
            } else {
                size_t delta = (size_t)loc * rows;
                if (delta > UINT32_MAX - sb[f]) goto fail;
                v.scale_offset[i] = (uint32_t)(sb[f] + delta);
            }
            if (!g) v.expert_fid[e] = (uint32_t)f;
        }
    }
    unified_moe_free(dst); *dst = v; return 1;
fail:
    unified_moe_free(&v); return 0;
}
