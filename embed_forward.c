#include "embed_forward.h"
#include "head_embed_cpu_opt.h"
#include "tensor_numeric.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float half_value(const uint16_t *p) {
    float value;
    tensor_f16_to_f32(p, &value, 1);
    return value;
}

static uint32_t word(const unsigned char *p, int big) {
    if (big) return (uint32_t)p[3] | (uint32_t)p[2]<<8 | (uint32_t)p[1]<<16 | (uint32_t)p[0]<<24;
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static unsigned bits(const uint32_t *row, size_t words, size_t bit, unsigned width) {
    size_t wi = bit / 32;
    unsigned off = bit % 32;
    uint32_t v = row[wi] >> off;
    if (off + width > 32 && wi + 1 < words)
        v |= row[wi + 1] << (32 - off);
    return v & ((1u << width) - 1);
}

static int fast_row(const embed_init *s, size_t bi, size_t r, float *out, int optimized) {
    const uint32_t *d = s->fast_b_dims + bi * 6;
    size_t fid = d[0], k = d[1], wpr = d[2], co = d[3], so = d[4], lo = d[5];
    int lm = fid == 10 || fid == 11;
    if ((!lm && (fid < 3 || fid > 6)) || k != (lm ? (fid == 10 ? 6u : 8u) : fid - 2) ||
        wpr < 2304 * k / 32 || co > s->fast_codes_count ||
        r >= (s->fast_codes_count - co) / wpr || so >= s->fast_scales_count ||
        r >= s->fast_scales_count - so ||
        (lm && (lo > s->fast_levels_count || (1u << k) > s->fast_levels_count - lo))) return 0;
    float scale = half_value(s->fast_scales + so + r);
    const uint32_t *row = s->fast_codes + co + r * wpr;
    const uint16_t *table = lm ? s->fast_levels + lo : s->fast_rtr_luts + (fid - 3) * 4096;
    if (optimized && lm) {
        float levels[256];
        tensor_f16_to_f32(table, levels, 1u << k);
        for (size_t j = 0; j < 2304; ++j)
            out[j] = levels[bits(row, wpr, j*k, (unsigned)k)] * scale;
        return 1;
    }
    for (size_t j = 0; j < 2304; ++j) {
        unsigned index = bits(row, wpr, (lm ? j : 2303 - j) * k, lm ? (unsigned)k : 12);
        out[j] = half_value(table + index) * scale;
    }
    return 1;
}

static int slow_row(const embed_init *s, size_t bi, size_t r, float *out, uint32_t *scratch) {
    const embed_bucket *b = s->buckets + bi;
    const tensor *c = b->codes;
    size_t n = s->hidden_size, rows = b->hi - b->lo, k = b->k;
    if (!c || !c->data || c->fortran_order || !b->scales.data || r >= b->scales.count ||
        !b->signs.data || b->signs.count != n) return 0;
    float scale = b->scales.data[r];
    if (!strncmp(b->format, "lm", 2)) {
        if ((k != 6 && k != 8) || strcmp(c->dtype+1, "u1") || !b->levels.data ||
            b->levels.rank != 1 || b->levels.count < (1u << k) ||
            (k == 6 && (n % 4 || c->rank != 1))) return 0;
        size_t stride = n * k / 8;
        if (rows > SIZE_MAX / stride || c->bytes != rows * stride) return 0;
        const unsigned char *raw = c->data + r * stride;
        for (size_t j = 0; j < n; ++j) {
            size_t bit = j * k, byte = bit / 8;
            unsigned off = bit % 8, value = raw[byte] >> off;
            if (off + k > 8) value |= (unsigned)raw[byte+1] << (8-off);
            out[j] = b->levels.data[value & ((1u << k)-1)] * scale;
        }
    } else {
        if (k < 1 || k > 4 || n * k % 32 || strcmp(c->dtype+1, "u4") ||
            c->rank != 2 || c->shape[0] != rows || !b->lut.data ||
            b->lut.rank != 1 || b->lut.count < 4096) return 0;
        size_t wpr = n * k / 32, stride = c->shape[1];
        if (stride < wpr || rows > SIZE_MAX / 4 / stride || c->bytes != rows * stride * 4) return 0;
        for (size_t i = 0; i < wpr; ++i) scratch[i] = word(c->data + (r * stride + i) * 4, c->dtype[0] == '>');
        for (size_t j = 0; j < n; ++j)
            out[j] = b->lut.data[bits(scratch, wpr, (n-1-j)*k, 12)] * scale;
    }
    return 1;
}

static int prime(size_t q) {
    if (q < 2) return 0;
    for (size_t d = 2; d <= q / d; ++d) if (q % d == 0) return 0;
    return 1;
}

/* A^T @ row @ B, with A Sylvester and B Paley (or identity for powers of two). */
static void inverse_rht(float *row, float *scratch, const signed char *chi,
                        size_t a, size_t p, const float *signs, int optimized) {
    for (size_t step = 1; step < a; step *= 2)
        for (size_t i = 0; i < a; i += step * 2)
            for (size_t j = 0; j < step * p; ++j) {
                size_t x = i*p+j, y = x+step*p;
                float u = row[x], v = row[y];
                row[x] = u+v; row[y] = u-v;
            }
    if (p > 1) {
        size_t q = p-1;
        for (size_t i = 0; i < a; ++i) {
            float *r = row+i*p;
            float first = r[0];
            for (size_t j = 1; j < p; ++j) first -= r[j];
            scratch[0] = first;
            for (size_t j = 1; j < p; ++j) {
                float sum = r[0] + r[j];
                if (optimized) {
                    const signed char *weights = chi+j+q;
                    for (size_t k = 1; k < j; ++k) sum += r[k]*weights[-(ptrdiff_t)k];
                    for (size_t k = j+1; k < p; ++k) sum += r[k]*weights[-(ptrdiff_t)k];
                } else {
                    for (size_t k = 1; k < p; ++k)
                        if (k != j) sum += r[k] * chi[(j+q-k)%q];
                }
                scratch[j] = sum;
            }
            memcpy(r, scratch, p*sizeof(float));
        }
    }
    float inv = 1.0f / sqrtf((float)(a*p));
    for (size_t j = 0; j < a*p; ++j) row[j] *= signs[j]*inv;
}

int embed_forward(const embed_init *s, const int32_t *ids, size_t tokens, float *output) {
    if (!s || !s->hidden_size || !s->vocab_size || !s->bucket_count || !s->inv_order ||
        !s->norm.data || s->norm.count != s->hidden_size || !isfinite(s->eps) || s->eps <= 0 ||
        s->hidden_size > SIZE_MAX / 8 || tokens > SIZE_MAX / sizeof(float) / s->hidden_size ||
        (tokens && (!ids || !output))) return 0;
    if (!tokens) return 1;
    size_t n = s->hidden_size, a = 1, p = n;
    while (p % 2 == 0) { a *= 2; p /= 2; }
    if (p != 1) {
        while ((p-1)%4 != 3 || !prime(p-1)) {
            if (a == 1) return 0;
            a /= 2; p *= 2;
        }
    }
    if (s->fast && (n != 2304 || !s->fast_b_hi || !s->fast_b_dims || !s->fast_codes ||
        !s->fast_scales || !s->fast_levels || !s->fast_rtr_luts || !s->fast_signs_all)) return 0;
    if (!s->fast && !s->buckets) return 0;
    float *scratch = malloc(p*sizeof(float));
    uint32_t *words = s->fast ? NULL : malloc(n*sizeof(uint32_t));
    int optimized = head_embed_cpu_opt();
    signed char *chi = malloc(optimized ? 2*p : p);
    if (!scratch || !chi || (!s->fast && !words)) goto fail;
    if (p > 1) {
        paley_cycle(chi, p-1, optimized);
    }
    for (size_t t = 0; t < tokens; ++t) {
        if (ids[t] < 0 || (size_t)ids[t] >= s->vocab_size) goto fail;
        size_t pos = s->inv_order[ids[t]], bi = 0, lo = 0;
        if (pos >= s->vocab_size) goto fail;
        for (; bi < s->bucket_count; ++bi) {
            size_t hi = s->fast ? s->fast_b_hi[bi] : s->buckets[bi].hi;
            if (pos < hi) break;
            lo = hi;
        }
        if (bi == s->bucket_count || pos < lo) goto fail;
        float *row = output+t*n;
        if (!(s->fast ? fast_row(s,bi,pos-lo,row,optimized) : slow_row(s,bi,pos-lo,row,words))) goto fail;
        const float *signs = s->fast ? s->fast_signs_all+bi*n : s->buckets[bi].signs.data;
        inverse_rht(row,scratch,chi,a,p,signs,optimized);
        float sum = 0;
        for (size_t j = 0; j < n; ++j) sum += row[j]*row[j];
        float inv = 1.0f/sqrtf(sum/(float)n+(float)s->eps);
        for (size_t j = 0; j < n; ++j) row[j] = row[j]*inv*s->norm.data[j];
    }
    free(scratch); free(words); free(chi); return 1;
fail:
    free(scratch); free(words); free(chi); return 0;
}
