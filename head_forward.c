#include "head_forward.h"
#include "head_embed_cpu_opt.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int prime(size_t q) {
    if (q < 2) return 0;
    for (size_t d = 2; d <= q/d; ++d) if (q % d == 0) return 0;
    return 1;
}

/* Forward counterpart of embed_forward's inverse RHT: A @ (x*signs) @ B^T. */
static void rotate(const float *in, const float *signs, float *out, float *scratch,
                   const signed char *chi, size_t a, size_t p, int optimized) {
    for (size_t j = 0; j < a*p; ++j) out[j] = in[j]*signs[j];
    for (size_t step = 1; step < a; step *= 2)
        for (size_t i = 0; i < a; i += 2*step)
            for (size_t j = 0; j < step*p; ++j) {
                size_t x = i*p+j, y = x+step*p;
                float u = out[x], v = out[y];
                out[x] = u+v; out[y] = u-v;
            }
    if (p > 1) {
        size_t q = p-1;
        for (size_t i = 0; i < a; ++i) {
            float *r = out+i*p;
            float first = r[0];
            for (size_t j = 1; j < p; ++j) first += r[j];
            scratch[0] = first;
            for (size_t j = 1; j < p; ++j) {
                float sum = -r[0]+r[j];
                if (optimized) {
                    const signed char *weights = chi+q-j;
                    for (size_t k = 1; k < j; ++k) sum += r[k]*weights[k];
                    for (size_t k = j+1; k < p; ++k) sum += r[k]*weights[k];
                } else {
                    for (size_t k = 1; k < p; ++k)
                        if (k != j) sum += r[k]*chi[(k+q-j)%q];
                }
                scratch[j] = sum;
            }
            memcpy(r, scratch, p*sizeof(float));
        }
    }
    float inv = 1.0f/sqrtf((float)(a*p));
    for (size_t j = 0; j < a*p; ++j) out[j] *= inv;
}

static int little(const head_raw_tensor *t) {
    const uint16_t one = 1;
    return t->dtype[0] == '<' || (t->dtype[0] == '=' && *(const unsigned char *)&one);
}

static int raw_floats(initialized_tensor *out, const head_raw_tensor *t, size_t count) {
    size_t width = !strcmp(t->dtype+1,"f2") ? 2 : !strcmp(t->dtype+1,"f4") ? 4 : 0;
    if (!width || (t->dtype[0] != '<' && t->dtype[0] != '>' && t->dtype[0] != '=') ||
        count > SIZE_MAX/width || t->bytes != count*width || !t->data ||
        t->rank != 1 || t->shape[0] != count) return 0;
    return tensor_init_f32(out,t->data,t->bytes,width == 2 ? TENSOR_INIT_F16 : TENSOR_INIT_F32,little(t)) == 0;
}

/* Read little-bit-order fields from the serialized row, including RTR's zero
 * extension. Big-endian u32 codes reverse each word's byte order only. */
static unsigned field(const unsigned char *row, size_t stride, size_t bit,
                      unsigned width, int swap_words) {
    size_t byte = bit/8;
    unsigned off = bit%8, value = 0;
    for (unsigned i = 0; i < (off+width+7)/8 && byte+i < stride; ++i) {
        size_t pos = byte+i;
        if (swap_words) pos ^= 3;
        value |= (unsigned)row[pos] << (8*i);
    }
    return (value >> off) & ((1u << width)-1);
}

static int evaluate(const initialized_head *h, const float *in, size_t tokens,
                    float *out, int32_t *ids, int ordered) {
    if (!h || !h->hidden_size || !h->vocabulary || !h->count || !h->buckets ||
        !h->order || !h->inverse || h->vocabulary > INT32_MAX ||
        !isfinite((float)h->cap) || h->hidden_size > SIZE_MAX/8 ||
        tokens > SIZE_MAX/sizeof(float)/h->hidden_size ||
        tokens > SIZE_MAX/sizeof(float)/h->vocabulary ||
        (tokens && (!in || (!out && !ids)))) return 0;
    if (!tokens) return 1;
    /* A mixed head may start with LM8. Reject it before doing any CPU work
     * if a later bucket requires the periodic Metal decoder. */
    for (size_t i=0;i<h->count;++i) {
        double k=h->buckets[i].k;
        if (!(k>=1 && k<=8) || k!=(size_t)k) return 0;
    }
    size_t n = h->hidden_size, a = 1, p = n;
    while (p%2 == 0) { a *= 2; p /= 2; }
    if (p != 1) {
        while ((p-1)%4 != 3 || !prime(p-1)) {
            if (a == 1) return 0;
            a /= 2; p *= 2;
        }
    }
    for (size_t i = 0; i < h->vocabulary; ++i)
        if (h->order[i] < 0 || (size_t)h->order[i] >= h->vocabulary ||
            h->inverse[h->order[i]] != (int32_t)i) return 0;
    size_t best_count = ids ? tokens : 0;
    if (n > SIZE_MAX/sizeof(float) - p ||
        best_count > SIZE_MAX/sizeof(float) - n - p) return 0;
    float *rot = malloc((n+p+best_count)*sizeof(float));
    float *scratch = rot ? rot+n : NULL;
    float *best = rot && ids ? scratch+p : NULL;
    int optimized = head_embed_cpu_opt();
    signed char *chi = malloc(optimized ? 2*p : p);
    initialized_tensor scales = {0}, lut = {0};
    int ok = 0;
    if (!rot || !scratch || !chi || (ids && !best)) goto done;
    if (p > 1) {
        paley_cycle(chi, p-1, optimized);
    }
    size_t offset = 0;
    for (size_t bi = 0; bi < h->count; ++bi) {
        const head_bucket *b = h->buckets+bi;
        size_t k = (size_t)b->k;
        int lm = (k == 6 && !strcmp(b->format,"lm6")) || (k == 8 && !strcmp(b->format,"lm8"));
        int rtr = k >= 1 && k <= 4 && !strncmp(b->format,"rtr",3) &&
                  b->format[3] == '0'+(int)k && !b->format[4];
        if ((!lm && !rtr) || !b->rows || b->offset != offset ||
            b->rows > h->vocabulary-offset || !b->signs.data || b->signs.count != n ||
            n*k%(lm ? 8 : 32) || !b->codes.data) goto done;
        size_t stride = n*k/8;
        if (b->rows > SIZE_MAX/stride || b->codes.bytes != b->rows*stride ||
            !raw_floats(&scales,&b->scales,b->rows)) goto done;
        const float *table;
        if (lm) {
            if (strcmp(b->codes.dtype+1,"u1") ||
                !((b->codes.rank==1 && b->codes.shape[0]==b->codes.bytes) ||
                  (b->codes.rank==2 && b->codes.shape[0]==b->rows && b->codes.shape[1]==stride)) ||
                !b->levels.data ||
                b->levels.count != ((size_t)1<<k)) goto done;
            table = b->levels.data;
        } else {
            if (b->g != 1 || b->K != 4096 || b->hash_mult || strcmp(b->codes.dtype+1,"u4") ||
                (b->codes.dtype[0] != '<' && b->codes.dtype[0] != '>' && b->codes.dtype[0] != '=') ||
                b->codes.rank != 2 || b->codes.shape[0] != b->rows ||
                b->codes.shape[1] != stride/4 || !raw_floats(&lut,&b->lut,4096)) goto done;
            table = lut.data;
        }
        int swap = rtr && !little(&b->codes);
        for (size_t t = 0; t < tokens; ++t) {
            rotate(in+t*n,b->signs.data,rot,scratch,chi,a,p,optimized);
            for (size_t r = 0; r < b->rows; ++r) {
                const unsigned char *row = b->codes.data+r*stride;
                float sum = 0;
                for (size_t j = 0; j < n; ++j) {
                    unsigned idx = field(row,stride,(lm ? j : n-1-j)*k,lm ? (unsigned)k : 12,swap);
                    sum += rot[j]*table[idx];
                }
                sum *= scales.data[r];
                size_t pos = offset+r;
                if (ids && (!pos || sum > best[t])) {
                    best[t] = sum;
                    ids[t] = h->order[pos];
                }
                if (out) {
                    float cap = (float)h->cap;
                    out[t*h->vocabulary+(ordered ? pos : (size_t)h->order[pos])] =
                        !ordered && cap > 0 ? cap*tanhf(sum/cap) : sum;
                }
            }
        }
        offset += b->rows;
        tensor_init_free(&scales); tensor_init_free(&lut);
    }
    ok = offset == h->vocabulary;
done:
    tensor_init_free(&scales); tensor_init_free(&lut);
    free(rot); free(chi);
    return ok;
}

int head_forward(const initialized_head *h, const float *in, size_t tokens, float *out) {
    return evaluate(h,in,tokens,out,NULL,0);
}
int head_ordered_logits(const initialized_head *h, const float *in, size_t tokens, float *out) {
    return evaluate(h,in,tokens,out,NULL,1);
}
int head_argmax(const initialized_head *h, const float *in, size_t tokens, int32_t *ids) {
    return evaluate(h,in,tokens,NULL,ids,1);
}
