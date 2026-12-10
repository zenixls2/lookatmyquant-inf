#include "nvfp_init.h"
#include <stdlib.h>
#include <string.h>

static void slab_free(nvfp_slab *slab) {
    free(slab->codes);
    free(slab->scales);
    tensor_init_free(&slab->outer);
    *slab = (nvfp_slab){0};
}

void nvfp_slabs_free(nvfp_slabs *dst) {
    if (!dst) return;
    slab_free(&dst->gu);
    slab_free(&dst->dn);
}

static int product3(size_t a, size_t b, size_t c, size_t *out) {
    if ((a && b > SIZE_MAX / a) || (a * b && c > SIZE_MAX / (a * b)))
        return 0;
    *out = a * b * c;
    return 1;
}

/* NPZ byte integer conversion to uint8 preserves each byte even for int8. */
static int byte_array(const tensor *t, size_t e, size_t rows, size_t cols,
                      uint8_t **out, size_t *count) {
    size_t size;
    if (!t || t->rank != 3 || t->shape[0] != e || t->shape[1] != rows ||
        t->shape[2] != cols || !memchr(t->dtype, 0, sizeof(t->dtype)) ||
        (strcmp(t->dtype, "|u1") && strcmp(t->dtype, "|i1")) ||
        !product3(e, rows, cols, &size) || t->bytes != size ||
        (size && !t->data)) return 0;
    uint8_t *data = malloc(size);
    if (!data) return 0;
    if (!t->fortran_order) {
        memcpy(data, t->data, size);
    } else {
        /* Convert the serialized Fortran strides to NumPy C order. */
        for (size_t i = 0; i < e; ++i)
            for (size_t j = 0; j < rows; ++j)
                for (size_t k = 0; k < cols; ++k)
                    data[(i * rows + j) * cols + k] =
                        t->data[i + e * (j + rows * k)];
    }
    *out = data;
    *count = size;
    return 1;
}

static int outer_array(initialized_tensor *out, const tensor *t, size_t e) {
    if (!t || t->rank != 1 || t->shape[0] != e ||
        !memchr(t->dtype, 0, sizeof(t->dtype))) return 0;
    tensor_init_dtype dtype;
    size_t width;
    if (strlen(t->dtype) != 3 ||
        (t->dtype[0] != '<' && t->dtype[0] != '>' && t->dtype[0] != '='))
        return 0;
    if (!strcmp(t->dtype + 1, "f2")) {
        dtype = TENSOR_INIT_F16; width = 2;
    } else if (!strcmp(t->dtype + 1, "f4")) {
        dtype = TENSOR_INIT_F32; width = 4;
    } else return 0;
    if (e > SIZE_MAX / width || t->bytes != e * width ||
        (t->bytes && !t->data)) return 0;
    const uint16_t one = 1;
    int little = t->dtype[0] == '<' ||
        (t->dtype[0] == '=' && *(const unsigned char *)&one);
    return tensor_init_f32_shaped(out, t->data, t->bytes, dtype, little,
                                  1, t->shape) == 0;
}

static int init_side(nvfp_slab *slab, const checkpoint_part *layer,
                     const char *codes_name, const char *scales_name,
                     const char *outer_name, size_t rows, size_t columns,
                     size_t max_experts) {
    const tensor *codes = tensor_store_find(&layer->weights, codes_name);
    if (!codes) return 1;
    if (codes->rank != 3 || !codes->shape[0] || codes->shape[0] > max_experts)
        return 0;
    size_t e = codes->shape[0], bytes;
    uint8_t *code_bytes = NULL;
    if (!byte_array(codes, e, rows, columns / 2, &code_bytes, &bytes)) return 0;
    slab->codes = (uint32_t *)code_bytes;
    slab->code_count = bytes / 4;
    slab->code_shape[0] = e; slab->code_shape[1] = rows;
    slab->code_shape[2] = columns / 8;
    if (!byte_array(tensor_store_find(&layer->weights, scales_name), e, rows,
                    columns / 16, &slab->scales, &slab->scale_count) ||
        !outer_array(&slab->outer, tensor_store_find(&layer->weights, outer_name), e))
        return 0;
    slab->scale_shape[0] = e; slab->scale_shape[1] = rows;
    slab->scale_shape[2] = columns / 16;
    slab->present = 1;
    slab->experts = e; slab->rows = rows; slab->columns = columns;
    return 1;
}

int nvfp_slabs_init(nvfp_slabs *dst, const checkpoint_part *layer,
                    size_t hidden, size_t intermediate, size_t max_experts) {
    nvfp_slabs tmp = {0};
    if (!dst || !layer || !hidden || !intermediate || !max_experts ||
        hidden % 16 || intermediate % 16 || intermediate > SIZE_MAX / 2)
        return 0;
    if (!init_side(&tmp.gu, layer, "gu_nvfp4_codes", "gu_nvfp4_scales",
                   "gu_nvfp4_outer", 2 * intermediate, hidden, max_experts) ||
        !init_side(&tmp.dn, layer, "dn_nvfp4_codes", "dn_nvfp4_scales",
                   "dn_nvfp4_outer", hidden, intermediate, max_experts)) {
        nvfp_slabs_free(&tmp);
        return 0;
    }
    nvfp_slabs_free(dst);
    *dst = tmp;
    return 1;
}
