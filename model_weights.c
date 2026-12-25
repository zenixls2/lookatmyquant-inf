#include "model_weights.h"
#include "component_check.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void model_weights_free(model_weights *m) {
    free(m->layers);
    if (m->config) json_object_put(m->config);
    checkpoint_store_free(&m->checkpoint);
    *m = (model_weights){0};
}

static int64_t field(json_object *c, const char *key) {
    return json_object_get_int64(json_object_object_get(c, key));
}

/* Packed initializers use NumPy descriptors. Safetensors payloads already
 * have the required little-endian C layout, so only the tags need changing.
 * Steering and vision tensors retain their Safetensors descriptors. */
static void normalize_packed(const checkpoint_part *part) {
    static const struct { const char *safe, *numpy; } types[] = {
        {"I8","|i1"}, {"U8","|u1"}, {"I16","<i2"}, {"I32","<i4"},
        {"U32","<u4"}, {"F16","<f2"}, {"F32","<f4"}
    };
    for (size_t i=0;i<part->weights.count;++i) {
        tensor *t=&part->weights.items[i];
        for (size_t j=0;j<sizeof(types)/sizeof(types[0]);++j)
            if (!strcmp(t->dtype,types[j].safe)) {
                strcpy(t->dtype,types[j].numpy);
                break;
            }
    }
}

int model_weights_load(model_weights *dst, const char *directory) {
    return model_weights_load_with_override(dst, directory, NULL);
}

int model_weights_load_with_override(model_weights *dst, const char *directory,
                                     const char *override_path) {
    model_weights m = {0};
    const char *required[] = {"embed_packed", "head_packed", "luts", "steering"};
    if (!checkpoint_store_load_model_directory(&m.checkpoint, directory, required, 4,
                                               override_path))
        goto fail;
    m.config = checkpoint_config_fields(m.checkpoint.config);
    if (!m.config) goto fail;
    int64_t n = field(m.config, "num_hidden_layers");
    int64_t start = field(m.config, "loop_start");
    int64_t end = field(m.config, "loop_end");
    int64_t block = field(m.config, "n_layers_per_attn_res_block");
    int64_t hidden = field(m.config, "hidden_size");
    if (n <= 0 || (uint64_t)n > m.checkpoint.count ||
        start > end || end > n || block <= 0 ||
        hidden <= 0 || (uint64_t)hidden > SIZE_MAX) goto fail;
    m.count = (size_t)n;
    json_object *layers;
    if (json_object_object_get_ex(m.checkpoint.manifest,"layers",&layers)) {
        if (!json_object_is_type(layers,json_type_array) ||
            json_object_array_length(layers)!=m.count) goto fail;
        for (size_t i=0;i<m.count;++i) {
            json_object *idx=json_object_array_get_idx(layers,i);
            if (!json_object_is_type(idx,json_type_int) ||
                json_object_get_int64(idx)!=(int64_t)i) goto fail;
        }
    }
    m.embedding = checkpoint_store_find(&m.checkpoint, required[0]);
    m.head = checkpoint_store_find(&m.checkpoint, required[1]);
    m.luts = checkpoint_store_find(&m.checkpoint, required[2]);
    m.steering = checkpoint_store_find(&m.checkpoint, required[3]);
    if (!component_buckets_check(m.embedding, (size_t)hidden) ||
        !component_buckets_check(m.head, (size_t)hidden)) goto fail;
    normalize_packed(m.embedding);
    normalize_packed(m.head);
    normalize_packed(m.luts);
    m.layers = calloc(m.count, sizeof(*m.layers));
    if (!m.layers) goto fail;
    json_object *ids = json_object_object_get(m.config, "local_layer_ids");
    for (size_t i = 0; i < json_object_array_length(ids); ++i)
        if (json_object_get_int64(json_object_array_get_idx(ids, i)) >= n)
            goto fail;
    for (size_t i = 0; i < m.count; ++i) {
        char name[64];
        snprintf(name, sizeof(name), "layer_%02zu_packed", i);
        model_layer_weights *l = &m.layers[i];
        l->packed = checkpoint_store_find(&m.checkpoint, name);
        if (!component_decoder_check(l->packed, i)) goto fail;
        normalize_packed(l->packed);
        json_object *meta=l->packed->metadata;
        if (!json_object_object_get(meta,"layer")) {
            json_object *idx=json_object_get(json_object_object_get(meta,"layer_idx"));
            if (json_object_object_add(meta,"layer",idx)) {
                json_object_put(idx);
                goto fail;
            }
        }
        l->is_loop = i >= (size_t)start && i < (size_t)end;
        l->is_block_boundary = i % (size_t)block == 0;
        for (size_t j = 0; j < json_object_array_length(ids); ++j)
            if ((size_t)json_object_get_int64(json_object_array_get_idx(ids,j)) == i)
                l->is_local = 1;
    }
    model_weights_free(dst);
    *dst = m;
    return 1;
fail:
    model_weights_free(&m);
    return 0;
}
