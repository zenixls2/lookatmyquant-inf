#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H
#include "checkpoint_store.h"

typedef struct {
    const checkpoint_part *packed;
    int is_local, is_loop, is_block_boundary;
} model_layer_weights;

typedef struct {
    checkpoint_store checkpoint;
    json_object *config;
    const checkpoint_part *embedding, *head, *luts, *steering;
    model_layer_weights *layers;
    size_t count;
} model_weights;

/* Owned checkpoint with model-level component bindings, not backend arrays.
 * Zero initialize; failed replacement preserves the previous model. */
int model_weights_load(model_weights *dst, const char *directory);
/* Discovery only; the caller still has to load and apply the override. */
int model_weights_load_with_override(model_weights *dst, const char *directory,
                                     const char *override_path);
void model_weights_free(model_weights *model);
#endif
