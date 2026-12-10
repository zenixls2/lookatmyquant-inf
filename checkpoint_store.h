#ifndef CHECKPOINT_STORE_H
#define CHECKPOINT_STORE_H
#include "tensor_store.h"
#include "checkpoint_json.h"

typedef struct {
    const char *name;
    const char *weights_path;
    const char *metadata_path;
    int safetensors;
} checkpoint_part_spec;

typedef struct {
    char *name;
    tensor_store weights;
    json_object *metadata;
} checkpoint_part;

typedef struct {
    json_object *config, *manifest;
    checkpoint_part *parts;
    size_t count;
} checkpoint_store;

/* Zero initialize; failed loads preserve the previous checkpoint. */
int checkpoint_store_load(checkpoint_store *dst, const char *config,
                          const char *manifest, const checkpoint_part_spec *parts,
                          size_t count);
const checkpoint_part *checkpoint_store_find(const checkpoint_store *s, const char *name);
void checkpoint_store_free(checkpoint_store *s);
/* Discover regular NPZ/SafeTensors files by stem; _packed requires a sidecar.
 * Other sidecars may be absent, but a present sidecar must resolve to a regular
 * file: dangling links, non-regular targets and inspection errors fail the load.
 * Sidecar discovery errors preserve their errno through cleanup; this is not a
 * general errno guarantee for other failures. Directory entries, files and
 * relevant symlink targets must remain stable throughout discovery and loading.
 * Required component stems are supplied by the caller. */
int checkpoint_store_load_directory(checkpoint_store *dst,const char *dir,
                                   const char *const *required,size_t required_count);
/* Model-only discovery: a uniquely identified explicit override may be excluded
 * when it would otherwise collide by stem. Required model filenames and their
 * aliases are never excluded. Generic discovery above remains unchanged. */
int checkpoint_store_load_model_directory(checkpoint_store *dst,const char *dir,
                                         const char *const *required,size_t required_count,
                                         const char *override_path);
#endif
