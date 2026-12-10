#ifndef CHECKPOINT_JSON_H
#define CHECKPOINT_JSON_H
#include <json-c/json.h>

/* Returns an owned JSON object or array; release with json_object_put.
 * Rejects scalar documents, trailing content and unreadable files. */
json_object *checkpoint_json_load(const char *path);
/* Normalize on-disk configuration fields; caller owns result. */
json_object *checkpoint_config_fields(json_object *raw);
/* Match Inkling2Config.use_fast_metal on normalized fields. Return 0 for an
 * invalid configuration without modifying *out; success writes 0 or 1. */
int checkpoint_config_use_fast_metal(json_object *config, int *out);
int checkpoint_manifest_check(json_object *manifest, json_object *observed,
                              const char *format, const char *subformat);
#endif
