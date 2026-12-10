#ifndef NATIVE_OWNED_HTTP_BACKEND_H
#define NATIVE_OWNED_HTTP_BACKEND_H
#include "native_api.h"

/* HTTP-only implementation of the model/session subset of native_api.h.
 * Upload once at startup; requests are exclusive and start at position zero.
 * Libraries are compiled by build_native_target_checkpoint.py. */
native_api_model *native_owned_http_model_open(const char *directory,
    const char *override_path, const char *shader_directory, size_t capacity,
    size_t chunk);

#endif
