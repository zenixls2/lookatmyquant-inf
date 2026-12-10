#include "checkpoint_store.h"
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void checkpoint_store_free(checkpoint_store *s) {
    for (size_t i=0;i<s->count;++i) {
        checkpoint_part *p=&s->parts[i];
        free(p->name);
        tensor_store_free(&p->weights);
        if (p->metadata) json_object_put(p->metadata);
    }
    free(s->parts);
    if (s->config) json_object_put(s->config);
    if (s->manifest) json_object_put(s->manifest);
    *s=(checkpoint_store){0};
}

const checkpoint_part *checkpoint_store_find(const checkpoint_store *s,const char *name) {
    for (size_t i=0;i<s->count;++i)
        if (s->parts[i].name && !strcmp(s->parts[i].name,name)) return &s->parts[i];
    return NULL;
}

typedef struct {
    checkpoint_part *part;
    const checkpoint_part_spec *spec;
    int ok;
} part_load;

static void *load_weights(void *arg) {
    part_load *job=arg;
    const checkpoint_part_spec *spec=job->spec;
    job->ok=spec->safetensors ? tensor_store_safetensors(&job->part->weights,spec->weights_path)
                             : tensor_store_npz(&job->part->weights,spec->weights_path);
    return NULL;
}

static int prepare_part(checkpoint_store *s,const checkpoint_part_spec *spec) {
    if (!spec->name || !*spec->name || !spec->weights_path ||
        checkpoint_store_find(s,spec->name)) return 0;
    checkpoint_part *p=&s->parts[s->count++];
    size_t n=strlen(spec->name)+1;
    p->name=malloc(n);
    if (!p->name) return 0;
    memcpy(p->name,spec->name,n);
    if (spec->metadata_path) {
        p->metadata=checkpoint_json_load(spec->metadata_path);
        if (!p->metadata) return 0;
    }
    return 1;
}

int checkpoint_store_load(checkpoint_store *dst,const char *config,const char *manifest,
                          const checkpoint_part_spec *parts,size_t count) {
    checkpoint_store s={0};
    if (!config || !manifest || !parts || !count || count>SIZE_MAX/sizeof(*s.parts)) return 0;
    s.config=checkpoint_json_load(config);
    s.manifest=checkpoint_json_load(manifest);
    if (!json_object_is_type(s.config,json_type_object) ||
        !json_object_is_type(s.manifest,json_type_object)) goto bad;
    s.parts=calloc(count,sizeof(*s.parts));
    if (!s.parts) goto bad;
    const char *mode=getenv("KV_CHECKPOINT_PARALLEL_NPZ");
    int parallel=mode && !strcmp(mode,"1");
    for (size_t i=0;i<count;) {
        if (!prepare_part(&s,&parts[i])) goto bad;
        part_load first={.part=&s.parts[i],.spec=&parts[i]};
        /* NPZ allocations are transferred directly to the store. Pairing
         * limits additional archive scratch space and avoids nested pools. */
        if (parallel && count-i>1 && !parts[i].safetensors && !parts[i+1].safetensors) {
            if (!prepare_part(&s,&parts[i+1])) goto bad;
            part_load second={.part=&s.parts[i+1],.spec=&parts[i+1]};
            pthread_t worker;
            int started=!pthread_create(&worker,NULL,load_weights,&second);
            load_weights(&first);
            if (started) pthread_join(worker,NULL);
            else if (first.ok) load_weights(&second);
            if (!first.ok || !second.ok) goto bad;
            i+=2;
        } else {
            load_weights(&first);
            if (!first.ok) goto bad;
            ++i;
        }
    }
    checkpoint_store_free(dst);
    *dst=s;
    return 1;
bad:
    checkpoint_store_free(&s);
    return 0;
}
