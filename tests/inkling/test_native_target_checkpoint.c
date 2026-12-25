#include "native_target_checkpoint.h"
#include "embed_forward.h"
#include "head_forward.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)

static int npz(tensor_store *s,const char *dir,const char *name) {
    char path[4096];
    int n=snprintf(path,sizeof(path),"%s/%s",dir,name);
    return n>0 && (size_t)n<sizeof(path) && tensor_store_npz(s,path);
}
static json_object *metadata(const char *dir,const char *name) {
    char path[4096];
    int n=snprintf(path,sizeof(path),"%s/%s",dir,name);
    return n>0 && (size_t)n<sizeof(path)?checkpoint_json_load(path):NULL;
}
int main(int argc,char **argv) {
    if (argc!=2) return 2;
    checkpoint_part e={0},h={0},tables={0};
    tensor_store steering={0};
    initialized_model model={0};
    json_object *manifest=metadata(argv[1],"manifest.json");
    if (manifest && json_object_object_get(manifest,"packed_sha256")) {
        json_object_put(manifest);
        CHECK(initialized_model_load(&model,argv[1],1));
        native_target_checkpoint_plan plan={0};
        CHECK(native_target_checkpoint_plan_init(&plan,&model,8));
        CHECK(plan.embedding.vocabulary==201024 && plan.head.vocabulary==200058 &&
              plan.head.hidden==2304 && plan.max_bucket_rows>0);
        printf("packed target geometry: embed buckets=%u head buckets=%u max rows=%zu\n",
               plan.embedding.buckets,plan.head.buckets,plan.max_bucket_rows);
        initialized_model_free(&model);
        return 0;
    }
    if (manifest) json_object_put(manifest);
    CHECK(npz(&e.weights,argv[1],"embed_packed.npz") && (e.metadata=metadata(argv[1],"embed_meta.json")));
    CHECK(npz(&h.weights,argv[1],"head_packed.npz") && (h.metadata=metadata(argv[1],"head_meta.json")));
    CHECK(npz(&tables.weights,argv[1],"luts.npz"));
    char path[4096];
    int n=snprintf(path,sizeof(path),"%s/steering.safetensors",argv[1]);
    CHECK(n>0 && (size_t)n<sizeof(path) && tensor_store_safetensors(&steering,path));
    json_object *cfg=metadata(argv[1],"config.json");
    CHECK(cfg);
    json_object *text=json_object_object_get(cfg,"text_config");
    if (!text) text=cfg;
    CHECK(embed_init_load(&model.embedding,&e,&tables,
        tensor_store_find(&steering,"model.embed_tokens.embed_norm.weight"),
        json_object_get_double(json_object_object_get(text,"rms_norm_eps"))));
    CHECK(head_init(&model.head,&h,&tables,
        json_object_get_double(json_object_object_get(text,"final_logit_softcapping")),
        (size_t)json_object_get_int64(json_object_object_get(text,"hidden_size"))));
    native_target_checkpoint_plan p={0};
    CHECK(native_target_checkpoint_plan_init(&p,&model,8));
    CHECK(p.embedding.vocabulary==201024 && p.head.vocabulary==200058 &&
        p.head.hidden==2304 && p.head.tokens==8);
    CHECK(p.max_bucket_rows>0 && p.max_bucket_rows<=p.head.vocabulary);
    const native_target_checkpoint_plan saved=p;
    CHECK(!native_target_checkpoint_plan_init(&p,&model,9) && !memcmp(&saved,&p,sizeof(p)));
    model.head.buckets[0].offset++;
    CHECK(!native_target_checkpoint_plan_init(&p,&model,8) && !memcmp(&saved,&p,sizeof(p)));
    model.head.buckets[0].offset--;
    const int32_t id=200006;
    float hidden[2304];
    int32_t pick=-1;
    CHECK(embed_forward(&model.embedding,&id,1,hidden));
    for (unsigned i=0;i<2304;++i) CHECK(isfinite(hidden[i]));
    CHECK(head_argmax(&model.head,hidden,1,&pick) && pick>=0 && (uint32_t)pick<p.head.vocabulary);
    printf("target roots: vocab=%u embed buckets=%u head buckets=%u max rows=%zu CPU pick=%d\n",
        p.head.vocabulary,p.embedding.buckets,p.head.buckets,p.max_bucket_rows,pick);
    embed_init_free(&model.embedding); head_free(&model.head);
    tensor_store_free(&e.weights); tensor_store_free(&h.weights); tensor_store_free(&tables.weights);
    tensor_store_free(&steering); json_object_put(e.metadata); json_object_put(h.metadata); json_object_put(cfg);
    return 0;
}
