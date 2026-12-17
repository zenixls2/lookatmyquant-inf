#include "native_model_checkpoint.h"
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)
int main(int argc,char **argv) {
    if (argc!=2) return 2;
    initialized_model model={0};
    CHECK(initialized_model_load(&model,argv[1],1));
    native_model_checkpoint_plan p={0};
    for (int shared=0;shared<=1;++shared) {
        CHECK(native_model_checkpoint_plan_init(&p,&model,8,2048,shared));
        CHECK(p.cache.layers==24 && p.rows==8 && p.capacity==2048);
        CHECK(p.row_bytes==8*2304*4 && p.block_bytes==24*p.row_bytes);
        size_t transient=0, used=0;
        for (size_t i=0;i<p.cache.slot_count;++i) {
            CHECK(p.visit_layers[i]<model.count && p.visit_kv[i]<p.cache.slot_count);
            CHECK(p.kv_used[p.visit_kv[i]]);
            CHECK(p.visit_layers[i]==p.visit_layers[p.visit_kv[i]]);
            if (p.visit_kv[i]!=i) ++transient;
            used+=p.kv_used[i];
        }
        CHECK(p.cache.slot_count==48 && p.max_rank==64);
        CHECK(used+transient==p.cache.slot_count);
        CHECK(transient==(shared?4u:0u));
        CHECK(shared || !transient);
        CHECK(!native_model_checkpoint_plan_init(&p,&model,9,2048,shared));
        CHECK(p.rows==8);
        printf("shared=%d layers=%zu visits=%zu kv=%zu transient=%zu rank=%u\n",shared,p.cache.layers,p.cache.slot_count,used,transient,p.max_rank);
    }
    native_model_checkpoint_plan_free(&p);
    initialized_model_free(&model);
    return 0;
}
