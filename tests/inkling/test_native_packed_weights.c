#include "model_weights.h"
#include "component_check.h"
#include "initialized_model.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"%d: %s\n",__LINE__,#x); return 1; } } while (0)

static int buckets(void) {
    tensor tensors[]={
        {.name="order",.rank=1,.shape={1},.bytes=4},
        {.name="b0_codes",.rank=2,.shape={1,3},.bytes=12},
        {.name="b0_scales",.rank=1,.shape={1},.bytes=2},
        {.name="b0_signs_in",.rank=1,.shape={64},.bytes=64},
    };
    checkpoint_part p={.weights={tensors,4}};
    p.metadata=json_tokener_parse("[{\"kb\":0,\"rows\":1,\"k\":1.5,\"opt\":\"rtr1p5\"}]");
    CHECK(component_buckets_check(&p,64));
    json_object *bucket=json_object_array_get_idx(p.metadata,0);
    json_object_object_add(bucket,"k",json_object_new_double(1.25));
    CHECK(!component_buckets_check(&p,64));
    json_object_object_add(bucket,"k",json_object_new_int(1));
    CHECK(!component_buckets_check(&p,64));
    json_object_object_add(bucket,"opt",json_object_new_string("rtr1"));
    CHECK(component_buckets_check(&p,64));
    json_object_put(p.metadata);
    return 0;
}

static int formats(void) {
    const size_t expected[]={72,144,216,72,144,216,288,288,108,162,180,198,252,360,0,360,432,576};
    for (int i=0;i<INKLING_FORMAT_COUNT;++i) {
        const inkling_format *fmt=inkling_format_get(i);
        CHECK(inkling_words_per_row(i,2304)==expected[i]);
        if (!expected[i]) { CHECK(!fmt); continue; }
        CHECK(fmt && inkling_format_id(fmt->name)==i);
        unsigned total=0;
        for (unsigned j=0;j<fmt->period;++j) total+=fmt->widths[j];
        CHECK(total==fmt->bits);
    }
    CHECK(!inkling_words_per_row(9,126) && !inkling_words_per_row(9,64));
    CHECK(!inkling_words_per_row(13,SIZE_MAX) && !inkling_words_per_row(-1,2304));
    CHECK(inkling_format_id("rtr6")==-1 && inkling_format_id("lm4")==-1);
    CHECK(inkling_rate_matches(9,2.25) && !inkling_rate_matches(9,2));
    unsigned char data[8192]={0,60};
    tensor items[]={
        {.name="rtr1p5",.dtype="<f2",.rank=1,.shape={4096},.data=data,.bytes=8192},
        {.name="rtr5",.dtype="<f2",.rank=1,.shape={4096},.data=data,.bytes=8192},
    };
    checkpoint_part part={.weights={items,2}};
    lut_init luts={0};
    CHECK(lut_init_load(&luts,&part));
    CHECK(luts.rtr_mask==((1u<<8)|(1u<<13)));
    const lut_buffer *stack=&luts.table[LUT_RTR_STACK];
    CHECK(stack->count==40960 && stack->data[4*4096]==0x3c00 &&
          stack->data[9*4096]==0x3c00 && !stack->data[5*4096]);
    items[1].shape[0]=4095;
    CHECK(!lut_init_load(&luts,&part) && stack->data[9*4096]==0x3c00);
    lut_init_free(&luts);
    return 0;
}

int main(int argc,char **argv) {
    if (argc==1) return buckets() || formats();
    if (argc==3) {
        checkpoint_store store={0};
        const char *required[]={"luts"};
        CHECK(checkpoint_store_load_model_directory(&store,argv[1],required,1,argv[2]));
        CHECK(store.count==1);
        checkpoint_store_free(&store);
        return 0;
    }
    CHECK(argc==2);
    model_weights m={0};
    CHECK(model_weights_load(&m,argv[1]));
    const tensor *order=tensor_store_find(&m.embedding->weights,"order");
    const tensor *norm=tensor_store_find(&m.steering->weights,"model.embed_tokens.embed_norm.weight");
    CHECK(order && !strcmp(order->dtype,"<i4"));
    CHECK(norm && !strcmp(norm->dtype,"BF16"));
    lut_init luts={0};
    CHECK(lut_init_load(&luts,m.luts));
    for (int fid=3;fid<INKLING_EXPERT_COUNT;++fid) {
        const inkling_format *f=inkling_format_get(fid);
        if (f->rtr_slot<0) continue;
        const tensor *t=tensor_store_find(&m.luts->weights,f->name);
        CHECK(!!t==!!(luts.rtr_mask & (1u<<fid)));
        if (t && !strcmp(t->dtype,"<f2"))
            CHECK(!memcmp(luts.table[LUT_RTR_STACK].data+4096*f->rtr_slot,t->data,8192));
    }
    lut_init_free(&luts);
    global_steering global={0};
    CHECK(global_steering_init(&global,m.steering,2304,12));
    global_steering_free(&global);
    for (size_t i=0;i<m.count;++i) {
        const checkpoint_part *layer=m.layers[i].packed;
        json_object *id=json_object_object_get(layer->metadata,"layer");
        CHECK(id && json_object_get_uint64(id)==i);
        if (json_object_object_get(layer->metadata,"layer_idx")) {
            const tensor *map=tensor_store_find(&layer->weights,"gu_map");
            CHECK(map && !strcmp(map->dtype,"<i2"));
        }
    }
    printf("%zu layers, %zu tokens\n",m.count,order->shape[0]);
    int periodic=0;
    for (size_t i=0;i<json_object_array_length(m.embedding->metadata);++i) {
        json_object *b=json_object_array_get_idx(m.embedding->metadata,i);
        periodic|=json_object_is_type(json_object_object_get(b,"k"),json_type_double);
    }
    model_weights_free(&m);
    initialized_model model={0};
    CHECK(initialized_model_load(&model,argv[1],1));
    CHECK(model.count==24 && model.embedding.vocab_size==201024 &&
          model.fast_head.vocabulary==200058 && model.head.vocabulary==200058);
    if (periodic) {
        CHECK(model.fast_luts.rtr_mask & (1u<<10));
        unsigned experts=0, dense=0;
        for (size_t i=0;i<model.count;++i) {
            experts|=model.gu_layouts[i].format_mask|model.dn_layouts[i].format_mask;
            const dense_stage *stages[]={&model.qkv_stages[i],&model.output_stages[i]};
            for (unsigned s=0;s<2;++s) {
                const dense_stage *stage=stages[s];
                for (size_t j=0;j<stage->n_mats;++j) {
                    const uint32_t *d=stage->dims+8*j;
                    CHECK(d[2]==inkling_words_per_row(d[0],stage->n));
                    dense|=1u<<d[0];
                }
            }
        }
        CHECK((experts & (1u<<8)) && (dense & (1u<<10)));
        if (model.fast_luts.rtr_mask & (1u<<13))
            CHECK((experts & (1u<<13)) && (dense & (1u<<INKLING_LM5)));
    }
    initialized_model_free(&model);
    return 0;
}
