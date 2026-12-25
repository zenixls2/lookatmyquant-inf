#include "native_decoder_layer_checkpoint.h"
#include "inkling_format.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    initialized_model model={0};
    CHECK(initialized_model_load(&model,argv[1],1));
    CHECK(model.count==24);
    unsigned local=0, global=0;
    for (size_t layer=0;layer<model.count;++layer) {
        decoder_linears linears={0};
        CHECK(decoder_linears_init(&linears,model.weights.layers[layer].packed,model.weights.luts));
        native_layer_checkpoint_plan plan={0};
        CHECK(native_layer_checkpoint_plan_init(&plan,&model,layer,&linears,8,2048));
        const unsigned slots[]={0,1,2,5,4,3};
        for (unsigned j=0;j<NLP_COUNT;++j) {
            const initialized_linear *l=&linears.items[slots[j]];
            const dense_stage *stage=j==NLP_OUT ? &model.output_stages[layer] : &model.qkv_stages[layer];
            const uint32_t *dims=stage->dims+8*(j==NLP_OUT ? 0 : j);
            int fid=inkling_format_id(l->format);
            CHECK(fid>=0 && dims[0]==(unsigned)fid && dims[1]==l->m);
            CHECK(dims[2]==inkling_words_per_row(fid,l->n));
            CHECK(l->codes.bytes==4*l->m*dims[2]);
            CHECK(!memcmp(l->codes.data,stage->codes+dims[3],l->codes.bytes));
            CHECK(!native_dense_projection_interleave_supported(plan.projection[j]) ||
                  !strcmp(l->format,"rtr4") || !strcmp(l->format,"ht3"));
            if (fid==INKLING_LM5) CHECK(l->levels.count==32 && l->codes.rank==2);
        }
        CHECK(plan.projection[NLP_REL].m==384 && plan.projection[NLP_GATE].m==3072 && plan.projection[NLP_OUT].n==3072);
        CHECK(plan.kv.window==(model.weights.layers[layer].is_local?1024:0));
        CHECK(plan.conv[NLC_K].heads==(plan.kv.window?0:8));
        CHECK(plan.conv[NLC_ATTENTION].residual==!model.weights.layers[layer].is_block_boundary);
        CHECK(plan.conv[NLC_MOE].residual==1 && plan.gate_cap==4 && plan.up_cap==25);
        CHECK(!native_layer_checkpoint_plan_init(&plan,&model,layer,&linears,9,2048));
        CHECK(plan.prep.tokens==8);
        size_t bytes=linears.items[5].codes.bytes;
        linears.items[5].codes.bytes=0;
        CHECK(!native_layer_checkpoint_plan_init(&plan,&model,layer,&linears,8,2048));
        linears.items[5].codes.bytes=bytes;
        decoder_linears_free(&linears);
        if (plan.kv.window) ++local; else ++global;
    }
    initialized_model_free(&model);
    CHECK(local==20 && global==4);
    printf("validated %u local and %u global checkpoint layers (CPU only)\n",local,global);
    return 0;
}
