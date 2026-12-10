#import "native_decoder_layer_checkpoint.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)

static id<MTLLibrary> library(id<MTLDevice> device, NSString *directory, NSString *name) {
    NSError *error=nil;
    NSString *source=[NSString stringWithContentsOfFile:[directory stringByAppendingPathComponent:name]
        encoding:NSUTF8StringEncoding error:&error];
    if (!source) return nil;
    MTLCompileOptions *options=[MTLCompileOptions new];
    if (@available(macOS 15.0,*)) options.mathMode=MTLMathModeSafe;
    else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled=NO;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> result=[device newLibraryWithSource:source options:options error:&error];
    if (!result) NSLog(@"%@",error);
    return result;
}

int main(int argc,char **argv) {
    if (argc!=3) return 2;
    @autoreleasepool {
        initialized_model model={0};
        CHECK(initialized_model_load(&model,argv[1],1));
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        NSString *directory=@(argv[2]);
        native_layer_checkpoint_pipelines *p=native_layer_checkpoint_pipelines_create(device,
            library(device,directory,@"native_attention_prep_metal.metal"),
            library(device,directory,@"native_kv_metal.metal"),
            library(device,directory,@"native_conv_metal.metal"));
        CHECK(p && native_layer_checkpoint_pipeline_view(p));
        const unsigned layers[]={0,5,6,23};
        native_layer_checkpoint_scratch *scratch=NULL;
        for (unsigned i=0;i<sizeof(layers)/sizeof(layers[0]);++i) @autoreleasepool {
            unsigned l=layers[i];
            native_layer_checkpoint_weights *w=native_layer_checkpoint_weights_create(p,&model,l,8,32);
            CHECK(w);
            const native_layer_checkpoint_plan *plan=native_layer_checkpoint_weights_plan(w);
            CHECK(plan);
            if (!scratch) scratch=native_layer_checkpoint_scratch_create(p,plan);
            CHECK(scratch);
            id<MTLBuffer> kv[2], conv[NLC_COUNT];
            size_t bytes[9];
            native_kv_config kc=plan->kv;
            CHECK(native_kv_sizes(&kc,1,bytes));
            MTLResourceOptions options=MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked;
            for (unsigned j=0;j<2;++j) kv[j]=[device newBufferWithLength:bytes[j+1] options:options];
            for (unsigned j=0;j<NLC_COUNT;++j) {
                native_conv_config c=plan->conv[j];
                CHECK(native_conv_sizes(&c,1,bytes));
                conv[j]=[device newBufferWithLength:bytes[NC_HISTORY] options:options];
            }
            native_layer_metal_bindings b={0};
            CHECK(native_layer_checkpoint_bind(&b,w,scratch,kv,conv,1));
            CHECK(b.kv[1]==kv[0] && b.kv[2]==kv[1] && b.workspace && b.moe);
            CHECK(b.conv[NLC_K][NC_DYN_WEIGHT]!=nil ? !model.weights.layers[l].is_local : model.weights.layers[l].is_local);
            CHECK(b.kv[7].length==1024*16*4);
            const float *relative=b.kv[7].contents;
            for (unsigned d=0;d<16;++d)
                for (unsigned t=0;t<1024;++t)
                    CHECK(relative[t*16+d]==model.attention[l].rel_proj.data[d*1024+t]);
            kv[1]=kv[0];
            CHECK(!native_layer_checkpoint_bind(&b,w,scratch,kv,conv,1));
            native_layer_checkpoint_weights_free(w);
            printf("prepared layer %u (no command submission)\n",l);
        }
        native_layer_checkpoint_scratch_free(scratch);
        native_layer_checkpoint_pipelines_free(p);
        initialized_model_free(&model);
        return 0;
    }
}
