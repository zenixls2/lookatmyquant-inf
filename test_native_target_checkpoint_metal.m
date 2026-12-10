#import "native_target_checkpoint.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)

static id<MTLLibrary> library(id<MTLDevice> device, NSString *directory, NSString *name) {
    NSError *error=nil;
    NSURL *url=[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:name]];
    id<MTLLibrary> result=[device newLibraryWithURL:url error:&error];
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
        const int32_t eos=200006;
        native_target_checkpoint *target=native_target_checkpoint_create(device,
            library(device,directory,@"native_acceptance.metallib"),&model,2,&eos,1);
        CHECK(target);
        native_model_checkpoint *decoder=native_model_checkpoint_create(device,
            library(device,directory,@"native_decoder_metal.metallib"),
            library(device,directory,@"native_attention_prep_metal.metallib"),
            library(device,directory,@"native_kv_metal.metallib"),
            library(device,directory,@"native_conv_metal.metallib"),&model,2,32,1,1);
        CHECK(decoder);
        initialized_model_free(&model);
        id<MTLCommandQueue> queue=[device newCommandQueue];
        CHECK(queue);
        int32_t *ids=native_target_checkpoint_ids(target).contents;
        const int32_t *picks=native_target_checkpoint_picks(target).contents;
        CHECK(ids && picks);
        ids[0]=1;
        id<MTLCommandBuffer> discarded=[queue commandBuffer];
        CHECK(native_target_checkpoint_encode(target,decoder,discarded,1,NULL));
        CHECK(!native_target_checkpoint_encode(target,decoder,[queue commandBuffer],1,NULL));
        CHECK(!native_target_checkpoint_finish(target,1));
        CHECK(native_target_checkpoint_finish(target,0));
        CHECK(native_model_checkpoint_position(decoder)==0);
        discarded=nil;
        id<MTLCommandBuffer> first=[queue commandBuffer];
        CHECK(native_target_checkpoint_encode(target,decoder,first,1,NULL));
        [first commit]; [first waitUntilCompleted];
        if (first.error) NSLog(@"%@",first.error);
        CHECK(first.status==MTLCommandBufferStatusCompleted);
        CHECK(picks[0]>=0 && picks[0]<200058);
        CHECK(native_target_checkpoint_finish(target,1));
        CHECK(native_model_checkpoint_position(decoder)==1);
        printf("first token pick=%d\n",picks[0]);
        ids[0]=picks[0]; ids[1]=1;
        native_acceptance_config config={1,32,2,200058,8,2,1};
        native_target_metal_acceptance acceptance={0};
        CHECK(native_target_checkpoint_acceptance(target,config,&acceptance));
        id<MTLCommandBuffer> second=[queue commandBuffer];
        CHECK(native_target_checkpoint_encode(target,decoder,second,2,&config));
        [second commit]; [second waitUntilCompleted];
        if (second.error) NSLog(@"%@",second.error);
        CHECK(second.status==MTLCommandBufferStatusCompleted);
        native_acceptance_plan expected=native_acceptance_schedule(config,ids,picks,&eos);
        const native_acceptance_plan *actual=acceptance.output.contents;
        CHECK(actual->status!=NATIVE_ACCEPTANCE_INVALID && actual->status==expected.status &&
            actual->keep==expected.keep && actual->anchor==expected.anchor && actual->emitted==expected.emitted &&
            actual->next_position==expected.next_position && actual->proposal_rows==expected.proposal_rows);
        CHECK(native_target_checkpoint_finish(target,actual->keep));
        CHECK(native_model_checkpoint_position(decoder)==actual->next_position);
        printf("window picks=%d,%d accepted=%u position=%u\n",picks[0],picks[1],actual->keep,actual->next_position);
        native_target_checkpoint_free(target);
        native_model_checkpoint_free(decoder);
        return 0;
    }
}
