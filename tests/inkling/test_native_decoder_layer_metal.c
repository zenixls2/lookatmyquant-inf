#include "native_decoder_layer_metal.h"
#include <assert.h>
#include <string.h>

/* Model each physical hot/cold row by its absolute token id. Exercise
 * wrap, shared-loop transient reads, staged rows and partial publication. */
static void test_tiers(void) {
    native_kv_transaction tx={.committed={.tokens=8,.heads=24,.kv_heads=8,.dim=128,.capacity=1600}};
    native_kv_tiers tiers;
    assert(!native_kv_tiers_init(tx.committed,255,&tiers));
    assert(native_kv_tiers_init(tx.committed,256,&tiers));
    assert(tiers.hot_capacity==519 && tiers.cold_capacity==1280);
    uint32_t hot[519]={0}, cold[1280]={0};
    for (uint32_t round=0;round<400 && tx.committed.old+8<=1600;++round) {
        assert(native_kv_group_begin(&tx,1,8));
        for (uint32_t i=0;i<8;++i) {
            native_kv_config view;
            assert(native_kv_visit(&tx,1,0,&view));
            assert(native_kv_tiers_visit(&tiers,view,tx.committed.old));
            assert(tiers.cold_len==(tx.committed.old>256?(tx.committed.old-256)/256*256:0));
            for (uint32_t j=0;j<view.old;++j)
                assert((j<tiers.cold_len?cold[j]:hot[j%519])==j+1);
            assert(native_kv_visit(&tx,1,1,&view));
            uint32_t j=view.old;
            hot[j%519]=j+1;
            if (j<1280) cold[j]=j+1;
            assert(native_kv_stage(&tx,1));
        }
        assert(native_kv_finish(&tx,round%5==0?0:round%3==0?3:8));
    }
    assert(tx.committed.old>1024);
    native_kv_config invalid=tx.committed;
    invalid.window=1024;
    assert(!native_kv_tiers_visit(&tiers,invalid,tx.committed.old));
}

int main(void) {
    test_tiers();
    native_kv_transaction kv={.committed={.heads=8,.kv_heads=2,.dim=64,
        .capacity=10,.old=2,.position0=4,.origin=2,.rel_extent=6,.rel_dim=8}};
    native_conv_transaction slots[2][NLC_COUNT]={0};
    for (unsigned pass=0;pass<2;++pass)
        for (unsigned i=0;i<NLC_COUNT;++i)
            slots[pass][i].committed=(native_conv_config){.channels=128,.kernel=3,.capacity=12,.old=4};
    assert(native_kv_group_begin(&kv,1,4));
    for (unsigned pass=0;pass<2;++pass) assert(native_conv_group_begin(slots[pass],NLC_COUNT,4));
    native_kv_config kc;
    native_conv_config cc[NLC_COUNT];
    /* Later recurrent pass owns KV append, both own their convolution append. */
    assert(native_layer_stage(&kv,slots[0],2,0,&kc,cc));
    assert(kv.staged==0 && kc.position0==4 && slots[0][0].staged==2);
    assert(native_layer_stage(&kv,slots[1],2,1,&kc,cc));
    assert(kv.staged==2 && slots[1][3].staged==2);
    assert(native_layer_stage(&kv,slots[0],2,0,&kc,cc));
    assert(kc.position0==6 && cc[0].old==6);
    native_kv_transaction before=kv;
    native_conv_transaction saved[NLC_COUNT];
    memcpy(saved,slots[1],sizeof(saved));
    slots[1][3].active=0;
    assert(!native_layer_stage(&kv,slots[1],2,1,&kc,cc));
    assert(!memcmp(&before,&kv,sizeof(kv)) && slots[1][0].staged==2);
    memcpy(slots[1],saved,sizeof(saved));
    assert(native_layer_stage(&kv,slots[1],2,1,&kc,cc));
    assert(native_kv_finish(&kv,3));
    for (unsigned pass=0;pass<2;++pass) assert(native_conv_group_finish(slots[pass],NLC_COUNT,3));
    assert(kv.committed.position0==7 && kv.committed.old==5);
    assert(slots[0][2].committed.old==7 && slots[1][3].committed.old==7);
    assert(native_kv_group_begin(&kv,1,1));
    assert(native_conv_group_begin(slots[0],NLC_COUNT,1));
    assert(native_layer_stage(&kv,slots[0],1,1,&kc,cc));
    assert(native_kv_finish(&kv,0) && native_conv_group_finish(slots[0],NLC_COUNT,0));
    assert(kv.committed.position0==7 && slots[0][1].committed.old==7);
    return 0;
}
