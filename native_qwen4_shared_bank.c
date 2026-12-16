#include "native_qwen4_shared_bank.h"
#include <errno.h>
#include <stdlib.h>

struct native_qwen4_shared_bank {
    native_qwen4_shared_bank_stats stats;
    native_qwen4_shared_bank_view views[40];
    native_qwen4_shared_pack *owned[40][2];
};

void native_qwen4_shared_bank_destroy(native_qwen4_shared_bank *bank) {
    if (!bank) return;
    for (size_t i=0;i<bank->stats.layers;++i) {
        native_qwen4_shared_pack_destroy(bank->owned[i][0]);
        native_qwen4_shared_pack_destroy(bank->owned[i][1]);
    }
    free(bank);
}

static int ordinary(native_qwen4_shared_format f) {
    return f==NATIVE_QWEN4_SHARED_LM6 || f==NATIVE_QWEN4_SHARED_LM8 ||
           f==NATIVE_QWEN4_SHARED_RTR3 || f==NATIVE_QWEN4_SHARED_RTR4;
}

static int pack_layer(native_qwen4_shared_bank *bank,size_t i,void *device,
    const native_qwen4_shared_view *v,const native_qwen4_shared_pack_luts *luts,size_t budget) {
    if (!v || v->gate.m!=512 || v->gate.n!=2048 || v->up.m!=512 || v->up.n!=2048 ||
        v->down.m!=2048 || v->down.n!=512) return EINVAL;
    native_qwen4_shared_bank_view *view=&bank->views[i];
    const native_qwen4_shared_projection_view *gu[]={&v->gate,&v->up}, *down=&v->down;
    size_t count=2;
    if (v->gate.format==NATIVE_QWEN4_SHARED_NVFP4R) {
        view->mode=NATIVE_QWEN4_SHARED_BANK_NV_GATE;
        gu[0]=&v->up;
        count=1;
    } else if (v->up.format==NATIVE_QWEN4_SHARED_LM5) {
        view->mode=NATIVE_QWEN4_SHARED_BANK_LM5_UP;
        count=1;
    } else {
        view->mode=NATIVE_QWEN4_SHARED_BANK_FUSED;
    }
    if (!ordinary(down->format) || !ordinary(gu[0]->format) ||
        (count==2 && !ordinary(gu[1]->format))) return ENOTSUP;

    // Let the packer price padding, dummy slots and shared tables exactly once.
    for (unsigned side=0;side<2;++side) {
        size_t remaining=budget-bank->stats.buffer_bytes;
        native_qwen4_shared_pack *p=native_qwen4_shared_pack_create(device,
            side?&down:gu,side?1:count,luts,remaining);
        if (!p) return errno?errno:ENOMEM;
        bank->owned[i][side]=p;
        const native_qwen4_shared_pack_view *packed=native_qwen4_shared_pack_get(p);
        if (!packed || !packed->buffer_bytes) return EINVAL;
        if (packed->buffer_bytes>remaining) return EFBIG;
        bank->stats.buffer_bytes+=packed->buffer_bytes;
    }
    view->gu=bank->owned[i][0];
    view->down=bank->owned[i][1];
    return 0;
}

native_qwen4_shared_bank *native_qwen4_shared_bank_create(void *device,
    const native_qwen4_shared_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,size_t budget) {
    if (!device || !store || !luts || !layers || layers>40 ||
        !native_qwen4_shared_store_layer(store,(uint32_t)layers-1)) {
        errno=EINVAL;
        return NULL;
    }
    native_qwen4_shared_bank *bank=calloc(1,sizeof(*bank));
    if (!bank) return NULL;
    bank->stats.layers=layers;
    for (uint32_t i=0;i<layers;++i) {
        int error=pack_layer(bank,i,device,native_qwen4_shared_store_layer(store,i),luts,budget);
        if (error) {
            native_qwen4_shared_bank_destroy(bank);
            errno=error;
            return NULL;
        }
    }
    return bank;
}

const native_qwen4_shared_bank_view *native_qwen4_shared_bank_layer(
    const native_qwen4_shared_bank *bank,uint32_t layer) {
    return bank && layer<bank->stats.layers ? &bank->views[layer] : NULL;
}

const native_qwen4_shared_bank_stats *native_qwen4_shared_bank_get_stats(
    const native_qwen4_shared_bank *bank) {
    return bank ? &bank->stats : NULL;
}
