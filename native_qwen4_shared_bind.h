#ifndef NATIVE_QWEN4_SHARED_BIND_H
#define NATIVE_QWEN4_SHARED_BIND_H
#include "native_qwen4_shared_apply.h"
#include "native_qwen4_shared_bank.h"
#include "native_qwen4_shared_lm5.h"
#include "native_qwen4_shared_nv.h"

/* Setup only. Supply the ordinary dense pipelines and tracked scratch in
 * each pair before binding. Bank, contexts and resources live through drain.
 * A failure leaves every pair unchanged. */
static inline int native_qwen4_shared_bind(native_qwen4_shared_pair *pairs,
    size_t count,const native_qwen4_shared_bank *bank,
    native_qwen4_shared_nv_context *nv,native_qwen4_shared_lm5_context *lm5) {
    if (!bank || !pairs || !count || count>40) return 0;
    const native_qwen4_shared_bank_stats *stats=native_qwen4_shared_bank_get_stats(bank);
    if (!stats || stats->layers!=count) return 0;
    native_qwen4_shared_pair pending[40];
    for (unsigned i=0;i<count;++i) {
        const native_qwen4_shared_bank_view *v=native_qwen4_shared_bank_layer(bank,i);
        if (!v) return 0;
        pending[i]=pairs[i];
        switch (v->mode) {
            case NATIVE_QWEN4_SHARED_BANK_FUSED:
                pending[i].special=NULL;
                pending[i].special_context=NULL;
                break;
            case NATIVE_QWEN4_SHARED_BANK_NV_GATE:
                if (!nv || !nv->state || !nv->rotated) return 0;
                pending[i].special=native_qwen4_shared_nv_special;
                pending[i].special_context=nv;
                break;
            case NATIVE_QWEN4_SHARED_BANK_LM5_UP:
                if (!lm5 || !lm5->stage || !lm5->rotated) return 0;
                pending[i].special=native_qwen4_shared_lm5_special;
                pending[i].special_context=lm5;
                break;
            default: return 0;
        }
        if (!native_qwen4_shared_pair_bind(&pending[i],v->gu,v->down)) return 0;
    }
    for (unsigned i=0;i<count;++i) pairs[i]=pending[i];
    return 1;
}
#endif
