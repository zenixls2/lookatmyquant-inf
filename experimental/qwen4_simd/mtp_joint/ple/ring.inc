#include "undo.h"
_Static_assert(NATIVE_QWEN4_PLE_CONV_BYTES==ple_rows*row_bytes,"history shape");
extern int q4_ple_open(native_qwen4_ple_conv *,void *,uint32_t,q4_undo *);
extern int q4_ple_resolve(native_qwen4_ple_conv *,uint32_t,unsigned,const q4_undo *);
int q4_ple_start(void *ctx,void *cmd,unsigned pos) {
    native_qwen4_ple_runtime *s=ctx;
    if (s->invalid || s->encoded || s->history.pending || s->history.position!=pos ||
        s->batch || !q4_ple_open(s->conv,cmd,pos,&s->undo)) return 0;
    s->batch=1;
    s->before=s->history;
    return 1;
}
int q4_ple_record(void *ctx,unsigned pos,unsigned i) {
    native_qwen4_ple_runtime *s=ctx;
    if (s->batch!=i+1 || !s->encoded || i>=3 ||
        !native_qwen4_ple_ids_finish(&s->history,pos,1)) return 0;
    s->encoded=0;
    s->saved[i]=s->history;
    s->batch++;
    if (i==2) s->history=s->before;
    return 1;
}
