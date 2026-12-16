#include "native_qwen4_hc_bank.h"
#include <errno.h>
#include <stdlib.h>

struct native_qwen4_hc_bank {
    size_t bytes;
    native_qwen4_hc_project_weights *pairs[40][2];
};

static size_t plan(const char *root,size_t sizes[40][2]) {
    size_t total=0;
    for (unsigned i=0;i<40;i++) {
        if (!native_qwen4_hc_project_layer_bytes(root,i,sizes[i])) return 0;
        for (unsigned j=0;j<2;j++) {
            if (!sizes[i][j] || sizes[i][j]>SIZE_MAX-total) return 0;
            total+=sizes[i][j];
        }
    }
    return total;
}

size_t native_qwen4_hc_bank_required_bytes(const char *root) {
    size_t sizes[40][2];
    return plan(root,sizes);
}

size_t native_qwen4_hc_bank_bytes(const native_qwen4_hc_bank *bank) {
    return bank ? bank->bytes : 0;
}

void native_qwen4_hc_bank_destroy(native_qwen4_hc_bank *bank) {
    if (!bank) return;
    for (unsigned i=0;i<40;i++)
        for (unsigned j=0;j<2;j++)
            native_qwen4_hc_project_close(bank->pairs[i][j]);
    free(bank);
}

native_qwen4_hc_bank *native_qwen4_hc_bank_create(const native_qwen4_hc_project *project,
    const char *root,size_t budget) {
    size_t sizes[40][2];
    size_t total=project ? plan(root,sizes) : 0;
    if (!total) { errno=EINVAL; return NULL; }
    if (total>budget) { errno=EFBIG; return NULL; }
    native_qwen4_hc_bank *bank=calloc(1,sizeof(*bank));
    if (!bank) return NULL;
    bank->bytes=total;
    for (unsigned i=0;i<40;i++) {
        for (unsigned j=0;j<2;j++) {
            bank->pairs[i][j]=native_qwen4_hc_project_open_exact(project,root,i,j,sizes[i][j]);
            if (!bank->pairs[i][j]) {
                native_qwen4_hc_bank_destroy(bank);
                return NULL;
            }
        }
    }
    return bank;
}

int native_qwen4_hc_bank_bind(const native_qwen4_hc_bank *bank,
    native_qwen4_workspace *w,native_qwen4_hc_mix *mix) {
    if (!bank || !w || !mix || !w->inject_raw) return 0;
    native_qwen4_hc_block staged[40][2];
    for (unsigned i=0;i<40;i++) {
        if (w->blocks[i].layer!=i) return 0;
        staged[i][0]=w->blocks[i].attn;
        staged[i][1]=w->blocks[i].mlp;
        for (unsigned j=0;j<2;j++) {
            native_qwen4_hc_block *b=&staged[i][j];
            if (!b->norm || !b->down || !b->mix_w || !b->up ||
                !native_qwen4_hc_project_bind(bank->pairs[i][j],b)) return 0;
            b->mix=mix;
            b->raw=w->inject_raw;
        }
    }
    for (unsigned i=0;i<40;i++) {
        w->blocks[i].attn=staged[i][0];
        w->blocks[i].mlp=staged[i][1];
    }
    return 1;
}
