#ifndef NATIVE_QWEN4_HC_BANK_H
#define NATIVE_QWEN4_HC_BANK_H
#include "native_qwen4_hc_project.h"
#include "native_qwen4_workspace.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_hc_bank native_qwen4_hc_bank;
/* Requested Metal buffer lengths for all 80 pairs including rotation scratch,
 * norm, injection and LUT copies. Excludes workspace, pipelines and driver
 * overhead. Metadata-only preflight returns zero on failure. */
size_t native_qwen4_hc_bank_required_bytes(const char *root);
size_t native_qwen4_hc_bank_bytes(const native_qwen4_hc_bank *bank);
/* Synchronous immutable split-model load. Borrow project only during create.
 * NULL + EFBIG before allocating any buffers if aggregate exceeds budget. */
native_qwen4_hc_bank *native_qwen4_hc_bank_create(const native_qwen4_hc_project *project,
    const char *root,size_t budget);
/* Bind both HC sides of every workspace block, preserving workspace scratch.
 * Returns zero without changes on invalid input. Use one serial queue; mix,
 * bank and workspace must be on one device and outlive all encoded uses. */
int native_qwen4_hc_bank_bind(const native_qwen4_hc_bank *bank,
    native_qwen4_workspace *w,native_qwen4_hc_mix *mix);
void native_qwen4_hc_bank_destroy(native_qwen4_hc_bank *bank);

#ifdef __cplusplus
}
#endif
#endif
