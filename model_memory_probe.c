/* macOS-only, diagnostic host-memory probe, not part of the loader. */
#include "initialized_model.h"
#include <mach/mach.h>
#include <mach/task_info.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>

static int sample(const char *stage) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    struct rusage usage;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV3_COUNT || getrusage(RUSAGE_SELF, &usage)) return 0;
    printf("%s resident=%llu resident_peak=%llu footprint=%llu footprint_peak=%lld "
           "maxrss=%ld\n", stage, (unsigned long long)info.resident_size,
           (unsigned long long)info.resident_size_peak,
           (unsigned long long)info.phys_footprint,
           (long long)info.ledger_phys_footprint_peak, usage.ru_maxrss);
    fflush(stdout);
    return 1;
}

static size_t store_bytes(const tensor_store *s) {
    size_t result = 0;
    for (size_t i = 0; i < s->count; ++i) result += s->items[i].bytes;
    return result;
}

static void sizes(const initialized_model *m) {
    size_t raw = 0, dense_codes = 0, unified_codes_scales = 0;
    for (size_t i = 0; i < m->weights.checkpoint.count; ++i)
        raw += store_bytes(&m->weights.checkpoint.parts[i].weights);
    if (m->qkv_stages) {
        dense_codes += m->fast_head.stage.code_count * sizeof(uint32_t);
        for (size_t i = 0; i < m->count; ++i) {
            dense_codes += (m->qkv_stages[i].code_count +
                            m->output_stages[i].code_count) * sizeof(uint32_t);
            unified_codes_scales +=
                (m->gu_layouts[i].code_count + m->dn_layouts[i].code_count) * sizeof(uint32_t) +
                (m->gu_layouts[i].scale_count + m->dn_layouts[i].scale_count) * sizeof(uint16_t);
        }
    }
    printf("logical_bytes raw_tensor_payload=%zu steering_payload=%zu fast_dense_codes=%zu "
           "fast_unified_codes_scales=%zu layers=%zu\n",
           raw, store_bytes(&m->weights.steering->weights), dense_codes,
           unified_codes_scales, m->count);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if ((argc != 3 && argc != 4) ||
        (strcmp(argv[2], "fast") && strcmp(argv[2], "fallback")) ||
        (argc == 4 && strcmp(argv[2], "fallback"))) {
        fprintf(stderr, "usage: %s CHECKPOINT fast|fallback [FALLBACK_OVERRIDE.safetensors]\n",
                argv[0]);
        return 2;
    }
    int fast = !strcmp(argv[2], "fast");
    initialized_model m = {0};
    if (!sample("start") || !initialized_model_load(&m, argv[1], fast)) {
        fprintf(stderr, "initial load failed\n");
        initialized_model_free(&m);
        return 1;
    }
    if (!sample("loaded")) {
        initialized_model_free(&m);
        return 1;
    }
    sizes(&m);
    if (argc == 4) {
        if (!initialized_model_load_with_override(&m, argv[1], 0, argv[3]) ||
            !m.global.final_norm_w.data || m.global.final_norm_w.data[0] != 2.5f) {
            fprintf(stderr, "replacement or override validation failed\n");
            initialized_model_free(&m);
            return 1;
        }
        if (!sample("replaced")) {
            initialized_model_free(&m);
            return 1;
        }
    }
    initialized_model_free(&m);
    if (!sample("freed")) return 1;
    return 0;
}
