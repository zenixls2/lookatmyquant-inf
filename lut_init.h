#ifndef LUT_INIT_H
#define LUT_INIT_H

#include "checkpoint_store.h"
#include "inkling_format.h"
#include <stdint.h>

/* Host-order IEEE binary16 bit patterns; owned, flat CPU arrays, not MLX
 * arrays or GPU buffers. No pointers are borrowed from the checkpoint. */
typedef struct {
    uint16_t *data;
    size_t count;
} lut_buffer;

typedef enum {
    LUT_RTR1, LUT_RTR2, LUT_RTR3, LUT_HT1, LUT_HT2, LUT_HT3, LUT_RTR4,
    LUT_RTR1_G2, LUT_RTR1_G3, LUT_RTR2_G2, LUT_RTR3_G2,
    LUT_NVFP4_E2M1, LUT_NVFP4_E4M3, LUT_RTR1_G4,
    LUT_RTR_STACK, /* [INKLING_RTR_COUNT,4096] indexed by inkling_format.rtr_slot */
    LUT_COUNT
} lut_kind;

typedef struct {
    lut_buffer table[LUT_COUNT];
    uint32_t rtr_mask; /* bit fid marks a populated stack slot */
} lut_init;

/* Initialize dst to zero. On failure dst is unchanged; on success existing
 * owned arrays are freed and replaced. Requires contiguous FP16/FP32 inputs. */
int lut_init_load(lut_init *dst, const checkpoint_part *part);
void lut_init_free(lut_init *dst);

#endif
