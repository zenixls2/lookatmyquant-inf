#ifndef NATIVE_DFLASH2_QUANT_H
#define NATIVE_DFLASH2_QUANT_H
#include <stddef.h>
#include <stdint.h>
/* Source: row-major BF16; each 64 values become 8 words and FP32 scale/bias. */
int dflash2_quant_group64(const uint16_t *src, size_t groups, uint32_t *dst, float *affine);
/* MLX v0.32.5 Metal affine quantization, with BF16 coefficients expanded to FP32. */
int dflash2_quant_group64_mlx(const uint16_t *src, size_t groups, uint32_t *dst, float *affine);
#endif
