#include "native_dflash2_quant.h"
#include "tensor_numeric.h"
#include <math.h>
#include <string.h>

/* MLX stores affine coefficients in the source dtype, after encoding the
 * nibbles in FP32. Expand the rounded BF16 coefficients for native shaders. */
static float bf16_round(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= 0xffff0000u;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int quant_group64(const uint16_t *src, size_t groups, uint32_t *dst, float *affine,
                         int mlx) {
    if (!src || !dst || !affine || !groups || groups > SIZE_MAX / 64)
        return 0;
    for (size_t g = 0; g < groups; ++g) {
        float f[64];
        tensor_bf16_to_f32(src + g * 64, f, 64);
        float lo = f[0], hi = f[0];
        for (int j = 0; j < 64; ++j) {
            if (!isfinite(f[j]))
                return 0;
            lo = fminf(lo, f[j]);
            hi = fmaxf(hi, f[j]);
        }
        float scale = (hi - lo) / 15;
        if (!isfinite(scale))
            return 0;
        float bias = lo;
        if (mlx) {
            // MLX v0.32.5 Metal affine_quantize: anchor the larger absolute
            // extremum and adjust the signed scale so zero is on the grid.
            int lower = fabsf(lo) > fabsf(hi);
            float edge = lower ? lo : hi;
            scale = fmaxf(scale, 1e-7f);
            if (!lower)
                scale = -scale;
            float q0 = roundf(edge / scale);
            bias = 0;
            if (q0 != 0) {
                scale = edge / q0;
                bias = edge;
            }
        }
        affine[g * 2] = mlx ? bf16_round(scale) : scale;
        affine[g * 2 + 1] = mlx ? bf16_round(bias) : bias;
        if (!isfinite(affine[g * 2]) || (mlx && scale == 0))
            return 0;
        for (int j = 0; j < 8; ++j) {
            uint32_t word = 0;
            for (int k = 0; k < 8; ++k) {
                unsigned q = scale ? (unsigned)fminf(15, fmaxf(0, roundf((f[j * 8 + k] - bias) / scale))) : 0;
                word |= q << (4 * k);
            }
            dst[g * 8 + j] = word;
        }
    }
    return 1;
}

int dflash2_quant_group64(const uint16_t *src, size_t groups, uint32_t *dst, float *affine) {
    return quant_group64(src, groups, dst, affine, 0);
}

int dflash2_quant_group64_mlx(const uint16_t *src, size_t groups, uint32_t *dst, float *affine) {
    return quant_group64(src, groups, dst, affine, 1);
}
