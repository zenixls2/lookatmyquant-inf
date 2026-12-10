#ifndef NATIVE_NORM_REFERENCE_H
#define NATIVE_NORM_REFERENCE_H

#include <stddef.h>
#include <stdint.h>

/* Contiguous FP32 reference operations. Exact input/output aliasing is
 * supported; other overlap (including weights and positions) is unsupported.
 * Input tensor values must be finite. Scalar parameters are checked for
 * finiteness. Return 0 for invalid arguments before writing output.
 * RMSNorm and L2 clip operate independently over each last-axis row.
 * NULL weight selects unweighted RMSNorm. Epsilon must be positive.
 */
int native_rms_norm(const float *input, size_t rows, size_t width,
    const float *weight, float eps, float *output);
int native_l2_clip(const float *input, size_t rows, size_t width,
    float threshold, float *output);

/* Input [positions, heads, width], position_ids [positions]; flattened
 * leading batch/token axes are supported. n_floor must be positive.
 */
int native_log_scale(const float *input, const int32_t *position_ids,
    size_t positions, size_t heads, size_t width, float alpha,
    int32_t n_floor, float *output);

/* Nonpositive cap is identity, representing Python's disabled/None cap. */
int native_softcap(const float *input, size_t count, float cap, float *output);

#endif
