// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Activation Steering (cvec) SM70 Kernel.
//   - onecat_cvec_apply_fp16: one 256-thread block per row.
//     mode 1 (add):     r[i] += s * v[i]
//     mode 0 (project): dot = sum_i(r[i] * v[i]) first pass, then
//                       r[i] -= s * dot * v[i]
//     s = row_scales[blockIdx.x] when row_scales != NULL, otherwise scale.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem ==
// 0.

#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

template <bool kProject>
__global__ __launch_bounds__(256) void cvec_apply_fp16_kernel(
    half* __restrict__ input, const float* __restrict__ direction,
    const float* __restrict__ row_scales, int32_t num_tokens,
    int32_t hidden_size, float scale) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  __shared__ float smem[8];

  half* r_row =
      input + static_cast<size_t>(tok) * static_cast<size_t>(hidden_size);
  const float s =
      (row_scales != nullptr) ? __ldg(row_scales + tok) : scale;

  if constexpr (kProject) {
    float dot = 0.0f;
    for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      dot = fmaf(__half2float(r_row[i]), __ldg(direction + i), dot);
    }
    dot = block_reduce_sum<8>(dot, smem);
    const float coeff = s * dot;
    for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      r_row[i] = __float2half_rn(__half2float(r_row[i]) -
                                 coeff * __ldg(direction + i));
    }
  } else {
    for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
      r_row[i] = __float2half_rn(__half2float(r_row[i]) +
                                 s * __ldg(direction + i));
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_cvec_apply_fp16(const OnecatCvecDesc* desc,
                                               OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_cvec_apply_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->hidden_size <= 0 ||
      (desc->mode != 0 && desc->mode != 1)) {
    onecat::detail::set_last_error(
        "onecat_cvec_apply_fp16: invalid num_tokens/hidden_size/mode");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->input == nullptr || desc->direction == nullptr) {
    onecat::detail::set_last_error("onecat_cvec_apply_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "cvec");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* direction = static_cast<const float*>(desc->direction);
  const auto* row_scales =
      static_cast<const float*>(desc->row_scales);
  auto* input = static_cast<half*>(desc->input);
  if (desc->mode == 0) {
    cvec_apply_fp16_kernel<true><<<static_cast<unsigned>(desc->num_tokens),
                                   256, 0, cu_stream>>>(
        input, direction, row_scales, desc->num_tokens, desc->hidden_size,
        desc->scale);
  } else {
    cvec_apply_fp16_kernel<false><<<static_cast<unsigned>(desc->num_tokens),
                                    256, 0, cu_stream>>>(
        input, direction, row_scales, desc->num_tokens, desc->hidden_size,
        desc->scale);
  }
  return check_kernel_launch("cvec_apply_fp16_kernel");
}
