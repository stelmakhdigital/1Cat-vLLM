// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Looped-Mistral5 Mixer SM70 Kernel.
//   - onecat_loop_mixer_fp16:
//       u = rmsnorm(h) (unweighted); delta = (u @ a^T) @ b^T
//       h_out = h + delta * (rms(h) / rms(delta))  (rms(delta)==0 => h)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem ==
// 0. FP32 accumulate; 256-thread blocks; block_reduce_sum for RMS.

#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

constexpr float kLoopEps = 1e-5f;
constexpr int32_t kMaxRankShared = 256;

// One 256-thread block per token. Down-projection results (<= 256 ranks) are
// staged in shared memory; delta[i] is recomputed in the reduction and
// epilogue passes (instead of storing H values in local memory).
__global__ __launch_bounds__(256) void loop_mixer_fp16_kernel(
    half* __restrict__ hidden, const float* __restrict__ a,
    const float* __restrict__ b, int32_t num_tokens, int32_t hidden_size,
    int32_t rank) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  __shared__ float smem[8];
  __shared__ float down[kMaxRankShared];

  half* h_row =
      hidden + static_cast<size_t>(tok) * static_cast<size_t>(hidden_size);

  float sum_sq_h = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float v = __half2float(h_row[i]);
    sum_sq_h = fmaf(v, v, sum_sq_h);
  }
  sum_sq_h = block_reduce_sum<8>(sum_sq_h, smem);
  const float rms_h = sqrtf(sum_sq_h / static_cast<float>(hidden_size));
  const float inv_rms =
      rsqrtf(sum_sq_h / static_cast<float>(hidden_size) + kLoopEps);

  // down[r] = sum_i rmsnorm(h)[i] * a[r,i]
  if (threadIdx.x < rank) {
    const float* a_row = a + static_cast<size_t>(threadIdx.x) * hidden_size;
    float dot = 0.0f;
    for (int32_t i = 0; i < hidden_size; ++i) {
      dot = fmaf(__half2float(h_row[i]) * inv_rms, __ldg(a_row + i), dot);
    }
    down[threadIdx.x] = dot;
  }
  __syncthreads();

  auto compute_delta = [&](int32_t i) -> float {
    const float* b_row = b + static_cast<size_t>(i) * rank;
    float acc = 0.0f;
    for (int32_t r = 0; r < rank; ++r) {
      acc = fmaf(down[r], __ldg(b_row + r), acc);
    }
    return acc;
  };

  float sum_sq_d = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float d = compute_delta(i);
    sum_sq_d = fmaf(d, d, sum_sq_d);
  }
  sum_sq_d = block_reduce_sum<8>(sum_sq_d, smem);
  const float rms_d = sqrtf(sum_sq_d / static_cast<float>(hidden_size));
  if (rms_d == 0.0f) {
    return;  // Identity: leave h bit-identical.
  }
  const float scale = rms_h / rms_d;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float d = compute_delta(i);
    h_row[i] = __float2half_rn(__half2float(h_row[i]) + d * scale);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_loop_mixer_fp16(
    const OnecatLoopMixerDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_loop_mixer_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size < 0 || desc->rank < 0 ||
      desc->rank > kMaxRankShared) {
    onecat::detail::set_last_error(
        "onecat_loop_mixer_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || desc->hidden_size == 0 || desc->rank == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden == nullptr || desc->a == nullptr || desc->b == nullptr) {
    onecat::detail::set_last_error("onecat_loop_mixer_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "loop_mixer");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  loop_mixer_fp16_kernel<<<static_cast<unsigned>(desc->num_tokens), 256,
                           0, cu_stream>>>(
      static_cast<half*>(desc->hidden), static_cast<const float*>(desc->a),
      static_cast<const float*>(desc->b), desc->num_tokens,
      desc->hidden_size, desc->rank);
  return check_kernel_launch("loop_mixer_fp16_kernel");
}
