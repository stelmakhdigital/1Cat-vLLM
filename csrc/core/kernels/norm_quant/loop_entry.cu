// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Looped-Mistral5 Entry Write/Read SM70 Kernels.
//   - onecat_loop_entry_write_fp16:
//       u[t,s] = rmsnorm(h[t], norm_s[s]); ws[t,s,:] = gate[s] * (u[t,s] @ a^T)
//   - onecat_loop_entry_read_fp16:
//       v[t] = mean_s(ws[t,s,:] @ b^T)
//       h_out[t] = h[t] + v[t] * (rms(h[t]) / rms(v[t]))  (rms(v)==0 => h)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem ==
// 0. FP32 accumulate; 256-thread blocks; block_reduce_sum for RMS.

#include "kernels/common/core_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

constexpr float kLoopEps = 1e-5f;

// One 256-thread block per (token, stream) pair: blockIdx.x = token,
// blockIdx.y = stream s. Each thread strides over `rank` outputs and
// accumulates its dot over hidden_size in FP32.
__global__ __launch_bounds__(256) void loop_entry_write_fp16_kernel(
    const half* __restrict__ hidden, const float* __restrict__ a,
    const float* __restrict__ norm_s, const float* __restrict__ gate,
    float* __restrict__ workspace, int32_t num_tokens, int32_t hidden_size,
    int32_t hc, int32_t rank) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || s >= hc) {
    return;
  }
  __shared__ float smem[8];

  const half* h_row =
      hidden + static_cast<size_t>(tok) * static_cast<size_t>(hidden_size);
  const float* w_row =
      norm_s + static_cast<size_t>(s) * static_cast<size_t>(hidden_size);
  float* ws_row = workspace + (static_cast<size_t>(tok) * hc + s) *
                                     static_cast<size_t>(rank);

  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float v = __half2float(h_row[i]);
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum_sq = block_reduce_sum<8>(sum_sq, smem);
  const float inv_rms =
      rsqrtf(sum_sq / static_cast<float>(hidden_size) + kLoopEps);
  const float g = __ldg(gate + s);

  for (int32_t r = threadIdx.x; r < rank; r += blockDim.x) {
    const float* a_row = a + static_cast<size_t>(r) * hidden_size;
    float dot = 0.0f;
    for (int32_t i = 0; i < hidden_size; ++i) {
      const float u = __half2float(h_row[i]) * inv_rms * __ldg(w_row + i);
      dot = fmaf(u, __ldg(a_row + i), dot);
    }
    ws_row[r] = g * dot;
  }
}

// One 256-thread block per token. v[t] is recomputed in the reduction and
// epilogue passes (instead of storing H values in local memory).
__global__ __launch_bounds__(256) void loop_entry_read_fp16_kernel(
    half* __restrict__ hidden, const float* __restrict__ b,
    const float* __restrict__ workspace, int32_t num_tokens,
    int32_t hidden_size, int32_t hc, int32_t rank) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  __shared__ float smem[8];

  half* h_row =
      hidden + static_cast<size_t>(tok) * static_cast<size_t>(hidden_size);

  float sum_sq_h = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float v = __half2float(h_row[i]);
    sum_sq_h = fmaf(v, v, sum_sq_h);
  }
  sum_sq_h = block_reduce_sum<8>(sum_sq_h, smem);
  const float rms_h =
      sqrtf(sum_sq_h / static_cast<float>(hidden_size));

  // v[i] = mean_s( sum_r ws[t,s,r] * b[i*rank + r] )
  auto compute_v = [&](int32_t i) -> float {
    float acc = 0.0f;
    for (int32_t s = 0; s < hc; ++s) {
      const float* ws_row = workspace + (static_cast<size_t>(tok) * hc + s) *
                                         static_cast<size_t>(rank);
      const float* b_row = b + static_cast<size_t>(i) * rank;
      float s_acc = 0.0f;
      for (int32_t r = 0; r < rank; ++r) {
        s_acc = fmaf(__ldg(ws_row + r), __ldg(b_row + r), s_acc);
      }
      acc = fmaf(s_acc, 1.0f / static_cast<float>(hc), acc);
    }
    return acc;
  };

  float sum_sq_v = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float v = compute_v(i);
    sum_sq_v = fmaf(v, v, sum_sq_v);
  }
  sum_sq_v = block_reduce_sum<8>(sum_sq_v, smem);
  const float rms_v =
      sqrtf(sum_sq_v / static_cast<float>(hidden_size));
  if (rms_v == 0.0f) {
    return;  // Identity: leave h bit-identical.
  }
  const float scale = rms_h / rms_v;
  for (int32_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
    const float v = compute_v(i);
    h_row[i] = __float2half_rn(__half2float(h_row[i]) + v * scale);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_loop_entry_write_fp16(
    const OnecatLoopEntryWriteDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_loop_entry_write_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size < 0 || desc->hc < 0 ||
      desc->rank < 0) {
    onecat::detail::set_last_error(
        "onecat_loop_entry_write_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || desc->hidden_size == 0 || desc->hc == 0 ||
      desc->rank == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden == nullptr || desc->a == nullptr ||
      desc->norm_s == nullptr || desc->gate == nullptr ||
      desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_loop_entry_write_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "loop_entry_write");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->hc));
  loop_entry_write_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->hidden),
      static_cast<const float*>(desc->a),
      static_cast<const float*>(desc->norm_s),
      static_cast<const float*>(desc->gate),
      static_cast<float*>(desc->workspace), desc->num_tokens,
      desc->hidden_size, desc->hc, desc->rank);
  return check_kernel_launch("loop_entry_write_fp16_kernel");
}

extern "C" OnecatStatus onecat_loop_entry_read_fp16(
    const OnecatLoopEntryReadDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_loop_entry_read_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->hidden_size < 0 || desc->hc < 0 ||
      desc->rank < 0) {
    onecat::detail::set_last_error(
        "onecat_loop_entry_read_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || desc->hidden_size == 0 || desc->hc == 0 ||
      desc->rank == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden == nullptr || desc->b == nullptr ||
      desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_loop_entry_read_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "loop_entry_read");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  loop_entry_read_fp16_kernel<<<static_cast<unsigned>(desc->num_tokens), 256,
                                0, cu_stream>>>(
      static_cast<half*>(desc->hidden), static_cast<const float*>(desc->b),
      static_cast<const float*>(desc->workspace), desc->num_tokens,
      desc->hidden_size, desc->hc, desc->rank);
  return check_kernel_launch("loop_entry_read_fp16_kernel");
}
