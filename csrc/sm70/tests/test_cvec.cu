// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Precision suite for the L2 activation-steering (cvec)
// kernel `onecat_cvec_apply_fp16` (`csrc/core/kernels/norm_quant/cvec.cu`).
//
// Validates add/project against a CPU FP64 reference, per-row scales, and
// the scale==0 identity, plus host argument validation.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_ERR(expr, expected)                                             \
  do {                                                                        \
    OnecatStatus _st = (expr);                                                \
    if (_st != (expected)) {                                                  \
      std::fprintf(stderr,                                                    \
                   "[FAIL] %s:%d: %s -> status=%d expected=%d err='%s'\n",    \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),          \
                   static_cast<int>(expected), onecat_last_error());          \
      ++g_failures;                                                           \
      return false;                                                           \
    }                                                                         \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

inline half f32_to_h(float x) { return __float2half_rn(x); }
inline double h_to_f64(half h) { return static_cast<double>(__half2float(h)); }

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;

  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    if (n > 0) {
      void* raw = nullptr;
      if (onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) {
        ptr = static_cast<T*>(raw);
      }
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) {
      onecat_vram_free(sess, ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool upload(const std::vector<T>& host, OnecatStream st) {
    if (host.empty()) return true;
    if (ptr == nullptr) return false;
    return onecat_memcpy_h2d_async(ptr, host.data(), host.size() * sizeof(T),
                                   st) == ONECAT_OK &&
           onecat_stream_sync(st) == ONECAT_OK;
  }

  bool download(std::vector<T>& host, OnecatStream st) const {
    if (count == 0) return true;
    if (ptr == nullptr) return false;
    host.resize(count);
    return onecat_memcpy_d2h_async(host.data(), ptr, count * sizeof(T), st) ==
               ONECAT_OK &&
           onecat_stream_sync(st) == ONECAT_OK;
  }
};

std::vector<half> rand_fp16(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<half> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = f32_to_h(dist(rng));
  }
  return out;
}

std::vector<float> rand_fp32(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = dist(rng);
  }
  return out;
}

// CPU FP64 reference: mode 0 = project, mode 1 = add.
std::vector<double> cvec_reference(const std::vector<half>& input,
                                   const std::vector<float>& direction,
                                   const std::vector<float>* row_scales,
                                   int32_t num_tokens, int32_t hidden_size,
                                   int32_t mode, float scale) {
  std::vector<double> out(input.size());
  for (int32_t t = 0; t < num_tokens; ++t) {
    const double s = (row_scales != nullptr) ? static_cast<double>((*row_scales)[t]) : scale;
    const size_t base = static_cast<size_t>(t) * hidden_size;
    if (mode == 0) {
      double dot = 0.0;
      for (int32_t i = 0; i < hidden_size; ++i) {
        dot += h_to_f64(input[base + i]) * static_cast<double>(direction[i]);
      }
      for (int32_t i = 0; i < hidden_size; ++i) {
        out[base + i] = h_to_f64(input[base + i]) -
                        s * dot * static_cast<double>(direction[i]);
      }
    } else {
      for (int32_t i = 0; i < hidden_size; ++i) {
        out[base + i] = h_to_f64(input[base + i]) +
                        s * static_cast<double>(direction[i]);
      }
    }
  }
  return out;
}

bool run_case(OnecatSession sess, OnecatStream st, const char* name,
              int32_t mode, int32_t num_tokens, int32_t hidden_size,
              bool use_row_scales, float scale, uint32_t seed) {
  std::vector<half> host_in = rand_fp16(
      static_cast<size_t>(num_tokens) * hidden_size, seed, -1.5f, 1.5f);
  std::vector<float> host_dir = rand_fp32(hidden_size, seed + 1, -0.5f, 0.5f);
  std::vector<float> host_scales;
  if (use_row_scales) {
    host_scales = rand_fp32(num_tokens, seed + 2, -0.4f, 0.4f);
  }
  const std::vector<float>* scales_ptr =
      use_row_scales ? &host_scales : nullptr;
  const std::vector<double> ref = cvec_reference(
      host_in, host_dir, scales_ptr, num_tokens, hidden_size, mode, scale);

  DevBuf<half> d_in(sess, host_in.size());
  DevBuf<float> d_dir(sess, host_dir.size());
  DevBuf<float> d_scales(sess, use_row_scales ? host_scales.size() : 0);
  CHECK_COND(d_in.ptr != nullptr && d_dir.ptr != nullptr &&
                 (!use_row_scales || d_scales.ptr != nullptr),
             "device allocation failed");
  CHECK_COND(d_in.upload(host_in, st) && d_dir.upload(host_dir, st) &&
                 (!use_row_scales || d_scales.upload(host_scales, st)),
             "device upload failed");

  OnecatCvecDesc desc{};
  desc.input = d_in.ptr;
  desc.direction = d_dir.ptr;
  desc.row_scales = use_row_scales ? d_scales.ptr : nullptr;
  desc.num_tokens = num_tokens;
  desc.hidden_size = hidden_size;
  desc.mode = mode;
  desc.scale = scale;
  CHECK_OK(onecat_cvec_apply_fp16(&desc, st));

  std::vector<half> got;
  CHECK_COND(d_in.download(got, st), "device download failed");
  double max_abs = 0.0;
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = h_to_f64(got[i]);
    CHECK_COND(std::isfinite(g), "non-finite kernel output");
    max_abs = std::max(max_abs, std::abs(ref[i] - g));
    dot += ref[i] * g;
    nr += ref[i] * ref[i];
    ng += g * g;
  }
  const double denom = std::sqrt(nr) * std::sqrt(ng);
  const double cosine =
      (denom > 1e-18) ? (dot / denom) : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
  if (cosine < 0.999 || max_abs > 0.02) {
    std::fprintf(stderr,
                 "[FAIL] %s: mode=%d tokens=%d hidden=%d row_scales=%d "
                 "cos=%.7f max_abs=%.4e\n",
                 name, mode, num_tokens, hidden_size, use_row_scales ? 1 : 0,
                 cosine, max_abs);
    ++g_failures;
    return false;
  }
  return true;
}

bool test_scale_zero_identity(OnecatSession sess, OnecatStream st) {
  const int32_t num_tokens = 3;
  const int32_t hidden_size = 257;
  std::vector<half> host_in =
      rand_fp16(static_cast<size_t>(num_tokens) * hidden_size, 7, -2.0f, 2.0f);
  std::vector<float> host_dir = rand_fp32(hidden_size, 8, -1.0f, 1.0f);
  DevBuf<half> d_in(sess, host_in.size());
  DevBuf<float> d_dir(sess, host_dir.size());
  CHECK_COND(d_in.ptr != nullptr && d_dir.ptr != nullptr,
             "device allocation failed");
  CHECK_COND(d_in.upload(host_in, st) && d_dir.upload(host_dir, st),
             "device upload failed");
  for (int32_t mode = 0; mode <= 1; ++mode) {
    OnecatCvecDesc desc{};
    desc.input = d_in.ptr;
    desc.direction = d_dir.ptr;
    desc.row_scales = nullptr;
    desc.num_tokens = num_tokens;
    desc.hidden_size = hidden_size;
    desc.mode = mode;
    desc.scale = 0.0f;
    CHECK_OK(onecat_cvec_apply_fp16(&desc, st));
    std::vector<half> got;
    CHECK_COND(d_in.download(got, st), "device download failed");
    CHECK_COND(got.size() == host_in.size() &&
                   std::memcmp(got.data(), host_in.data(),
                               host_in.size() * sizeof(half)) == 0,
               "scale==0 must be a bit-identical identity");
    // Restore for the next mode.
    CHECK_COND(d_in.upload(host_in, st), "device upload failed");
  }
  return true;
}

bool test_invalid_args(OnecatStream st) {
  OnecatCvecDesc desc{};
  desc.input = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
  desc.direction = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x2000));
  desc.num_tokens = 2;
  desc.hidden_size = 64;
  desc.mode = 1;
  desc.scale = 0.5f;

  OnecatCvecDesc bad = desc;
  bad.mode = 2;
  CHECK_ERR(onecat_cvec_apply_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.mode = -1;
  CHECK_ERR(onecat_cvec_apply_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.num_tokens = 0;
  CHECK_ERR(onecat_cvec_apply_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.hidden_size = 0;
  CHECK_ERR(onecat_cvec_apply_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.input = nullptr;
  CHECK_ERR(onecat_cvec_apply_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.direction = nullptr;
  CHECK_ERR(onecat_cvec_apply_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_cvec_apply_fp16(nullptr, st), ONECAT_ERR_INVALID_ARG);
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA device available for test_cvec.\n");
    return 1;
  }
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK) {
    std::printf("=== 1Cat v2 SM70 cvec Suite on %s (SM %d.%d) ===\n",
                info.name, info.sm_major, info.sm_minor);
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create OnecatSession: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  bool ok = true;
  ok &= test_invalid_args(st);
  ok &= run_case(sess, st, "add uniform", 1, 4, 512, false, 0.3f, 11);
  ok &= run_case(sess, st, "add uniform tail", 1, 3, 257, false, -0.25f, 12);
  ok &= run_case(sess, st, "project uniform", 0, 4, 512, false, 0.3f, 13);
  ok &= run_case(sess, st, "project uniform tail", 0, 3, 257, false, 0.3f, 14);
  ok &= run_case(sess, st, "project uniform large", 0, 2, 1024, false, 0.25f, 15);
  ok &= run_case(sess, st, "add row_scales", 1, 4, 512, true, 0.0f, 16);
  ok &= run_case(sess, st, "project row_scales", 0, 4, 512, true, 0.0f, 17);
  ok &= run_case(sess, st, "project row_scales tail", 0, 1, 64, true, 0.0f, 18);
  ok &= test_scale_zero_identity(sess, st);

  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_cvec FAILED with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("=== ALL CVEC TESTS PASSED ===\n");
  return 0;
}
