// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Parity suite for Looped-Mistral5 mixer kernel
// (loop_mixer.cu: onecat_loop_mixer_fp16).
// FP32 CPU reference, tolerance 1e-3 abs/rel on FP16 outputs; identity
// zero-tensor case must be bit-identical.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

constexpr float kEps = 1e-5f;

inline half f32_to_h(float x) { return __float2half_rn(x); }

bool close_fp32(float got, float ref) {
  return std::isfinite(got) &&
         std::fabs(got - ref) <= 1e-3f * (1.0f + std::fabs(ref));
}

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
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool upload(const std::vector<T>& host, OnecatStream st) {
    if (host.empty()) return true;
    return ptr != nullptr &&
           onecat_memcpy_h2d_async(ptr, host.data(), host.size() * sizeof(T),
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
  for (auto& v : out) v = f32_to_h(dist(rng));
  return out;
}

std::vector<float> rand_fp32(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (auto& v : out) v = dist(rng);
  return out;
}

// FP32 CPU reference for the mixer (inout copy of h).
std::vector<half> mixer_ref(const std::vector<half>& h,
                            const std::vector<float>& a,
                            const std::vector<float>& b, int32_t T, int32_t H,
                            int32_t rank) {
  std::vector<half> out = h;
  for (int32_t t = 0; t < T; ++t) {
    float ss_h = 0.0f;
    for (int32_t i = 0; i < H; ++i) {
      const float v = __half2float(h[static_cast<size_t>(t) * H + i]);
      ss_h += v * v;
    }
    const float inv = 1.0f / std::sqrt(ss_h / H + kEps);
    std::vector<float> down(rank, 0.0f);
    for (int32_t r = 0; r < rank; ++r) {
      float dot = 0.0f;
      for (int32_t i = 0; i < H; ++i) {
        dot += __half2float(h[static_cast<size_t>(t) * H + i]) * inv *
               a[static_cast<size_t>(r) * H + i];
      }
      down[r] = dot;
    }
    std::vector<float> delta(H, 0.0f);
    for (int32_t i = 0; i < H; ++i) {
      float acc = 0.0f;
      for (int32_t r = 0; r < rank; ++r) {
        acc += down[r] * b[static_cast<size_t>(i) * rank + r];
      }
      delta[i] = acc;
    }
    float ss_d = 0.0f;
    for (float d : delta) ss_d += d * d;
    const float rms_d = std::sqrt(ss_d / H);
    if (rms_d == 0.0f) continue;
    const float scale = std::sqrt(ss_h / H) / rms_d;
    for (int32_t i = 0; i < H; ++i) {
      out[static_cast<size_t>(t) * H + i] = f32_to_h(
          __half2float(h[static_cast<size_t>(t) * H + i]) + delta[i] * scale);
    }
  }
  return out;
}

bool test_mixer(OnecatSession sess, OnecatStream st, int32_t T, int32_t H,
                int32_t rank, uint32_t seed) {
  auto h = rand_fp16(static_cast<size_t>(T) * H, seed, -1.5f, 1.5f);
  auto a = rand_fp32(static_cast<size_t>(rank) * H, seed + 1, -0.05f, 0.05f);
  auto b = rand_fp32(static_cast<size_t>(H) * rank, seed + 2, -0.05f, 0.05f);
  auto ref = mixer_ref(h, a, b, T, H, rank);
  DevBuf<half> d_h(sess, h.size());
  DevBuf<float> d_a(sess, a.size());
  DevBuf<float> d_b(sess, b.size());
  CHECK_COND(d_h.ptr && d_a.ptr && d_b.ptr, "device allocation failed");
  CHECK_COND(d_h.upload(h, st) && d_a.upload(a, st) && d_b.upload(b, st),
             "device upload failed");
  OnecatLoopMixerDesc desc{};
  desc.hidden = d_h.ptr;
  desc.a = d_a.ptr;
  desc.b = d_b.ptr;
  desc.num_tokens = T;
  desc.hidden_size = H;
  desc.rank = rank;
  CHECK_OK(onecat_loop_mixer_fp16(&desc, st));
  std::vector<half> got;
  CHECK_COND(d_h.download(got, st), "device download failed");
  for (size_t i = 0; i < ref.size(); ++i) {
    CHECK_COND(close_fp32(__half2float(got[i]), __half2float(ref[i])),
               "mixer parity mismatch");
  }
  return true;
}

bool test_identity_zero_a(OnecatSession sess, OnecatStream st) {
  const int32_t T = 2, H = 128, rank = 8;
  auto h = rand_fp16(static_cast<size_t>(T) * H, 41, -2.0f, 2.0f);
  std::vector<float> a(static_cast<size_t>(rank) * H, 0.0f);
  auto b = rand_fp32(static_cast<size_t>(H) * rank, 42, -0.1f, 0.1f);
  DevBuf<half> d_h(sess, h.size());
  DevBuf<float> d_a(sess, a.size());
  DevBuf<float> d_b(sess, b.size());
  CHECK_COND(d_h.ptr && d_a.ptr && d_b.ptr, "device allocation failed");
  CHECK_COND(d_h.upload(h, st) && d_a.upload(a, st) && d_b.upload(b, st),
             "device upload failed");
  OnecatLoopMixerDesc desc{};
  desc.hidden = d_h.ptr;
  desc.a = d_a.ptr;
  desc.b = d_b.ptr;
  desc.num_tokens = T;
  desc.hidden_size = H;
  desc.rank = rank;
  CHECK_OK(onecat_loop_mixer_fp16(&desc, st));
  std::vector<half> got;
  CHECK_COND(d_h.download(got, st), "device download failed");
  CHECK_COND(std::memcmp(got.data(), h.data(), h.size() * sizeof(half)) == 0,
             "zero a must be a bit-identical identity");
  return true;
}

bool test_invalid_args(OnecatStream st) {
  OnecatLoopMixerDesc desc{};
  desc.hidden = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
  desc.a = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
  desc.b = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x3000));
  desc.num_tokens = 2;
  desc.hidden_size = 64;
  desc.rank = 8;
  auto bad = desc;
  bad.hidden_size = -1;
  CHECK_ERR(onecat_loop_mixer_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.rank = 257;
  CHECK_ERR(onecat_loop_mixer_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = desc;
  bad.hidden = nullptr;
  CHECK_ERR(onecat_loop_mixer_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_loop_mixer_fp16(nullptr, st), ONECAT_ERR_INVALID_ARG);
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA device available for test_loop_mixer.\n");
    return 1;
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
  ok &= test_mixer(sess, st, 2, 256, 16, 51);
  ok &= test_mixer(sess, st, 3, 257, 32, 52);
  ok &= test_mixer(sess, st, 1, 512, 128, 53);
  ok &= test_identity_zero_a(sess, st);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_loop_mixer FAILED with %d failure(s).\n",
                 g_failures);
    return 1;
  }
  std::printf("=== ALL LOOP MIXER TESTS PASSED ===\n");
  return 0;
}
