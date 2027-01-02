// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Parity suite for Looped-Mistral5 entry kernels
// (loop_entry.cu: onecat_loop_entry_write_fp16 / _read_fp16).
// FP32 CPU reference, tolerance 1e-3 abs/rel on FP16 outputs; identity
// zero-tensor cases must be bit-identical.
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

// FP32 CPU reference for entry write.
std::vector<float> entry_write_ref(const std::vector<half>& h,
                                   const std::vector<float>& a,
                                   const std::vector<float>& norm_s,
                                   const std::vector<float>& gate, int32_t T,
                                   int32_t H, int32_t hc, int32_t rank) {
  std::vector<float> ws(static_cast<size_t>(T) * hc * rank, 0.0f);
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t s = 0; s < hc; ++s) {
      float ss = 0.0f;
      for (int32_t i = 0; i < H; ++i) {
        const float v = __half2float(h[static_cast<size_t>(t) * H + i]);
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(ss / H + kEps);
      for (int32_t r = 0; r < rank; ++r) {
        float dot = 0.0f;
        for (int32_t i = 0; i < H; ++i) {
          const float u = __half2float(h[static_cast<size_t>(t) * H + i]) *
                          inv * norm_s[static_cast<size_t>(s) * H + i];
          dot += u * a[static_cast<size_t>(r) * H + i];
        }
        ws[(static_cast<size_t>(t) * hc + s) * rank + r] = gate[s] * dot;
      }
    }
  }
  return ws;
}

// FP32 CPU reference for entry read (inout copy of h).
std::vector<half> entry_read_ref(const std::vector<half>& h,
                                 const std::vector<float>& b,
                                 const std::vector<float>& ws, int32_t T,
                                 int32_t H, int32_t hc, int32_t rank) {
  std::vector<half> out = h;
  for (int32_t t = 0; t < T; ++t) {
    std::vector<float> v(H, 0.0f);
    for (int32_t i = 0; i < H; ++i) {
      float acc = 0.0f;
      for (int32_t s = 0; s < hc; ++s) {
        float s_acc = 0.0f;
        for (int32_t r = 0; r < rank; ++r) {
          s_acc += ws[(static_cast<size_t>(t) * hc + s) * rank + r] *
                   b[static_cast<size_t>(i) * rank + r];
        }
        acc += s_acc / hc;
      }
      v[i] = acc;
    }
    float ss_h = 0.0f, ss_v = 0.0f;
    for (int32_t i = 0; i < H; ++i) {
      const float x = __half2float(h[static_cast<size_t>(t) * H + i]);
      ss_h += x * x;
      ss_v += v[i] * v[i];
    }
    const float rms_v = std::sqrt(ss_v / H);
    if (rms_v == 0.0f) continue;
    const float scale = std::sqrt(ss_h / H) / rms_v;
    for (int32_t i = 0; i < H; ++i) {
      out[static_cast<size_t>(t) * H + i] = f32_to_h(
          __half2float(h[static_cast<size_t>(t) * H + i]) + v[i] * scale);
    }
  }
  return out;
}

bool test_write(OnecatSession sess, OnecatStream st, int32_t T, int32_t H,
                int32_t hc, int32_t rank, uint32_t seed) {
  auto h = rand_fp16(static_cast<size_t>(T) * H, seed, -1.5f, 1.5f);
  auto a = rand_fp32(static_cast<size_t>(rank) * H, seed + 1, -0.05f, 0.05f);
  auto norm_s = rand_fp32(static_cast<size_t>(hc) * H, seed + 2, 0.5f, 1.5f);
  auto gate = rand_fp32(hc, seed + 3, -1.0f, 1.0f);
  auto ref = entry_write_ref(h, a, norm_s, gate, T, H, hc, rank);
  DevBuf<half> d_h(sess, h.size());
  DevBuf<float> d_a(sess, a.size());
  DevBuf<float> d_ns(sess, norm_s.size());
  DevBuf<float> d_g(sess, gate.size());
  DevBuf<float> d_ws(sess, ref.size());
  CHECK_COND(d_h.ptr && d_a.ptr && d_ns.ptr && d_g.ptr && d_ws.ptr,
             "device allocation failed");
  CHECK_COND(d_h.upload(h, st) && d_a.upload(a, st) && d_ns.upload(norm_s, st) &&
                 d_g.upload(gate, st),
             "device upload failed");
  OnecatLoopEntryWriteDesc desc{};
  desc.hidden = d_h.ptr;
  desc.a = d_a.ptr;
  desc.norm_s = d_ns.ptr;
  desc.gate = d_g.ptr;
  desc.workspace = d_ws.ptr;
  desc.num_tokens = T;
  desc.hidden_size = H;
  desc.hc = hc;
  desc.rank = rank;
  CHECK_OK(onecat_loop_entry_write_fp16(&desc, st));
  std::vector<float> got;
  CHECK_COND(d_ws.download(got, st), "device download failed");
  for (size_t i = 0; i < ref.size(); ++i) {
    CHECK_COND(close_fp32(got[i], ref[i]), "entry_write parity mismatch");
  }
  return true;
}

bool test_read(OnecatSession sess, OnecatStream st, int32_t T, int32_t H,
               int32_t hc, int32_t rank, uint32_t seed) {
  auto h = rand_fp16(static_cast<size_t>(T) * H, seed, -1.5f, 1.5f);
  auto b = rand_fp32(static_cast<size_t>(H) * rank, seed + 1, -0.05f, 0.05f);
  auto ws = rand_fp32(static_cast<size_t>(T) * hc * rank, seed + 2, -0.1f,
                      0.1f);
  auto ref = entry_read_ref(h, b, ws, T, H, hc, rank);
  DevBuf<half> d_h(sess, h.size());
  DevBuf<float> d_b(sess, b.size());
  DevBuf<float> d_ws(sess, ws.size());
  CHECK_COND(d_h.ptr && d_b.ptr && d_ws.ptr, "device allocation failed");
  CHECK_COND(d_h.upload(h, st) && d_b.upload(b, st) && d_ws.upload(ws, st),
             "device upload failed");
  OnecatLoopEntryReadDesc desc{};
  desc.hidden = d_h.ptr;
  desc.b = d_b.ptr;
  desc.workspace = d_ws.ptr;
  desc.num_tokens = T;
  desc.hidden_size = H;
  desc.hc = hc;
  desc.rank = rank;
  CHECK_OK(onecat_loop_entry_read_fp16(&desc, st));
  std::vector<half> got;
  CHECK_COND(d_h.download(got, st), "device download failed");
  for (size_t i = 0; i < ref.size(); ++i) {
    CHECK_COND(close_fp32(__half2float(got[i]), __half2float(ref[i])),
               "entry_read parity mismatch");
  }
  return true;
}

bool test_identity_write_zero_a(OnecatSession sess, OnecatStream st) {
  const int32_t T = 2, H = 128, hc = 3, rank = 8;
  auto h = rand_fp16(static_cast<size_t>(T) * H, 21, -2.0f, 2.0f);
  std::vector<float> a(static_cast<size_t>(rank) * H, 0.0f);
  auto norm_s = rand_fp32(static_cast<size_t>(hc) * H, 22, 0.5f, 1.5f);
  auto gate = rand_fp32(hc, 23, -1.0f, 1.0f);
  DevBuf<half> d_h(sess, h.size());
  DevBuf<float> d_a(sess, a.size());
  DevBuf<float> d_ns(sess, norm_s.size());
  DevBuf<float> d_g(sess, gate.size());
  DevBuf<float> d_ws(sess, static_cast<size_t>(T) * hc * rank);
  CHECK_COND(d_h.ptr && d_a.ptr && d_ns.ptr && d_g.ptr && d_ws.ptr,
             "device allocation failed");
  CHECK_COND(d_h.upload(h, st) && d_a.upload(a, st) &&
                 d_ns.upload(norm_s, st) && d_g.upload(gate, st),
             "device upload failed");
  OnecatLoopEntryWriteDesc desc{};
  desc.hidden = d_h.ptr;
  desc.a = d_a.ptr;
  desc.norm_s = d_ns.ptr;
  desc.gate = d_g.ptr;
  desc.workspace = d_ws.ptr;
  desc.num_tokens = T;
  desc.hidden_size = H;
  desc.hc = hc;
  desc.rank = rank;
  CHECK_OK(onecat_loop_entry_write_fp16(&desc, st));
  std::vector<float> got;
  CHECK_COND(d_ws.download(got, st), "device download failed");
  CHECK_COND(got.size() == a.size() / H * static_cast<size_t>(T) * hc &&
                 std::all_of(got.begin(), got.end(),
                             [](float v) { return v == 0.0f; }),
             "zero a must produce zero workspace");
  return true;
}

bool test_identity_read_zero_workspace(OnecatSession sess, OnecatStream st) {
  const int32_t T = 2, H = 128, hc = 3, rank = 8;
  auto h = rand_fp16(static_cast<size_t>(T) * H, 24, -2.0f, 2.0f);
  auto b = rand_fp32(static_cast<size_t>(H) * rank, 25, -0.1f, 0.1f);
  std::vector<float> ws(static_cast<size_t>(T) * hc * rank, 0.0f);
  DevBuf<half> d_h(sess, h.size());
  DevBuf<float> d_b(sess, b.size());
  DevBuf<float> d_ws(sess, ws.size());
  CHECK_COND(d_h.ptr && d_b.ptr && d_ws.ptr, "device allocation failed");
  CHECK_COND(d_h.upload(h, st) && d_b.upload(b, st) && d_ws.upload(ws, st),
             "device upload failed");
  OnecatLoopEntryReadDesc desc{};
  desc.hidden = d_h.ptr;
  desc.b = d_b.ptr;
  desc.workspace = d_ws.ptr;
  desc.num_tokens = T;
  desc.hidden_size = H;
  desc.hc = hc;
  desc.rank = rank;
  CHECK_OK(onecat_loop_entry_read_fp16(&desc, st));
  std::vector<half> got;
  CHECK_COND(d_h.download(got, st), "device download failed");
  CHECK_COND(std::memcmp(got.data(), h.data(), h.size() * sizeof(half)) == 0,
             "zero workspace must be a bit-identical identity");
  return true;
}

bool test_invalid_args(OnecatStream st) {
  OnecatLoopEntryWriteDesc w{};
  w.hidden = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
  w.a = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
  w.norm_s = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x3000));
  w.gate = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x4000));
  w.workspace = reinterpret_cast<void*>(static_cast<uintptr_t>(0x5000));
  w.num_tokens = 2;
  w.hidden_size = 64;
  w.hc = 3;
  w.rank = 8;
  auto bad = w;
  bad.hidden_size = -1;
  CHECK_ERR(onecat_loop_entry_write_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  bad = w;
  bad.hidden = nullptr;
  CHECK_ERR(onecat_loop_entry_write_fp16(&bad, st), ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_loop_entry_write_fp16(nullptr, st), ONECAT_ERR_INVALID_ARG);

  OnecatLoopEntryReadDesc r{};
  r.hidden = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
  r.b = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
  r.workspace = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x3000));
  r.num_tokens = 2;
  r.hidden_size = 64;
  r.hc = 3;
  r.rank = 8;
  auto bad_r = r;
  bad_r.rank = -1;
  CHECK_ERR(onecat_loop_entry_read_fp16(&bad_r, st), ONECAT_ERR_INVALID_ARG);
  bad_r = r;
  bad_r.b = nullptr;
  CHECK_ERR(onecat_loop_entry_read_fp16(&bad_r, st), ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_loop_entry_read_fp16(nullptr, st), ONECAT_ERR_INVALID_ARG);
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA device available for test_loop_entry.\n");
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
  ok &= test_write(sess, st, 2, 256, 3, 16, 31);
  ok &= test_write(sess, st, 3, 257, 3, 32, 32);
  ok &= test_read(sess, st, 2, 256, 3, 16, 33);
  ok &= test_read(sess, st, 1, 512, 3, 32, 34);
  ok &= test_identity_write_zero_a(sess, st);
  ok &= test_identity_read_zero_workspace(sess, st);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_loop_entry FAILED with %d failure(s).\n",
                 g_failures);
    return 1;
  }
  std::printf("=== ALL LOOP ENTRY TESTS PASSED ===\n");
  return 0;
}
