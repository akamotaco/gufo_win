// FITQ ROCm/HIP kernels for AMD gfx11 wave32 (Strix Halo gfx1151) — Gemma 4.
// Implements §6.2–§6.3 branchless lookup-free trellis decoding with wave32
// __shfl coalesced tile loading, §7 Hadamard rotations (zero-LDS register
// Wht64 / Wht128 / Wht256), §9.3 signed A8 int8*int8 dot products via
// v_dot4_i32_i8 (decode) and RDNA3 matrix-core v_wmma_i32_16x16x16_iu8_w32
// (BN=64 prefill) with fused Gemma 4 GeGLU epilogue and 64/128-row output
// blocks.
#include "fitq/rocm/fitq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gufo::ext::gemma4_fitq::rocm {
namespace {

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

__device__ __forceinline__ std::uint32_t XorLane16U32(std::uint32_t v) {
  const int x = static_cast<int>(v);
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xFEDCBA98U, false, false));
}

__device__ __constant__ std::uint32_t kDevSyavK[4] = {
    0x229C08B7U, 0x1721C301U, 0x1CBE79B1U, 0xEF93FDEDU};
__device__ __constant__ std::uint32_t kDevK0[4] = {
    0xA4B0A0D3U, 0x56A38BFBU, 0x67BC822DU, 0xED744423U};
__device__ __constant__ std::uint32_t kDevK1[4] = {
    0xCA260199U, 0xE0A3BAE7U, 0x30541CA5U, 0x6764AA37U};

__device__ __forceinline__ float GeluTanhMul(float x, float u) {
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
  constexpr float kCoefA = 0.044715F;
  return 0.5F * x *
         (1.0F + tanhf(kSqrt2OverPi * x * (1.0F + kCoefA * x * x))) * u;
}

// ---- Wave32 DPP Walsh-Hadamard transforms (64 & 128-point in registers) ----

template <int M>
__device__ __forceinline__ float XorLane(float v) {
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210U, 0xFEDCBA98U, false, false));
  } else {
    return __int_as_float(
        __builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, false));
  }
}

template <int M>
__device__ __forceinline__ void WhtStage(float v[4], int lane) {
  const float sign = (lane & M) ? -1.0F : 1.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __builtin_fmaf(v[i], sign, XorLane<M>(v[i]));
}

/// Unnormalized 64-point WHT inside each 16-lane half-wave (lanes 0..15 and
/// lanes 16..31 run two completely independent 64-point WHTs in parallel).
__device__ __forceinline__ void Wht64(float v[4]) {
  const int lane = threadIdx.x & 31;
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
  WhtStage<1>(v, lane);
  WhtStage<2>(v, lane);
  WhtStage<4>(v, lane);
  WhtStage<8>(v, lane);
}

/// Unnormalized 128-point WHT of a wave's 4 values/lane (lane l holds 4l..4l+3).
__device__ __forceinline__ void Wht128(float v[4]) {
  Wht64(v);
  WhtStage<16>(v, threadIdx.x & 31);
}

__device__ __forceinline__ float SignFactor(const std::uint32_t* sign_bits,
                                            std::uint32_t idx) {
  const std::uint32_t bit = (sign_bits[idx >> 5] >> (idx & 31U)) & 1U;
  return bit ? -1.0F : 1.0F;
}

__device__ __forceinline__ std::int32_t Sdot4(std::uint32_t q_s8,
                                              std::uint32_t a_s8,
                                              std::int32_t acc) {
  return __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(q_s8), true,
                                 static_cast<std::int32_t>(a_s8), acc, false);
}

// ---- Wave32 16-lane half-wave coalesced shuffle helpers ----

__device__ __forceinline__ std::uint32_t ShflTile(std::uint32_t v, int src_r,
                                                  int half_base) {
  return __shfl(v, half_base | src_r, 32);
}

__device__ __forceinline__ std::uint32_t Fetch24(std::uint32_t u0,
                                                 std::uint32_t u1, int idx,
                                                 int half_base) {
  const std::uint32_t v0 = ShflTile(u0, idx & 15, half_base);
  const std::uint32_t v1 = ShflTile(u1, idx & 7, half_base);
  return (idx < 16) ? v0 : v1;
}

__device__ __forceinline__ std::uint32_t Fetch20(std::uint32_t u0,
                                                 std::uint32_t u1, int idx,
                                                 int half_base) {
  const std::uint32_t v0 = ShflTile(u0, idx & 15, half_base);
  const std::uint32_t v1 = ShflTile(u1, idx & 3, half_base);
  return (idx < 16) ? v0 : v1;
}

__device__ __forceinline__ std::uint32_t DevSyav(std::uint32_t x, int phase) {
  const std::uint32_t r1 = x * kDevSyavK[phase];
  const std::uint32_t y = r1 & 0x87878787U;
  return (y + (y << 4)) + r1;
}

__device__ __forceinline__ std::uint32_t DevCoarseQ2(std::uint32_t x,
                                                     int phase) {
  const std::uint32_t a = x * kDevK0[phase];
  return (a & 0x0F0F0F0FU) + ((a >> 4) & 0x0F0F0F0FU);
}

__device__ __forceinline__ std::uint32_t DevCoarseQ3(std::uint32_t x,
                                                     int phase) {
  const std::uint32_t a = x * kDevK0[phase];
  const std::uint32_t b = x * kDevK1[phase];
  return (a & 0x0F0F0F0FU) + ((a >> 4) & 0x0F0F0F0FU) + (b & 0x0F0F0F0FU);
}

template <int Code>
__device__ __forceinline__ void DecodeTileRowS8(
    const std::uint32_t* __restrict__ w, int r, int half_base,
    std::uint32_t q_out[4]) {
  if constexpr (Code == 0) {
    const std::uint32_t w0 = w[r];
    const std::uint32_t wm1 = ShflTile(w0, (r + 15) & 15, half_base);
    q_out[0] = DevSyav((wm1 << 8) | (w0 >> 24), 0) ^ 0x80808080U;
    q_out[1] = DevSyav((wm1 << 16) | (w0 >> 16), 1) ^ 0x80808080U;
    q_out[2] = DevSyav((wm1 << 24) | (w0 >> 8), 2) ^ 0x80808080U;
    q_out[3] = DevSyav(w0, 3) ^ 0x80808080U;
  } else if constexpr (Code == 1) {
    const std::uint32_t u0 = w[r];
    const std::uint32_t u1 = (r < 4) ? w[16 + r] : 0U;
    const int t0 = r * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int s0 = (t0 + s + 1) * 10 - 32;
      if (s0 < 0)
        s0 += 640;
      const int j = s0 >> 5;
      const int off = s0 & 31;
      const int j1 = (j + 1 == 20) ? 0 : (j + 1);
      const std::uint32_t hi = Fetch20(u0, u1, j, half_base);
      const std::uint32_t lo = Fetch20(u0, u1, j1, half_base);
      const std::uint32_t x =
          (off == 0) ? hi : ((hi << off) | (lo >> (32 - off)));
      q_out[s] = DevSyav(x, s) ^ 0x80808080U;
    }
  } else if constexpr (Code == 2) {
    const std::uint32_t u0 = w[r];
    const std::uint32_t u1 = (r < 8) ? w[16 + r] : 0U;
    const int g = r >> 1;
    const bool odd = (r & 1) != 0;
    const int ia = odd ? (3 * g) : ((g == 0) ? 23 : (3 * g - 1));
    const int ib = odd ? (3 * g + 1) : (3 * g);
    const int ic = odd ? (3 * g + 2) : (3 * g + 1);
    const std::uint32_t a = Fetch24(u0, u1, ia, half_base);
    const std::uint32_t b = Fetch24(u0, u1, ib, half_base);
    const std::uint32_t c = Fetch24(u0, u1, ic, half_base);
    std::uint32_t xs[4];
    if (!odd) {
      xs[0] = (a << 12) | (b >> 20);
      xs[1] = (a << 24) | (b >> 8);
      xs[2] = (b << 4) | (c >> 28);
      xs[3] = (b << 16) | (c >> 16);
    } else {
      xs[0] = (a << 28) | (b >> 4);
      xs[1] = (b << 8) | (c >> 24);
      xs[2] = (b << 20) | (c >> 12);
      xs[3] = c;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
      q_out[s] = DevSyav(xs[s], s) ^ 0x80808080U;
  } else if constexpr (Code == 3) {
    const std::uint32_t u0 = (r < 12) ? w[r] : 0U;
    const std::uint32_t fw = w[12 + r];
    const int g = r >> 2;
    const int m = r & 3;
    const int base = 3 * g;
    const int ia = (m == 0) ? ((base == 0) ? 11 : (base - 1)) : base;
    const int ib = (m == 0) ? base : (base + 1);
    const int ic = base + 2;
    const std::uint32_t a = ShflTile(u0, ia, half_base);
    const std::uint32_t b = ShflTile(u0, ib, half_base);
    const std::uint32_t c = ShflTile(u0, ic, half_base);
    std::uint32_t xs[4];
    if (m == 0) {
      xs[0] = ((a & 0x3FFFFU) << 6) | (b >> 26);
      xs[1] = ((a & 0xFFFU) << 12) | (b >> 20);
      xs[2] = ((a & 0x3FU) << 18) | (b >> 14);
      xs[3] = b >> 8;
    } else if (m == 1) {
      xs[0] = (a >> 2) & 0xFFFFFFU;
      xs[1] = ((a & 0xFFFFFU) << 4) | (b >> 28);
      xs[2] = ((a & 0x3FFFU) << 10) | (b >> 22);
      xs[3] = ((a & 0xFFU) << 16) | (b >> 16);
    } else if (m == 2) {
      xs[0] = ((a & 0x3U) << 22) | (b >> 10);
      xs[1] = (b >> 4) & 0xFFFFFFU;
      xs[2] = ((b & 0x3FFFFFU) << 2) | (c >> 30);
      xs[3] = ((b & 0xFFFFU) << 8) | (c >> 24);
    } else {
      xs[0] = ((b & 0x3FFU) << 14) | (c >> 18);
      xs[1] = ((b & 0xFU) << 20) | (c >> 12);
      xs[2] = (c >> 6) & 0xFFFFFFU;
      xs[3] = c & 0xFFFFFFU;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ2(xs[s], s);
      const std::uint32_t fv = (fw >> (2 * s)) & 0x03030303U;
      q_out[s] = cv + (fv << 2);
    }
  } else if constexpr (Code == 4) {
    const std::uint32_t w0 = w[r];
    const std::uint32_t fw = w[16 + r];
    const std::uint32_t wm1 = ShflTile(w0, (r + 15) & 15, half_base);
    const std::uint32_t xs[4] = {
        (wm1 << 8) | (w0 >> 24), (wm1 << 16) | (w0 >> 16),
        (wm1 << 24) | (w0 >> 8), w0};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ3(xs[s], s);
      const std::uint32_t fv = (fw >> (2 * s)) & 0x03030303U;
      q_out[s] = cv + (fv << 2);
    }
  } else if constexpr (Code == 5) {
    const std::uint32_t w0 = w[r];
    const std::uint32_t f0 = w[16 + r];
    const std::uint32_t f1 = (r < 8) ? w[32 + r] : 0U;
    const std::uint32_t wm1 = ShflTile(w0, (r + 15) & 15, half_base);
    const std::uint32_t xs[4] = {
        (wm1 << 8) | (w0 >> 24), (wm1 << 16) | (w0 >> 16),
        (wm1 << 24) | (w0 >> 8), w0};
    const int g = r >> 1;
    const std::uint32_t u0 = Fetch24(f0, f1, 3 * g + 0, half_base);
    const std::uint32_t u1 = Fetch24(f0, f1, 3 * g + 1, half_base);
    const std::uint32_t u2 = Fetch24(f0, f1, 3 * g + 2, half_base);
    std::uint32_t fvs[4];
    if ((r & 1) == 0) {
      fvs[0] = u0 & 0x07070707U;
      fvs[1] = (u0 >> 3) & 0x07070707U;
      fvs[2] = u1 & 0x07070707U;
      fvs[3] = (u1 >> 3) & 0x07070707U;
    } else {
      fvs[0] = u2 & 0x07070707U;
      fvs[1] = (u2 >> 3) & 0x07070707U;
      fvs[2] = ((u0 >> 6) & 0x03030303U) | ((u1 >> 4) & 0x04040404U);
      fvs[3] = ((u1 >> 7) & 0x01010101U) | ((u2 >> 5) & 0x06060606U);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ3(xs[s], s);
      q_out[s] = ((cv << 2) + 7U * fvs[s]) ^ 0x80808080U;
    }
  } else {
    const std::uint32_t w0 = w[r];
    const uint2 fw = reinterpret_cast<const uint2*>(w + 16)[r];
    const std::uint32_t wm1 = ShflTile(w0, (r + 15) & 15, half_base);
    const std::uint32_t xs[4] = {
        (wm1 << 8) | (w0 >> 24), (wm1 << 16) | (w0 >> 16),
        (wm1 << 24) | (w0 >> 8), w0};
    const std::uint32_t fvs[4] = {
        fw.x & 0x0F0F0F0FU, (fw.x >> 4) & 0x0F0F0F0FU,
        fw.y & 0x0F0F0F0FU, (fw.y >> 4) & 0x0F0F0F0FU};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ3(xs[s], s);
      q_out[s] = ((cv << 2) + 3U * fvs[s]) ^ 0x80808080U;
    }
  }
}

__device__ __forceinline__ float LoadInputF32(const float* p, std::uint32_t i) {
  return p[i];
}
__device__ __forceinline__ float LoadInputF32(const __half* p, std::uint32_t i) {
  return __half2float(p[i]);
}

__device__ __forceinline__ float4 LoadVec4F32(const float* row, int idx4) {
  return reinterpret_cast<const float4*>(row)[idx4];
}
__device__ __forceinline__ float4 LoadVec4F32(const __half* row, int idx4) {
  const uint2 raw = reinterpret_cast<const uint2*>(row)[idx4];
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

// ---- Kernel 1a: Zero-LDS register-only rot_in=64 A8 quantization ----
// 4 waves (128 threads) per block, 1 wave per row. Each 16-lane half-wave runs
// independent 64-point WHTs in registers. Covers Gemma 4 26B down K=704 (11
// blocks of 64 => MaxHalfBlocks=6).
template <typename InT, int MaxHalfBlocks>
__global__ __launch_bounds__(128) void FitqRotateQuantizeA8Rot64Kernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    const std::int32_t* __restrict__ ids, std::uint32_t rows, std::uint32_t K,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half_id = lane >> 4;
  const int sub_lane = lane & 15;
  const std::uint32_t row = blockIdx.x * 4U + static_cast<std::uint32_t>(wave);
  if (row >= rows)
    return;

  const std::uint32_t n_blocks = K >> 6;
  const InT* x_row = x + static_cast<std::size_t>(row) * K;
  const std::uint32_t sig_stride = (K + 31U) >> 5;
  const std::uint32_t sig_idx =
      (ids != nullptr) ? static_cast<std::uint32_t>(ids[row]) : 0U;
  const std::uint32_t* sig =
      sign_in + static_cast<std::size_t>(sig_idx) * sig_stride;

  constexpr float kInvSqrt64 = 0.125F;
  float r_v[MaxHalfBlocks][4];
  float local_max = 0.0F;
#pragma unroll
  for (int it = 0; it < MaxHalfBlocks; ++it) {
    const std::uint32_t b =
        static_cast<std::uint32_t>(it * 2 + half_id);
    if (b < n_blocks) {
      const float4 f = LoadVec4F32(x_row, static_cast<int>(b * 16U) + sub_lane);
      const std::uint32_t col0 =
          b * 64U + static_cast<std::uint32_t>(sub_lane) * 4U;
      const std::uint32_t sw = sig[col0 >> 5];
      const std::uint32_t sb = col0 & 31U;
      float v[4];
      v[0] = ((sw >> (sb + 0U)) & 1U) ? -f.x : f.x;
      v[1] = ((sw >> (sb + 1U)) & 1U) ? -f.y : f.y;
      v[2] = ((sw >> (sb + 2U)) & 1U) ? -f.z : f.z;
      v[3] = ((sw >> (sb + 3U)) & 1U) ? -f.w : f.w;
      Wht64(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float r = v[i] * kInvSqrt64;
        r_v[it][i] = r;
        local_max = fmaxf(local_max, fabsf(r));
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  const float amax = fmaxf(local_max, 1e-8F);
  const float inv_s = 127.0F / amax;

  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(row) * K);
  std::int32_t local_sum = 0;
#pragma unroll
  for (int it = 0; it < MaxHalfBlocks; ++it) {
    const std::uint32_t b =
        static_cast<std::uint32_t>(it * 2 + half_id);
    if (b < n_blocks) {
      std::uint32_t packed = 0U;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(r_v[it][i] * inv_s);
        q = max(-127, min(127, q));
        local_sum += q;
        packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q))
                  << (8 * i);
      }
      dst_u32[b * 16U + static_cast<std::uint32_t>(sub_lane)] = packed;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0) {
    act_scale[row] = amax / 127.0F;
    act_sum[row] = local_sum;
  }
}

// ---- Kernel 1b: Fast register-only rot_in=128 A8 quantization ----
template <typename InT, int MaxBlocks>
__global__ __launch_bounds__(128) void FitqRotateQuantizeA8Rot128Kernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    const std::int32_t* __restrict__ ids, std::uint32_t rows, std::uint32_t K,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint32_t row = blockIdx.x * 4U + static_cast<std::uint32_t>(wave);
  if (row >= rows)
    return;

  const std::uint32_t n_blocks = K >> 7;
  const InT* x_row = x + static_cast<std::size_t>(row) * K;
  const std::uint32_t sig_stride = (K + 31U) >> 5;
  const std::uint32_t sig_idx =
      (ids != nullptr) ? static_cast<std::uint32_t>(ids[row]) : 0U;
  const std::uint32_t* sig =
      sign_in + static_cast<std::size_t>(sig_idx) * sig_stride;

  const float inv_sqrt = 1.0F / sqrtf(128.0F);
  float r_v[MaxBlocks][4];
  float local_max = 0.0F;
#pragma unroll
  for (int b = 0; b < MaxBlocks; ++b) {
    if (static_cast<std::uint32_t>(b) < n_blocks) {
      const float4 f = LoadVec4F32(x_row, b * 32 + lane);
      const std::uint32_t col0 =
          static_cast<std::uint32_t>(b) * 128U +
          static_cast<std::uint32_t>(lane) * 4U;
      const std::uint32_t sw = sig[col0 >> 5];
      const std::uint32_t sb = col0 & 31U;
      float v[4];
      v[0] = ((sw >> (sb + 0U)) & 1U) ? -f.x : f.x;
      v[1] = ((sw >> (sb + 1U)) & 1U) ? -f.y : f.y;
      v[2] = ((sw >> (sb + 2U)) & 1U) ? -f.z : f.z;
      v[3] = ((sw >> (sb + 3U)) & 1U) ? -f.w : f.w;
      Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float r = v[i] * inv_sqrt;
        r_v[b][i] = r;
        local_max = fmaxf(local_max, fabsf(r));
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  const float amax = fmaxf(local_max, 1e-8F);
  const float inv_s = 127.0F / amax;

  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(row) * K);
  std::int32_t local_sum = 0;
#pragma unroll
  for (int b = 0; b < MaxBlocks; ++b) {
    if (static_cast<std::uint32_t>(b) < n_blocks) {
      std::uint32_t packed = 0U;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(r_v[b][i] * inv_s);
        q = max(-127, min(127, q));
        local_sum += q;
        packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q))
                  << (8 * i);
      }
      dst_u32[b * 32 + lane] = packed;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0) {
    act_scale[row] = amax / 127.0F;
    act_sum[row] = local_sum;
  }
}

// ---- Kernel 1c: Fast 256-thread register Wht256 A8 quantization ----
// 8 waves per row, each wave transforms 256-element blocks via 2x Wht128 +
// Sylvester butterfly in registers (only 64 B LDS for cross-wave max/sum).
// Covers Gemma 4 26B gate_up K=2816 (11 blocks of 256) and all K%256==0 <=4096.
template <typename InT>
__global__ __launch_bounds__(256) void FitqRotateQuantizeA8Rot256Kernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    const std::int32_t* __restrict__ ids, std::uint32_t K,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint32_t n_blocks = K >> 8;

  const InT* x_row = x + static_cast<std::size_t>(row) * K;
  const std::uint32_t sig_stride = (K + 31U) >> 5;
  const std::uint32_t sig_idx =
      (ids != nullptr) ? static_cast<std::uint32_t>(ids[row]) : 0U;
  const std::uint32_t* sig =
      sign_in + static_cast<std::size_t>(sig_idx) * sig_stride;

  __shared__ float s_max[8];
  __shared__ std::int32_t s_sum[8];

  constexpr float kInvSqrt256 = 0.0625F;
  float r_lo[2][4];
  float r_hi[2][4];
  float local_max = 0.0F;

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const std::uint32_t b = static_cast<std::uint32_t>(it * 8 + wave);
    if (b < n_blocks) {
      const std::uint32_t col_lo =
          b * 256U + static_cast<std::uint32_t>(lane) * 4U;
      const std::uint32_t col_hi = col_lo + 128U;
      const float4 f0 = LoadVec4F32(x_row, static_cast<int>(col_lo >> 2));
      const float4 f1 = LoadVec4F32(x_row, static_cast<int>(col_hi >> 2));
      const std::uint32_t sw0 = sig[col_lo >> 5];
      const std::uint32_t sb0 = col_lo & 31U;
      const std::uint32_t sw1 = sig[col_hi >> 5];
      const std::uint32_t sb1 = col_hi & 31U;
      float a[4], bv[4];
      a[0] = ((sw0 >> (sb0 + 0U)) & 1U) ? -f0.x : f0.x;
      a[1] = ((sw0 >> (sb0 + 1U)) & 1U) ? -f0.y : f0.y;
      a[2] = ((sw0 >> (sb0 + 2U)) & 1U) ? -f0.z : f0.z;
      a[3] = ((sw0 >> (sb0 + 3U)) & 1U) ? -f0.w : f0.w;
      bv[0] = ((sw1 >> (sb1 + 0U)) & 1U) ? -f1.x : f1.x;
      bv[1] = ((sw1 >> (sb1 + 1U)) & 1U) ? -f1.y : f1.y;
      bv[2] = ((sw1 >> (sb1 + 2U)) & 1U) ? -f1.z : f1.z;
      bv[3] = ((sw1 >> (sb1 + 3U)) & 1U) ? -f1.w : f1.w;
      Wht128(a);
      Wht128(bv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float o0 = (a[i] + bv[i]) * kInvSqrt256;
        const float o1 = (a[i] - bv[i]) * kInvSqrt256;
        r_lo[it][i] = o0;
        r_hi[it][i] = o1;
        local_max = fmaxf(local_max, fmaxf(fabsf(o0), fabsf(o1)));
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  if (wave == 0) {
    float wm = (lane < 8) ? s_max[lane] : 0.0F;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      wm = fmaxf(wm, __shfl_xor(wm, off, 32));
    if (lane == 0)
      s_max[0] = fmaxf(wm, 1e-8F);
  }
  __syncthreads();

  const float amax = s_max[0];
  const float inv_s = 127.0F / amax;

  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(row) * K);
  std::int32_t local_sum = 0;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const std::uint32_t b = static_cast<std::uint32_t>(it * 8 + wave);
    if (b < n_blocks) {
      std::uint32_t p0 = 0U, p1 = 0U;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int q0 = max(-127, min(127, __float2int_rn(r_lo[it][i] * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(r_hi[it][i] * inv_s)));
        local_sum += q0 + q1;
        p0 |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))
              << (8 * i);
        p1 |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1))
              << (8 * i);
      }
      dst_u32[b * 64U + static_cast<std::uint32_t>(lane)] = p0;
      dst_u32[b * 64U + 32U + static_cast<std::uint32_t>(lane)] = p1;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0)
    s_sum[wave] = local_sum;
  __syncthreads();
  if (wave == 0) {
    std::int32_t ws = (lane < 8) ? s_sum[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      ws += __shfl_xor(ws, off, 32);
    if (lane == 0) {
      act_scale[row] = amax / 127.0F;
      act_sum[row] = ws;
    }
  }
}

// ---- Kernel 1d: General Input Hadamard rotation + dynamic A8 quantization ----
template <typename InT>
__global__ __launch_bounds__(128) void FitqRotateQuantizeA8Kernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    const std::int32_t* __restrict__ ids, std::uint32_t K, std::uint32_t rot_in,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const InT* x_row = x + static_cast<std::size_t>(row) * K;
  const std::uint32_t* sig = nullptr;
  if (rot_in > 1U) {
    const std::uint32_t sig_stride = (K + 31U) >> 5;
    const std::uint32_t sig_idx =
        (ids != nullptr) ? static_cast<std::uint32_t>(ids[row]) : 0U;
    sig = sign_in + static_cast<std::size_t>(sig_idx) * sig_stride;
  }

  __shared__ float s_x[4096];
  __shared__ float s_max[4];
  __shared__ std::int32_t s_sum[4];

  float local_max = 0.0F;
  for (std::uint32_t c = tid; c < K; c += 128U) {
    const float raw = LoadInputF32(x_row, c);
    s_x[c] = (rot_in > 1U) ? (raw * SignFactor(sig, c)) : raw;
  }
  __syncthreads();
  if (rot_in > 1U) {
    const float inv_sqrt = 1.0F / sqrtf(static_cast<float>(rot_in));
    const std::uint32_t half_b = rot_in >> 1;
    for (std::uint32_t base = 0; base < K; base += rot_in) {
      for (std::uint32_t h = 1; h < rot_in; h <<= 1) {
        for (std::uint32_t idx = tid; idx < half_b; idx += 128U) {
          const std::uint32_t grp = idx / h;
          const std::uint32_t j = idx - grp * h;
          const std::uint32_t p = base + grp * (h << 1) + j;
          const float a = s_x[p];
          const float b = s_x[p + h];
          s_x[p] = a + b;
          s_x[p + h] = a - b;
        }
        __syncthreads();
      }
    }
    for (std::uint32_t c = tid; c < K; c += 128U) {
      const float r = s_x[c] * inv_sqrt;
      s_x[c] = r;
      local_max = fmaxf(local_max, fabsf(r));
    }
  } else {
    for (std::uint32_t c = tid; c < K; c += 128U)
      local_max = fmaxf(local_max, fabsf(s_x[c]));
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  amax = fmaxf(amax, 1e-8F);
  const float inv_s = 127.0F / amax;

  std::int8_t* dst = act_i8 + static_cast<std::size_t>(row) * K;
  std::int32_t local_sum = 0;
  for (std::uint32_t c = tid; c < K; c += 128U) {
    int q = __float2int_rn(s_x[c] * inv_s);
    q = max(-127, min(127, q));
    dst[c] = static_cast<std::int8_t>(q);
    local_sum += q;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0)
    s_sum[wave] = local_sum;
  __syncthreads();
  if (tid == 0) {
    act_scale[row] = amax / 127.0F;
    act_sum[row] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  }
}

// ---- Dot-product accumulators ----

template <int Code, int W>
__device__ __forceinline__ std::int32_t AccumulateRowSingle(
    const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t* __restrict__ s_a, std::uint32_t ti, int r,
    int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride) {
  std::int32_t acc = 0;
  const std::uint64_t row_tile_base = static_cast<std::uint64_t>(ti) * nt_k;
  for (std::uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
    const std::uint32_t* tw =
        expert_streams + (row_tile_base + tj) * static_cast<std::uint64_t>(W);
    std::uint32_t q[4];
    DecodeTileRowS8<Code>(tw, r, half_base, q);
    const std::uint32_t* a = s_a + tj * 4U;
    acc = Sdot4(q[0], a[0], acc);
    acc = Sdot4(q[1], a[1], acc);
    acc = Sdot4(q[2], a[2], acc);
    acc = Sdot4(q[3], a[3], acc);
  }
  return acc;
}

__device__ __forceinline__ std::int32_t DispatchAccumulateSingle(
    std::uint8_t code, const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t* __restrict__ s_a, std::uint32_t ti, int r,
    int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride) {
  switch (code) {
    case 4: return AccumulateRowSingle<4, 32>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 5: return AccumulateRowSingle<5, 40>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 3: return AccumulateRowSingle<3, 28>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 6: return AccumulateRowSingle<6, 48>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 2: return AccumulateRowSingle<2, 24>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 1: return AccumulateRowSingle<1, 20>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    default: return AccumulateRowSingle<0, 16>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
  }
}

// ---- Inverse output rotations (64-point half-wave & 128-point wave) ----

/// In-place 64-point inverse output rotation by one 16-lane half-wave.
/// Both halves of a 32-lane wave can call this simultaneously on two different
/// 64-element buffers (e.g. gate[64] in half 0 and up[64] in half 1).
__device__ __forceinline__ void UnrotateOut64HalfWave(
    float* __restrict__ s_buf, const std::uint32_t* __restrict__ out_signs,
    std::uint32_t row_base, std::uint32_t rot_out, int sub_lane) {
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = s_buf[sub_lane * 4 + i];
  if (rot_out == 64U) {
    constexpr float kInvSqrt64 = 0.125F;
    Wht64(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= kInvSqrt64 * SignFactor(out_signs, row_base + sub_lane * 4 + i);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    s_buf[sub_lane * 4 + i] = v[i];
}

/// In-place 128-point (or 2x 64-point) inverse output rotation by one wave.
__device__ __forceinline__ void UnrotateOut128Wave(
    float* __restrict__ s_buf, const std::uint32_t* __restrict__ out_signs,
    std::uint32_t row_base, std::uint32_t rot_out, int lane) {
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = s_buf[lane * 4 + i];
  if (rot_out == 128U) {
    const float inv_sqrt = 1.0F / sqrtf(128.0F);
    Wht128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= inv_sqrt * SignFactor(out_signs, row_base + lane * 4 + i);
  } else if (rot_out == 64U) {
    constexpr float kInvSqrt64 = 0.125F;
    Wht64(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= kInvSqrt64 * SignFactor(out_signs, row_base + lane * 4 + i);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    s_buf[lane * 4 + i] = v[i];
}

// ---- Kernel 2a: Decode gate_up (64-row block) + R_out^-1 + GeGLU ----
// Grid: (half_n / 64, slots), Block: 256 threads (4 K-splits x 64 rows).
// Gemma 4 26B: half_n=704 (11 blocks), K=2816 (176 K-tiles), rot_out=64.
__global__ __launch_bounds__(256) void FitqMoeGateUpGeGluDecode64Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, std::uint32_t used,
    float* __restrict__ out_gate, float* __restrict__ out_up) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::uint32_t tok = slot / used;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ std::int32_t s_acc_g[256];
  __shared__ std::int32_t s_acc_u[256];
  __shared__ float s_g[64];
  __shared__ float s_u[64];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(tok) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 256U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 64) {
      const std::size_t idx =
          static_cast<std::size_t>(slot) * half_n + blk * 64U + tid;
      out_gate[idx] = 0.0F;
      if (out_up != nullptr)
        out_up[idx] = 0.0F;
    }
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 63;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 6);
  const std::uint32_t ti_g = blk * 4U + static_cast<std::uint32_t>(row_local >> 4);
  const std::uint32_t ti_u = (half_n >> 4) + ti_g;
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  s_acc_g[tid] = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti_g, r_in_tile, half_base, nt_k, ks, 4U);
  s_acc_u[tid] = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti_u, r_in_tile, half_base, nt_k, ks, 4U);
  __syncthreads();

  if (tid < 64) {
    const float sc = act_scale[tok] * d.unit;
    const float c_term = d.c_shift * static_cast<float>(act_sum[tok]);
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t rg = blk * 64U + static_cast<std::uint32_t>(tid);
    const std::uint32_t ru = half_n + rg;
    const float tot_g = static_cast<float>(
        s_acc_g[tid] + s_acc_g[tid + 64] + s_acc_g[tid + 128] +
        s_acc_g[tid + 192]);
    const float tot_u = static_cast<float>(
        s_acc_u[tid] + s_acc_u[tid + 64] + s_acc_u[tid + 128] +
        s_acc_u[tid + 192]);
    s_g[tid] = (tot_g - c_term) * sc * __half2float(sr_e[rg]);
    s_u[tid] = (tot_u - c_term) * sc * __half2float(sr_e[ru]);
  }
  __syncthreads();

  // Wave 0 unrotates gate[0..63] (lanes 0..15) and up[0..63] (lanes 16..31).
  if (tid < 32) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    const int half_id = tid >> 4;
    const int sub_lane = tid & 15;
    float* buf = (half_id == 0) ? s_g : s_u;
    const std::uint32_t row_base =
        (half_id == 0) ? (blk * 64U) : (half_n + blk * 64U);
    UnrotateOut64HalfWave(buf, os_e, row_base, st.rot_out, sub_lane);
  }
  __syncthreads();

  if (tid < 64) {
    const float g = s_g[tid];
    const float u = s_u[tid];
    const std::size_t idx =
        static_cast<std::size_t>(slot) * half_n + blk * 64U + tid;
    if (out_up == nullptr) {
      out_gate[idx] = GeluTanhMul(g, u);
    } else {
      out_gate[idx] = g;
      out_up[idx] = u;
    }
  }
}

// ---- Kernel 2b: Decode gate_up (128-row block) + R_out^-1 + GeGLU ----
__global__ __launch_bounds__(512) void FitqMoeGateUpGeGluDecode128Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, std::uint32_t used,
    float* __restrict__ out_gate, float* __restrict__ out_up) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::uint32_t tok = slot / used;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ std::int32_t s_acc_g[512];
  __shared__ std::int32_t s_acc_u[512];
  __shared__ float s_g[128];
  __shared__ float s_u[128];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(tok) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 512U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 128) {
      const std::size_t idx =
          static_cast<std::size_t>(slot) * half_n + blk * 128U + tid;
      out_gate[idx] = 0.0F;
      if (out_up != nullptr)
        out_up[idx] = 0.0F;
    }
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti_g = blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const std::uint32_t ti_u = (half_n >> 4) + ti_g;
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  s_acc_g[tid] = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti_g, r_in_tile, half_base, nt_k, ks, 4U);
  s_acc_u[tid] = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti_u, r_in_tile, half_base, nt_k, ks, 4U);
  __syncthreads();

  if (tid < 128) {
    const float sc = act_scale[tok] * d.unit;
    const float c_term = d.c_shift * static_cast<float>(act_sum[tok]);
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t rg = blk * 128U + static_cast<std::uint32_t>(tid);
    const std::uint32_t ru = half_n + rg;
    const float tot_g = static_cast<float>(
        s_acc_g[tid] + s_acc_g[tid + 128] + s_acc_g[tid + 256] +
        s_acc_g[tid + 384]);
    const float tot_u = static_cast<float>(
        s_acc_u[tid] + s_acc_u[tid + 128] + s_acc_u[tid + 256] +
        s_acc_u[tid + 384]);
    s_g[tid] = (tot_g - c_term) * sc * __half2float(sr_e[rg]);
    s_u[tid] = (tot_u - c_term) * sc * __half2float(sr_e[ru]);
  }
  __syncthreads();

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;
  if (tid < 32) {
    UnrotateOut128Wave(s_g, os_e, blk * 128U, st.rot_out, tid);
  } else if (tid < 64) {
    UnrotateOut128Wave(s_u, os_e, half_n + blk * 128U, st.rot_out, tid - 32);
  }
  __syncthreads();

  if (tid < 128) {
    const float g = s_g[tid];
    const float u = s_u[tid];
    const std::size_t idx =
        static_cast<std::size_t>(slot) * half_n + blk * 128U + tid;
    if (out_up == nullptr) {
      out_gate[idx] = GeluTanhMul(g, u);
    } else {
      out_gate[idx] = g;
      out_up[idx] = u;
    }
  }
}

// ---- Kernel 3: Decode down + R_out^-1 ----
// Grid: (N / 128, slots), Block: 256 threads (2 K-splits x 128 rows).
// Gemma 4 26B: N=2816 (22 blocks), K=704 (44 K-tiles), rot_out=128.
__global__ __launch_bounds__(256) void FitqMoeDownDecodeKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, float* __restrict__ out) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ std::int32_t s_acc[256];
  __shared__ float s_y[128];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(slot) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 256U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 128)
      out[static_cast<std::size_t>(slot) * st.N + blk * 128U + tid] = 0.0F;
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  s_acc[tid] = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti, r_in_tile, half_base, nt_k, ks, 2U);
  __syncthreads();

  if (tid < 128) {
    const float sc = act_scale[slot] * d.unit;
    const float c_term = d.c_shift * static_cast<float>(act_sum[slot]);
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t r_glob = blk * 128U + static_cast<std::uint32_t>(tid);
    const float tot = static_cast<float>(s_acc[tid] + s_acc[tid + 128]);
    s_y[tid] = (tot - c_term) * sc * __half2float(sr_e[r_glob]);
  }
  __syncthreads();

  if (tid < 32) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    UnrotateOut128Wave(s_y, os_e, blk * 128U, st.rot_out, tid);
  }
  __syncthreads();

  if (tid < 128) {
    out[static_cast<std::size_t>(slot) * st.N + blk * 128U + tid] = s_y[tid];
  }
}

// ---- Grouped multi-token Decode (MTP verify / multi-session) ----

__global__ __launch_bounds__(512) void FitqBuildDecodeGroupsDirectKernel(
    const std::int32_t* __restrict__ ids, std::uint32_t slots,
    std::uint32_t used, std::uint32_t num_experts, std::uint32_t max_group,
    std::int32_t* __restrict__ rows_token,
    std::int32_t* __restrict__ rows_slot, uint2* __restrict__ groups,
    std::uint32_t* __restrict__ num_groups) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ std::uint32_t s_cnt[512];
  __shared__ std::uint32_t s_off[512];
  __shared__ std::uint32_t s_wave_c[16];
  __shared__ std::uint32_t s_wave_g[16];

  s_cnt[tid] = 0U;
  __syncthreads();

  for (std::uint32_t s = static_cast<std::uint32_t>(tid); s < slots;
       s += 512U) {
    const std::int32_t e = ids[s];
    if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts)
      atomicAdd(&s_cnt[e], 1U);
  }
  __syncthreads();

  const std::uint32_t cnt =
      (static_cast<std::uint32_t>(tid) < num_experts) ? s_cnt[tid] : 0U;
  const std::uint32_t ng =
      (cnt > 0U) ? ((cnt + max_group - 1U) / max_group) : 0U;

  std::uint32_t scan_c = cnt;
  std::uint32_t scan_g = ng;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::uint32_t up_c = __shfl_up(scan_c, off, 32);
    const std::uint32_t up_g = __shfl_up(scan_g, off, 32);
    if (lane >= off) {
      scan_c += up_c;
      scan_g += up_g;
    }
  }
  if (lane == 31) {
    s_wave_c[wave] = scan_c;
    s_wave_g[wave] = scan_g;
  }
  __syncthreads();

  if (wave == 0) {
    std::uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0U;
    std::uint32_t wg = (lane < 16) ? s_wave_g[lane] : 0U;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const std::uint32_t up_c = __shfl_up(wc, off, 32);
      const std::uint32_t up_g = __shfl_up(wg, off, 32);
      if (lane >= off) {
        wc += up_c;
        wg += up_g;
      }
    }
    if (lane < 16) {
      s_wave_c[lane] = wc;
      s_wave_g[lane] = wg;
    }
  }
  __syncthreads();

  const std::uint32_t c_excl =
      ((wave > 0) ? s_wave_c[wave - 1] : 0U) + scan_c - cnt;
  const std::uint32_t g_excl =
      ((wave > 0) ? s_wave_g[wave - 1] : 0U) + scan_g - ng;
  s_off[tid] = c_excl;
  s_cnt[tid] = 0U;
  if (tid == 511)
    *num_groups = s_wave_g[15];

  for (std::uint32_t k = 0; k < ng; ++k) {
    const std::uint32_t off = k * max_group;
    const std::uint32_t m = min(max_group, cnt - off);
    groups[g_excl + k] =
        make_uint2(static_cast<std::uint32_t>(tid) | (m << 16), c_excl + off);
  }
  __syncthreads();

  for (std::uint32_t s = static_cast<std::uint32_t>(tid); s < slots;
       s += 512U) {
    const std::int32_t e = ids[s];
    if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts) {
      const std::uint32_t pos = s_off[e] + atomicAdd(&s_cnt[e], 1U);
      rows_slot[pos] = static_cast<std::int32_t>(s);
      rows_token[pos] = static_cast<std::int32_t>(s / used);
    }
  }
}

template <int Code, int W, int MaxGroup, int MaxKWords>
__device__ __forceinline__ void AccumulateRowGrouped(
    const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t s_a[MaxGroup][MaxKWords], int m, std::uint32_t ti,
    int r, int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride, std::int32_t acc[MaxGroup]) {
  const std::uint64_t row_tile_base = static_cast<std::uint64_t>(ti) * nt_k;
  if (m == 1) {
    std::int32_t a0 = 0;
    for (std::uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
      const std::uint32_t* tw =
          expert_streams + (row_tile_base + tj) * static_cast<std::uint64_t>(W);
      std::uint32_t q[4];
      DecodeTileRowS8<Code>(tw, r, half_base, q);
      const std::uint32_t* a = s_a[0] + tj * 4U;
      a0 = Sdot4(q[0], a[0], a0);
      a0 = Sdot4(q[1], a[1], a0);
      a0 = Sdot4(q[2], a[2], a0);
      a0 = Sdot4(q[3], a[3], a0);
    }
    acc[0] = a0;
    return;
  }
  if (m == 2) {
    std::int32_t a0 = 0;
    std::int32_t a1 = 0;
    for (std::uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
      const std::uint32_t* tw =
          expert_streams + (row_tile_base + tj) * static_cast<std::uint64_t>(W);
      std::uint32_t q[4];
      DecodeTileRowS8<Code>(tw, r, half_base, q);
      const std::uint32_t aoff = tj * 4U;
      const std::uint32_t* p0 = s_a[0] + aoff;
      const std::uint32_t* p1 = s_a[1] + aoff;
      a0 = Sdot4(q[0], p0[0], a0);
      a1 = Sdot4(q[0], p1[0], a1);
      a0 = Sdot4(q[1], p0[1], a0);
      a1 = Sdot4(q[1], p1[1], a1);
      a0 = Sdot4(q[2], p0[2], a0);
      a1 = Sdot4(q[2], p1[2], a1);
      a0 = Sdot4(q[3], p0[3], a0);
      a1 = Sdot4(q[3], p1[3], a1);
    }
    acc[0] = a0;
    acc[1] = a1;
    return;
  }
#pragma unroll
  for (int i = 0; i < MaxGroup; ++i)
    acc[i] = 0;
  for (std::uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
    const std::uint32_t* tw =
        expert_streams + (row_tile_base + tj) * static_cast<std::uint64_t>(W);
    std::uint32_t q[4];
    DecodeTileRowS8<Code>(tw, r, half_base, q);
    const std::uint32_t aoff = tj * 4U;
    for (int i = 0; i < m; ++i) {
      const std::uint32_t* a = s_a[i] + aoff;
      acc[i] = Sdot4(q[0], a[0], acc[i]);
      acc[i] = Sdot4(q[1], a[1], acc[i]);
      acc[i] = Sdot4(q[2], a[2], acc[i]);
      acc[i] = Sdot4(q[3], a[3], acc[i]);
    }
  }
}

template <int MaxGroup, int MaxKWords>
__device__ __forceinline__ void DispatchAccumulateGrouped(
    std::uint8_t code, const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t s_a[MaxGroup][MaxKWords], int m, std::uint32_t ti,
    int r, int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride, std::int32_t acc[MaxGroup]) {
  switch (code) {
    case 4: AccumulateRowGrouped<4, 32, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 5: AccumulateRowGrouped<5, 40, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 3: AccumulateRowGrouped<3, 28, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 6: AccumulateRowGrouped<6, 48, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 2: AccumulateRowGrouped<2, 24, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 1: AccumulateRowGrouped<1, 20, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    default: AccumulateRowGrouped<0, 16, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
  }
}

// Grid: (half_n / 64, slots), Block: 256 threads (4 K-splits x 64 rows).
template <int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(256) void FitqMoeGateUpGeGluDecodeGrouped64Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_gate) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    struct {
      std::int32_t s_acc_g[256];
      std::int32_t s_acc_u[256];
      float s_g[64];
      float s_u[64];
    } ep;
  } sh;

  int toks[MaxGroup];
  int slts[MaxGroup];
  for (int i = 0; i < m; ++i) {
    toks[i] = rows_token[start + i];
    slts[i] = rows_slot[start + i];
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(toks[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 256U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 63;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 6);
  const std::uint32_t ti_g = blk * 4U + static_cast<std::uint32_t>(row_local >> 4);
  const std::uint32_t ti_u = (half_n >> 4) + ti_g;
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc_g[MaxGroup], acc_u[MaxGroup];
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti_g, r_in_tile, half_base, nt_k, ks, 4U,
      acc_g);
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti_u, r_in_tile, half_base, nt_k, ks, 4U,
      acc_u);
  __syncthreads();

  const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;
  const float sr_g = (tid < 64) ? __half2float(sr_e[blk * 64U + tid]) : 0.0F;
  const float sr_u =
      (tid < 64) ? __half2float(sr_e[half_n + blk * 64U + tid]) : 0.0F;

  for (int i = 0; i < m; ++i) {
    sh.ep.s_acc_g[tid] = acc_g[i];
    sh.ep.s_acc_u[tid] = acc_u[i];
    __syncthreads();
    if (tid < 64) {
      const float sc = act_scale[toks[i]] * d.unit;
      const float c_term = d.c_shift * static_cast<float>(act_sum[toks[i]]);
      const float tot_g = static_cast<float>(
          sh.ep.s_acc_g[tid] + sh.ep.s_acc_g[tid + 64] +
          sh.ep.s_acc_g[tid + 128] + sh.ep.s_acc_g[tid + 192]);
      const float tot_u = static_cast<float>(
          sh.ep.s_acc_u[tid] + sh.ep.s_acc_u[tid + 64] +
          sh.ep.s_acc_u[tid + 128] + sh.ep.s_acc_u[tid + 192]);
      sh.ep.s_g[tid] = (tot_g - c_term) * sc * sr_g;
      sh.ep.s_u[tid] = (tot_u - c_term) * sc * sr_u;
    }
    __syncthreads();
    if (tid < 32) {
      const int half_id = tid >> 4;
      const int sub_lane = tid & 15;
      float* buf = (half_id == 0) ? sh.ep.s_g : sh.ep.s_u;
      const std::uint32_t row_base =
          (half_id == 0) ? (blk * 64U) : (half_n + blk * 64U);
      UnrotateOut64HalfWave(buf, os_e, row_base, st.rot_out, sub_lane);
    }
    __syncthreads();
    if (tid < 64) {
      const std::size_t idx =
          static_cast<std::size_t>(slts[i]) * half_n + blk * 64U + tid;
      out_gate[idx] = GeluTanhMul(sh.ep.s_g[tid], sh.ep.s_u[tid]);
    }
    if (i + 1 < m)
      __syncthreads();
  }
}

// Grid: (half_n / 128, slots), Block: 512 threads (4 K-splits x 128 rows).
template <int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(512) void FitqMoeGateUpGeGluDecodeGrouped128Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_gate) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    struct {
      std::int32_t s_acc_g[512];
      std::int32_t s_acc_u[512];
      float s_g[128];
      float s_u[128];
    } ep;
  } sh;

  int toks[MaxGroup];
  int slts[MaxGroup];
  for (int i = 0; i < m; ++i) {
    toks[i] = rows_token[start + i];
    slts[i] = rows_slot[start + i];
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(toks[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 512U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti_g = blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const std::uint32_t ti_u = (half_n >> 4) + ti_g;
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc_g[MaxGroup], acc_u[MaxGroup];
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti_g, r_in_tile, half_base, nt_k, ks, 4U,
      acc_g);
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti_u, r_in_tile, half_base, nt_k, ks, 4U,
      acc_u);
  __syncthreads();

  const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;
  const float sr_g = (tid < 128) ? __half2float(sr_e[blk * 128U + tid]) : 0.0F;
  const float sr_u =
      (tid < 128) ? __half2float(sr_e[half_n + blk * 128U + tid]) : 0.0F;

  for (int i = 0; i < m; ++i) {
    sh.ep.s_acc_g[tid] = acc_g[i];
    sh.ep.s_acc_u[tid] = acc_u[i];
    __syncthreads();
    if (tid < 128) {
      const float sc = act_scale[toks[i]] * d.unit;
      const float c_term = d.c_shift * static_cast<float>(act_sum[toks[i]]);
      const float tot_g = static_cast<float>(
          sh.ep.s_acc_g[tid] + sh.ep.s_acc_g[tid + 128] +
          sh.ep.s_acc_g[tid + 256] + sh.ep.s_acc_g[tid + 384]);
      const float tot_u = static_cast<float>(
          sh.ep.s_acc_u[tid] + sh.ep.s_acc_u[tid + 128] +
          sh.ep.s_acc_u[tid + 256] + sh.ep.s_acc_u[tid + 384]);
      sh.ep.s_g[tid] = (tot_g - c_term) * sc * sr_g;
      sh.ep.s_u[tid] = (tot_u - c_term) * sc * sr_u;
    }
    __syncthreads();
    if (tid < 32) {
      UnrotateOut128Wave(sh.ep.s_g, os_e, blk * 128U, st.rot_out, tid);
    } else if (tid < 64) {
      UnrotateOut128Wave(sh.ep.s_u, os_e, half_n + blk * 128U, st.rot_out,
                         tid - 32);
    }
    __syncthreads();
    if (tid < 128) {
      const std::size_t idx =
          static_cast<std::size_t>(slts[i]) * half_n + blk * 128U + tid;
      out_gate[idx] = GeluTanhMul(sh.ep.s_g[tid], sh.ep.s_u[tid]);
    }
    if (i + 1 < m)
      __syncthreads();
  }
}

// Grid: (N / 128, slots), Block: 256 threads (2 K-splits x 128 rows).
template <int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(256) void FitqMoeDownDecodeGroupedKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    struct {
      std::int32_t s_acc[256];
      float s_y[128];
    } ep;
  } sh;

  int slts[MaxGroup];
  for (int i = 0; i < m; ++i) {
    slts[i] = rows_slot[start + i];
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(slts[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 256U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc[MaxGroup];
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k, ks, 2U,
      acc);
  __syncthreads();

  const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;
  const float sr_v = (tid < 128) ? __half2float(sr_e[blk * 128U + tid]) : 0.0F;

  for (int i = 0; i < m; ++i) {
    sh.ep.s_acc[tid] = acc[i];
    __syncthreads();
    if (tid < 128) {
      const float sc = act_scale[slts[i]] * d.unit;
      const float c_term = d.c_shift * static_cast<float>(act_sum[slts[i]]);
      const float tot =
          static_cast<float>(sh.ep.s_acc[tid] + sh.ep.s_acc[tid + 128]);
      sh.ep.s_y[tid] = (tot - c_term) * sc * sr_v;
    }
    __syncthreads();
    if (tid < 32) {
      UnrotateOut128Wave(sh.ep.s_y, os_e, blk * 128U, st.rot_out, tid);
    }
    __syncthreads();
    if (tid < 128) {
      out[static_cast<std::size_t>(slts[i]) * st.N + blk * 128U + tid] =
          sh.ep.s_y[tid];
    }
    if (i + 1 < m)
      __syncthreads();
  }
}

// ---- Prefill RDNA3 WMMA_I32_16x16x16_IU8 accumulators (BN = 64, BK = 16) ----

constexpr std::uint32_t kPrefillBkTiles = 16U;

struct TileWords {
  std::uint32_t w0;
  std::uint32_t w1;
  std::uint32_t w2;
};

template <int Code>
__device__ __forceinline__ TileWords LoadTileWordsStatic(
    const std::uint32_t* __restrict__ w, int r) {
  TileWords t{0U, 0U, 0U};
  if constexpr (Code == 4) {
    t.w0 = w[r];
    t.w1 = w[16 + r];
  } else if constexpr (Code == 3) {
    t.w0 = (r < 12) ? w[r] : 0U;
    t.w1 = w[12 + r];
  } else if constexpr (Code == 2) {
    t.w0 = w[r];
    t.w1 = (r < 8) ? w[16 + r] : 0U;
  } else if constexpr (Code == 5) {
    t.w0 = w[r];
    t.w1 = w[16 + r];
    t.w2 = (r < 8) ? w[32 + r] : 0U;
  } else if constexpr (Code == 0) {
    t.w0 = w[r];
  } else if constexpr (Code == 1) {
    t.w0 = w[r];
    t.w1 = (r < 4) ? w[16 + r] : 0U;
  } else {
    t.w0 = w[r];
    const uint2 fw = reinterpret_cast<const uint2*>(w + 16)[r];
    t.w1 = fw.x;
    t.w2 = fw.y;
  }
  return t;
}

template <int Code>
__device__ __forceinline__ void DecodeTileFromWordsStatic(
    const TileWords& t, int r, int half_base, std::uint32_t q_out[4]) {
  if constexpr (Code == 4) {
    const std::uint32_t wm1 = ShflTile(t.w0, (r + 15) & 15, half_base);
    const std::uint32_t xs[4] = {
        (wm1 << 8) | (t.w0 >> 24), (wm1 << 16) | (t.w0 >> 16),
        (wm1 << 24) | (t.w0 >> 8), t.w0};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ3(xs[s], s);
      const std::uint32_t fv = (t.w1 >> (2 * s)) & 0x03030303U;
      q_out[s] = cv + (fv << 2);
    }
  } else if constexpr (Code == 3) {
    const int g = r >> 2;
    const int m = r & 3;
    const int base = 3 * g;
    const int ia = (m == 0) ? ((base == 0) ? 11 : (base - 1)) : base;
    const int ib = (m == 0) ? base : (base + 1);
    const int ic = base + 2;
    const std::uint32_t a = ShflTile(t.w0, ia, half_base);
    const std::uint32_t b = ShflTile(t.w0, ib, half_base);
    const std::uint32_t c = ShflTile(t.w0, ic, half_base);
    std::uint32_t xs[4];
    if (m == 0) {
      xs[0] = ((a & 0x3FFFFU) << 6) | (b >> 26);
      xs[1] = ((a & 0xFFFU) << 12) | (b >> 20);
      xs[2] = ((a & 0x3FU) << 18) | (b >> 14);
      xs[3] = b >> 8;
    } else if (m == 1) {
      xs[0] = (a >> 2) & 0xFFFFFFU;
      xs[1] = ((a & 0xFFFFFU) << 4) | (b >> 28);
      xs[2] = ((a & 0x3FFFU) << 10) | (b >> 22);
      xs[3] = ((a & 0xFFU) << 16) | (b >> 16);
    } else if (m == 2) {
      xs[0] = ((a & 0x3U) << 22) | (b >> 10);
      xs[1] = (b >> 4) & 0xFFFFFFU;
      xs[2] = ((b & 0x3FFFFFU) << 2) | (c >> 30);
      xs[3] = ((b & 0xFFFFU) << 8) | (c >> 24);
    } else {
      xs[0] = ((b & 0x3FFU) << 14) | (c >> 18);
      xs[1] = ((b & 0xFU) << 20) | (c >> 12);
      xs[2] = (c >> 6) & 0xFFFFFFU;
      xs[3] = c & 0xFFFFFFU;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ2(xs[s], s);
      const std::uint32_t fv = (t.w1 >> (2 * s)) & 0x03030303U;
      q_out[s] = cv + (fv << 2);
    }
  } else if constexpr (Code == 2) {
    const int g = r >> 1;
    const bool odd = (r & 1) != 0;
    const int ia = odd ? (3 * g) : ((g == 0) ? 23 : (3 * g - 1));
    const int ib = odd ? (3 * g + 1) : (3 * g);
    const int ic = odd ? (3 * g + 2) : (3 * g + 1);
    const std::uint32_t a = Fetch24(t.w0, t.w1, ia, half_base);
    const std::uint32_t b = Fetch24(t.w0, t.w1, ib, half_base);
    const std::uint32_t c = Fetch24(t.w0, t.w1, ic, half_base);
    std::uint32_t xs[4];
    if (!odd) {
      xs[0] = (a << 12) | (b >> 20);
      xs[1] = (a << 24) | (b >> 8);
      xs[2] = (b << 4) | (c >> 28);
      xs[3] = (b << 16) | (c >> 16);
    } else {
      xs[0] = (a << 28) | (b >> 4);
      xs[1] = (b << 8) | (c >> 24);
      xs[2] = (b << 20) | (c >> 12);
      xs[3] = c;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
      q_out[s] = DevSyav(xs[s], s) ^ 0x80808080U;
  } else if constexpr (Code == 5) {
    const std::uint32_t wm1 = ShflTile(t.w0, (r + 15) & 15, half_base);
    const std::uint32_t xs[4] = {
        (wm1 << 8) | (t.w0 >> 24), (wm1 << 16) | (t.w0 >> 16),
        (wm1 << 24) | (t.w0 >> 8), t.w0};
    const int g = r >> 1;
    const std::uint32_t u0 = Fetch24(t.w1, t.w2, 3 * g + 0, half_base);
    const std::uint32_t u1 = Fetch24(t.w1, t.w2, 3 * g + 1, half_base);
    const std::uint32_t u2 = Fetch24(t.w1, t.w2, 3 * g + 2, half_base);
    std::uint32_t fvs[4];
    if ((r & 1) == 0) {
      fvs[0] = u0 & 0x07070707U;
      fvs[1] = (u0 >> 3) & 0x07070707U;
      fvs[2] = u1 & 0x07070707U;
      fvs[3] = (u1 >> 3) & 0x07070707U;
    } else {
      fvs[0] = u2 & 0x07070707U;
      fvs[1] = (u2 >> 3) & 0x07070707U;
      fvs[2] = ((u0 >> 6) & 0x03030303U) | ((u1 >> 4) & 0x04040404U);
      fvs[3] = ((u1 >> 7) & 0x01010101U) | ((u2 >> 5) & 0x06060606U);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ3(xs[s], s);
      q_out[s] = ((cv << 2) + 7U * fvs[s]) ^ 0x80808080U;
    }
  } else if constexpr (Code == 0) {
    const std::uint32_t wm1 = ShflTile(t.w0, (r + 15) & 15, half_base);
    q_out[0] = DevSyav((wm1 << 8) | (t.w0 >> 24), 0) ^ 0x80808080U;
    q_out[1] = DevSyav((wm1 << 16) | (t.w0 >> 16), 1) ^ 0x80808080U;
    q_out[2] = DevSyav((wm1 << 24) | (t.w0 >> 8), 2) ^ 0x80808080U;
    q_out[3] = DevSyav(t.w0, 3) ^ 0x80808080U;
  } else if constexpr (Code == 1) {
    const int t0 = r * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int s0 = (t0 + s + 1) * 10 - 32;
      if (s0 < 0)
        s0 += 640;
      const int j = s0 >> 5;
      const int off = s0 & 31;
      const int j1 = (j + 1 == 20) ? 0 : (j + 1);
      const std::uint32_t hi = Fetch20(t.w0, t.w1, j, half_base);
      const std::uint32_t lo = Fetch20(t.w0, t.w1, j1, half_base);
      const std::uint32_t x =
          (off == 0) ? hi : ((hi << off) | (lo >> (32 - off)));
      q_out[s] = DevSyav(x, s) ^ 0x80808080U;
    }
  } else {
    const std::uint32_t wm1 = ShflTile(t.w0, (r + 15) & 15, half_base);
    const std::uint32_t xs[4] = {
        (wm1 << 8) | (t.w0 >> 24), (wm1 << 16) | (t.w0 >> 16),
        (wm1 << 24) | (t.w0 >> 8), t.w0};
    const std::uint32_t fvs[4] = {
        t.w1 & 0x0F0F0F0FU, (t.w1 >> 4) & 0x0F0F0F0FU,
        t.w2 & 0x0F0F0F0FU, (t.w2 >> 4) & 0x0F0F0F0FU};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t cv = DevCoarseQ3(xs[s], s);
      q_out[s] = ((cv << 2) + 3U * fvs[s]) ^ 0x80808080U;
    }
  }
}

__device__ __forceinline__ TileWords LoadTileWordsDynamic(
    std::uint8_t code, const std::uint32_t* __restrict__ w, int r) {
  switch (code) {
    case 4: return LoadTileWordsStatic<4>(w, r);
    case 5: return LoadTileWordsStatic<5>(w, r);
    case 3: return LoadTileWordsStatic<3>(w, r);
    case 6: return LoadTileWordsStatic<6>(w, r);
    case 2: return LoadTileWordsStatic<2>(w, r);
    case 1: return LoadTileWordsStatic<1>(w, r);
    default: return LoadTileWordsStatic<0>(w, r);
  }
}

__device__ __forceinline__ void DecodeTileFromWordsDynamic(
    std::uint8_t code, const TileWords& t, int r, int half_base,
    std::uint32_t q_out[4]) {
  switch (code) {
    case 4: DecodeTileFromWordsStatic<4>(t, r, half_base, q_out); break;
    case 5: DecodeTileFromWordsStatic<5>(t, r, half_base, q_out); break;
    case 3: DecodeTileFromWordsStatic<3>(t, r, half_base, q_out); break;
    case 6: DecodeTileFromWordsStatic<6>(t, r, half_base, q_out); break;
    case 2: DecodeTileFromWordsStatic<2>(t, r, half_base, q_out); break;
    case 1: DecodeTileFromWordsStatic<1>(t, r, half_base, q_out); break;
    default: DecodeTileFromWordsStatic<0>(t, r, half_base, q_out); break;
  }
}

template <int Code, int StaticW>
__device__ __forceinline__ void WmmaChunkTemplated(
    std::uint8_t dyn_code, std::uint32_t dyn_W,
    const std::uint32_t* __restrict__ expert_streams,
    const int32x4_t (&s_b)[kPrefillBkTiles][4][16], std::uint32_t ti,
    int sub_lane, int half_id, int half_base, std::uint32_t nt_k,
    std::uint32_t tj0, std::uint32_t n_tj, int live_tok_tiles,
    int32x8_t acc[4]) {
  const std::uint64_t row_base = static_cast<std::uint64_t>(ti) * nt_k + tj0;
  const std::uint64_t tile_stride =
      (Code >= 0) ? static_cast<std::uint64_t>(StaticW)
                  : static_cast<std::uint64_t>(dyn_W);
  const auto load_w = [&](const std::uint32_t* ptr) {
    if constexpr (Code >= 0)
      return LoadTileWordsStatic<Code>(ptr, sub_lane);
    else
      return LoadTileWordsDynamic(dyn_code, ptr, sub_lane);
  };
  const auto decode_w = [&](const TileWords& tw, std::uint32_t qm[4]) {
    if constexpr (Code >= 0)
      DecodeTileFromWordsStatic<Code>(tw, sub_lane, half_base, qm);
    else
      DecodeTileFromWordsDynamic(dyn_code, tw, sub_lane, half_base, qm);
  };

  const std::uint32_t dt0_mine = (half_id == 0 || n_tj <= 1U) ? 0U : 1U;
  TileWords cur = load_w(expert_streams + (row_base + dt0_mine) * tile_stride);
#pragma clang loop unroll(disable)
  for (std::uint32_t dt = 0; dt < n_tj; dt += 2U) {
    const bool has_pair = (dt + 1U < n_tj);
    std::uint32_t qm[4];
    decode_w(cur, qm);
    if (dt + 2U < n_tj) {
      const bool next_pair = (dt + 3U < n_tj);
      const std::uint32_t dt_next =
          (half_id == 0 || !next_pair) ? (dt + 2U) : (dt + 3U);
      cur = load_w(expert_streams + (row_base + dt_next) * tile_stride);
    }
    std::uint32_t qo[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      qo[k] = XorLane16U32(qm[k]);
    int32x4_t a0, a1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
      a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < live_tok_tiles) {
        acc[j] = WmmaI8(a0, s_b[dt][j][sub_lane], acc[j]);
        if (has_pair)
          acc[j] = WmmaI8(a1, s_b[dt + 1U][j][sub_lane], acc[j]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}

__device__ __forceinline__ uint2 PackHalf4(float v0, float v1, float v2,
                                           float v3) {
  const __half2 h01 = __halves2half2(__float2half(v0), __float2half(v1));
  const __half2 h23 = __halves2half2(__float2half(v2), __float2half(v3));
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                    *reinterpret_cast<const std::uint32_t*>(&h23));
}

// ---- Kernel 4a: Prefill compacted gate_up (64-row block) + GeGLU (BN=64) ----
// Grid: (half_n / 64, bucket_tiles), Block: 256 threads (4 gate + 4 up waves).
// Gemma 4 26B: half_n=704 (11 blocks), K=2816, rot_out=64. All 8 waves
// unrotate 8 tokens x {gate, up} in parallel via half-wave Wht64!
template <int Code, int StaticW>
__global__ __launch_bounds__(256, 3) void FitqMoeGateUpGeGluPrefill64Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int is_up = wave >> 2;  // 0 = gate (waves 0..3), 1 = up (waves 4..7)
  const int r_wave = wave & 3;  // 0..3 row-tile inside 64-row block
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];  // 16 KiB
    struct {
      float g[8][64];  // 2 KiB
      float u[8][64];  // 2 KiB
    } epi;
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_tok[64];
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_srg[64];
  __shared__ float s_sru[64];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      const std::int32_t tok = rows_token[row0 + tid];
      s_slot[tid] = slot;
      s_tok[tid] = tok;
      if (slot >= 0) {
        s_sc[tid] = act_scale[tok] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_tok[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t rg = blk * 64U + static_cast<std::uint32_t>(tid);
    s_srg[tid] = __half2float(sr_e[rg]);
    s_sru[tid] = __half2float(sr_e[half_n + rg]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 4U + static_cast<std::uint32_t>(r_wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    const std::uint32_t total = live_m_padded * 16U;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total;
         idx += 256U) {
      const std::uint32_t m = idx >> 4;
      const std::uint32_t dt = idx & 15U;
      if (dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_tok[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
        if (is_up == 0) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.g[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_srg[rl];
          }
        } else {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.u[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_sru[rl];
          }
        }
      }
      __syncthreads();
      // Wave `wave` (0..7) unrotates token `wave`: half 0 -> gate, half 1 -> up.
      if (wave < n_grp) {
        float* buf = (half_id == 0) ? sh.epi.g[wave] : sh.epi.u[wave];
        const std::uint32_t row_base =
            (half_id == 0) ? (blk * 64U) : (half_n + blk * 64U);
        UnrotateOut64HalfWave(buf, os_e, row_base, st.rot_out, sub_lane);
      }
      __syncthreads();
      if (out_f32 == nullptr && out_f16 != nullptr) {
        const int total_v4 = n_grp * 16;
        if (tid < total_v4) {
          const int dmi = tid >> 4;
          const int r0 = (tid & 15) << 2;
          const float sw0 = GeluTanhMul(sh.epi.g[dmi][r0 + 0], sh.epi.u[dmi][r0 + 0]);
          const float sw1 = GeluTanhMul(sh.epi.g[dmi][r0 + 1], sh.epi.u[dmi][r0 + 1]);
          const float sw2 = GeluTanhMul(sh.epi.g[dmi][r0 + 2], sh.epi.u[dmi][r0 + 2]);
          const float sw3 = GeluTanhMul(sh.epi.g[dmi][r0 + 3], sh.epi.u[dmi][r0 + 3]);
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 64U;
          reinterpret_cast<uint2*>(out_f16 + out_base)[r0 >> 2] =
              PackHalf4(sw0, sw1, sw2, sw3);
        }
      } else {
        const int total_out = n_grp * 64;
        for (int idx = tid; idx < total_out; idx += 256) {
          const int dmi = idx >> 6;
          const int r = idx & 63;
          const float sw = GeluTanhMul(sh.epi.g[dmi][r], sh.epi.u[dmi][r]);
          const std::size_t out_idx =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 64U + static_cast<std::uint32_t>(r);
          if (out_f32 != nullptr)
            out_f32[out_idx] = sw;
          if (out_f16 != nullptr)
            out_f16[out_idx] = __float2half(sw);
        }
      }
      if (tok_group + 8 < m_rows)
        __syncthreads();
    }
  }
}

// ---- Kernel 4b: Prefill compacted gate_up (128-row block) + GeGLU ----
template <int Code, int StaticW>
__global__ __launch_bounds__(512, 2) void FitqMoeGateUpGeGluPrefill128Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int is_up = wave >> 3;
  const int r_wave = wave & 7;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];
    struct {
      float g[8][128];
      float u[8][128];
    } epi;
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_tok[64];
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_srg[128];
  __shared__ float s_sru[128];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      const std::int32_t tok = rows_token[row0 + tid];
      s_slot[tid] = slot;
      s_tok[tid] = tok;
      if (slot >= 0) {
        s_sc[tid] = act_scale[tok] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_tok[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
  }
  if (tid < 128) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t rg = blk * 128U + static_cast<std::uint32_t>(tid);
    s_srg[tid] = __half2float(sr_e[rg]);
    s_sru[tid] = __half2float(sr_e[half_n + rg]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 8U + static_cast<std::uint32_t>(r_wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    {
      const std::uint32_t m = static_cast<std::uint32_t>(tid) >> 4;
      const std::uint32_t dt = static_cast<std::uint32_t>(tid) & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_tok[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    if (live_m_padded > 32U) {
      const std::uint32_t idx = 512U + static_cast<std::uint32_t>(tid);
      const std::uint32_t m = idx >> 4;
      const std::uint32_t dt = idx & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_tok[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
        if (is_up == 0) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.g[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_srg[rl];
          }
        } else {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.u[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_sru[rl];
          }
        }
      }
      __syncthreads();
      if (r_wave < n_grp) {
        if (is_up == 0) {
          UnrotateOut128Wave(sh.epi.g[r_wave], os_e, blk * 128U, st.rot_out,
                             lane);
        } else {
          UnrotateOut128Wave(sh.epi.u[r_wave], os_e, half_n + blk * 128U,
                             st.rot_out, lane);
        }
      }
      __syncthreads();
      if (out_f32 == nullptr && out_f16 != nullptr) {
        const int total_v4 = n_grp * 32;
        if (tid < total_v4) {
          const int dmi = tid >> 5;
          const int r0 = (tid & 31) << 2;
          const float sw0 = GeluTanhMul(sh.epi.g[dmi][r0 + 0], sh.epi.u[dmi][r0 + 0]);
          const float sw1 = GeluTanhMul(sh.epi.g[dmi][r0 + 1], sh.epi.u[dmi][r0 + 1]);
          const float sw2 = GeluTanhMul(sh.epi.g[dmi][r0 + 2], sh.epi.u[dmi][r0 + 2]);
          const float sw3 = GeluTanhMul(sh.epi.g[dmi][r0 + 3], sh.epi.u[dmi][r0 + 3]);
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 128U;
          reinterpret_cast<uint2*>(out_f16 + out_base)[r0 >> 2] =
              PackHalf4(sw0, sw1, sw2, sw3);
        }
      } else {
        const int total_out = n_grp * 128;
        for (int idx = tid; idx < total_out; idx += 512) {
          const int dmi = idx >> 7;
          const int r = idx & 127;
          const float sw = GeluTanhMul(sh.epi.g[dmi][r], sh.epi.u[dmi][r]);
          const std::size_t out_idx =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 128U + static_cast<std::uint32_t>(r);
          if (out_f32 != nullptr)
            out_f32[out_idx] = sw;
          if (out_f16 != nullptr)
            out_f16[out_idx] = __float2half(sw);
        }
      }
      if (tok_group + 8 < m_rows)
        __syncthreads();
    }
  }
}

// ---- Kernel 5a: Prefill compacted 256-row down + R_out^-1 (BN=64 WMMA) ----
// Grid: (N / 256, bucket_tiles), Block: 512 threads (16 waves = 2x128 rows).
// Gemma 4 26B: N=2816 (11 blocks of 256), K=704 (44 K-tiles), rot_out=128.
template <int Code, int StaticW>
__global__ __launch_bounds__(512, 2) void FitqMoeDownPrefill256Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk256 = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int half_blk = wave >> 3;
  const int r_wave = wave & 7;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];  // 16 KiB
    float y[2][8][128];                   // 8 KiB
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_sr[256];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      s_slot[tid] = slot;
      if (slot >= 0) {
        s_sc[tid] = act_scale[slot] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[slot]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
  }
  if (tid < 256) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    s_sr[tid] =
        __half2float(sr_e[blk256 * 256U + static_cast<std::uint32_t>(tid)]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti = blk256 * 16U + static_cast<std::uint32_t>(wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    {
      const std::uint32_t m = static_cast<std::uint32_t>(tid) >> 4;
      const std::uint32_t dt = static_cast<std::uint32_t>(tid) & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_slot[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    if (live_m_padded > 32U) {
      const std::uint32_t idx = 512U + static_cast<std::uint32_t>(tid);
      const std::uint32_t m = idx >> 4;
      const std::uint32_t dt = idx & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_slot[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
        const float* sr_half = s_sr + half_blk * 128;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int rl = r_wave * 16 + 2 * l + half_id;
          sh.y[half_blk][dm][rl] =
              (static_cast<float>(acc[j][l]) - ct) * sc * sr_half[rl];
        }
      }
      __syncthreads();
      if (r_wave < n_grp) {
        UnrotateOut128Wave(
            sh.y[half_blk][r_wave], os_e,
            blk256 * 256U + static_cast<std::uint32_t>(half_blk) * 128U,
            st.rot_out, lane);
      }
      __syncthreads();
      if (out_f32 != nullptr && out_f16 == nullptr) {
        // Vectorized float4 store: 64 vec4s per token (<=512 threads).
        const int total_v4 = n_grp * 64;
        if (tid < total_v4) {
          const int dmi = tid >> 6;
          const int r0 = (tid & 63) << 2;
          const int hb = r0 >> 7;
          const int ri = r0 & 127;
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
              blk256 * 256U;
          reinterpret_cast<float4*>(out_f32 + out_base)[r0 >> 2] =
              make_float4(sh.y[hb][dmi][ri + 0], sh.y[hb][dmi][ri + 1],
                          sh.y[hb][dmi][ri + 2], sh.y[hb][dmi][ri + 3]);
        }
      } else if (out_f32 == nullptr && out_f16 != nullptr) {
        const int total_v4 = n_grp * 64;
        if (tid < total_v4) {
          const int dmi = tid >> 6;
          const int r0 = (tid & 63) << 2;
          const int hb = r0 >> 7;
          const int ri = r0 & 127;
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
              blk256 * 256U;
          reinterpret_cast<uint2*>(out_f16 + out_base)[r0 >> 2] = PackHalf4(
              sh.y[hb][dmi][ri + 0], sh.y[hb][dmi][ri + 1],
              sh.y[hb][dmi][ri + 2], sh.y[hb][dmi][ri + 3]);
        }
      } else {
        const int total_out = n_grp * 256;
        for (int idx = tid; idx < total_out; idx += 512) {
          const int dmi = idx >> 8;
          const int r = idx & 255;
          const float v = sh.y[r >> 7][dmi][r & 127];
          const std::size_t out_idx =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
              blk256 * 256U + static_cast<std::uint32_t>(r);
          if (out_f32 != nullptr)
            out_f32[out_idx] = v;
          if (out_f16 != nullptr)
            out_f16[out_idx] = __float2half(v);
        }
      }
      if (tok_group + 8 < m_rows)
        __syncthreads();
    }
  }
}

// ---- Kernel 5b: Fallback 128-row Prefill down (when N % 256 != 0) ----
template <int Code, int StaticW>
__global__ __launch_bounds__(256, 3) void FitqMoeDownPrefillKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];
    float y[8][128];
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_sr[128];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      s_slot[tid] = slot;
      if (slot >= 0) {
        s_sc[tid] = act_scale[slot] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[slot]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
  }
  if (tid < 128) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    s_sr[tid] = __half2float(sr_e[blk * 128U + static_cast<std::uint32_t>(tid)]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    const std::uint32_t total = live_m_padded * n_tj;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total;
         idx += 256U) {
      const std::uint32_t m = idx / n_tj;
      const std::uint32_t dt = idx - m * n_tj;
      const int j = static_cast<int>(m >> 4);
      const int tm = static_cast<int>(m & 15U);
      if (static_cast<int>(m) < m_rows) {
        sh.b[dt][j][tm] =
            act_v4[static_cast<std::size_t>(s_slot[m]) * nt_k + tj0 + dt];
      } else {
        sh.b[dt][j][tm] = {0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int rl = wave * 16 + 2 * l + half_id;
          sh.y[dm][rl] = (static_cast<float>(acc[j][l]) - ct) * sc * s_sr[rl];
        }
      }
      __syncthreads();
      if (wave < n_grp) {
        UnrotateOut128Wave(sh.y[wave], os_e, blk * 128U, st.rot_out, lane);
      }
      __syncthreads();
      const int total_out = n_grp * 128;
      for (int idx = tid; idx < total_out; idx += 256) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        const std::size_t out_idx =
            static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
            blk * 128U + static_cast<std::uint32_t>(r);
        const float v = sh.y[dmi][r];
        if (out_f32 != nullptr)
          out_f32[out_idx] = v;
        if (out_f16 != nullptr)
          out_f16[out_idx] = __float2half(v);
      }
      __syncthreads();
    }
  }
}

template <int Code, int StaticW>
void LaunchGateUpPrefillCode(const FitqExpertStack& gate_up,
                             const FitqScratch& scratch,
                             const std::int32_t* tiles, std::uint32_t n_tiles,
                             const std::int32_t* bounds,
                             const std::int32_t* rows_token,
                             const std::int32_t* rows_slot, float* out_f32,
                             __half* out_f16, hipStream_t stream) {
  const std::uint32_t half_n = gate_up.N >> 1;
  if (gate_up.rot_out == 64U || (half_n % 128U) != 0U) {
    const dim3 grid(half_n / 64U, n_tiles);
    FitqMoeGateUpGeGluPrefill64Kernel<Code, StaticW><<<grid, 256, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
        bounds, rows_token, rows_slot, out_f32, out_f16);
  } else {
    const dim3 grid(half_n / 128U, n_tiles);
    FitqMoeGateUpGeGluPrefill128Kernel<Code, StaticW><<<grid, 512, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
        bounds, rows_token, rows_slot, out_f32, out_f16);
  }
}

template <int Code, int StaticW>
void LaunchDownPrefillCode(const FitqExpertStack& down,
                           const FitqScratch& scratch,
                           const std::int32_t* tiles, std::uint32_t n_tiles,
                           const std::int32_t* bounds,
                           const std::int32_t* rows_slot, float* out_f32,
                           __half* out_f16, hipStream_t stream) {
  if ((down.N % 256U) == 0U) {
    const dim3 grid(down.N / 256U, n_tiles);
    FitqMoeDownPrefill256Kernel<Code, StaticW><<<grid, 512, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
        bounds, rows_slot, out_f32, out_f16);
  } else {
    const dim3 grid(down.N / 128U, n_tiles);
    FitqMoeDownPrefillKernel<Code, StaticW><<<grid, 256, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
        bounds, rows_slot, out_f32, out_f16);
  }
}

void LaunchGateUpPrefillBuckets(
    const FitqExpertStack& gate_up, const FitqScratch& scratch,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* bounds, const std::int32_t* rows_token,
    const std::int32_t* rows_slot, float* out_f32, __half* out_f16,
    const FitqCodeBuckets* buckets, hipStream_t stream) {
  if (buckets == nullptr) {
    LaunchGateUpPrefillCode<-1, 0>(gate_up, scratch, tiles, n_tiles, bounds,
                                   rows_token, rows_slot, out_f32, out_f16,
                                   stream);
    return;
  }
  if (buckets->count[4] > 0U)
    LaunchGateUpPrefillCode<4, 32>(gate_up, scratch, tiles + buckets->offset[4],
                                   buckets->count[4], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[5] > 0U)
    LaunchGateUpPrefillCode<5, 40>(gate_up, scratch, tiles + buckets->offset[5],
                                   buckets->count[5], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[3] > 0U)
    LaunchGateUpPrefillCode<3, 28>(gate_up, scratch, tiles + buckets->offset[3],
                                   buckets->count[3], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[6] > 0U)
    LaunchGateUpPrefillCode<6, 48>(gate_up, scratch, tiles + buckets->offset[6],
                                   buckets->count[6], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[2] > 0U)
    LaunchGateUpPrefillCode<2, 24>(gate_up, scratch, tiles + buckets->offset[2],
                                   buckets->count[2], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[1] > 0U)
    LaunchGateUpPrefillCode<1, 20>(gate_up, scratch, tiles + buckets->offset[1],
                                   buckets->count[1], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[0] > 0U)
    LaunchGateUpPrefillCode<0, 16>(gate_up, scratch, tiles + buckets->offset[0],
                                   buckets->count[0], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
}

void LaunchDownPrefillBuckets(
    const FitqExpertStack& down, const FitqScratch& scratch,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* bounds, const std::int32_t* rows_slot, float* out_f32,
    __half* out_f16, const FitqCodeBuckets* buckets, hipStream_t stream) {
  if (buckets == nullptr) {
    LaunchDownPrefillCode<-1, 0>(down, scratch, tiles, n_tiles, bounds,
                                 rows_slot, out_f32, out_f16, stream);
    return;
  }
  if (buckets->count[4] > 0U)
    LaunchDownPrefillCode<4, 32>(down, scratch, tiles + buckets->offset[4],
                                 buckets->count[4], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[5] > 0U)
    LaunchDownPrefillCode<5, 40>(down, scratch, tiles + buckets->offset[5],
                                 buckets->count[5], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[3] > 0U)
    LaunchDownPrefillCode<3, 28>(down, scratch, tiles + buckets->offset[3],
                                 buckets->count[3], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[6] > 0U)
    LaunchDownPrefillCode<6, 48>(down, scratch, tiles + buckets->offset[6],
                                 buckets->count[6], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[2] > 0U)
    LaunchDownPrefillCode<2, 24>(down, scratch, tiles + buckets->offset[2],
                                 buckets->count[2], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[1] > 0U)
    LaunchDownPrefillCode<1, 20>(down, scratch, tiles + buckets->offset[1],
                                 buckets->count[1], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[0] > 0U)
    LaunchDownPrefillCode<0, 16>(down, scratch, tiles + buckets->offset[0],
                                 buckets->count[0], bounds, rows_slot, out_f32,
                                 out_f16, stream);
}

template <typename InT>
bool DispatchRotateQuantizeA8(const InT* x, const std::uint32_t* sign_in,
                              const std::int32_t* ids, std::uint32_t rows,
                              std::uint32_t K, std::uint32_t rot_in,
                              std::int8_t* act_i8, float* act_scale,
                              std::int32_t* act_sum, hipStream_t stream) {
  if (rows == 0U || K == 0U || K > 4096U)
    return false;
  if (rot_in == 64U && (K % 64U) == 0U && K <= 1024U) {
    const std::uint32_t grid = (rows + 3U) / 4U;
    if (K <= 768U) {
      FitqRotateQuantizeA8Rot64Kernel<InT, 6><<<grid, 128, 0, stream>>>(
          x, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    } else {
      FitqRotateQuantizeA8Rot64Kernel<InT, 8><<<grid, 128, 0, stream>>>(
          x, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    }
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 128U && (K % 128U) == 0U && K <= 1024U) {
    const std::uint32_t grid = (rows + 3U) / 4U;
    if (K <= 640U) {
      FitqRotateQuantizeA8Rot128Kernel<InT, 5><<<grid, 128, 0, stream>>>(
          x, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    } else {
      FitqRotateQuantizeA8Rot128Kernel<InT, 8><<<grid, 128, 0, stream>>>(
          x, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    }
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 256U && (K % 256U) == 0U && K <= 4096U) {
    FitqRotateQuantizeA8Rot256Kernel<InT><<<rows, 256, 0, stream>>>(
        x, sign_in, ids, K, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  FitqRotateQuantizeA8Kernel<InT><<<rows, 128, 0, stream>>>(
      x, sign_in, ids, K, rot_in, act_i8, act_scale, act_sum);
  return hipGetLastError() == hipSuccess;
}

}  // namespace

bool FitqRotateQuantizeA8(const float* x, const std::uint32_t* sign_in,
                          const std::int32_t* ids, std::uint32_t rows,
                          std::uint32_t K, std::uint32_t rot_in,
                          std::int8_t* act_i8, float* act_scale,
                          std::int32_t* act_sum, hipStream_t stream) {
  return DispatchRotateQuantizeA8(x, sign_in, ids, rows, K, rot_in, act_i8,
                                  act_scale, act_sum, stream);
}

bool FitqRotateQuantizeA8Half(const __half* x_half,
                              const std::uint32_t* sign_in,
                              const std::int32_t* ids, std::uint32_t rows,
                              std::uint32_t K, std::uint32_t rot_in,
                              std::int8_t* act_i8, float* act_scale,
                              std::int32_t* act_sum, hipStream_t stream) {
  return DispatchRotateQuantizeA8(x_half, sign_in, ids, rows, K, rot_in, act_i8,
                                  act_scale, act_sum, stream);
}

bool FitqMoeGateUpGeGluDecode(const FitqExpertStack& gate_up, const float* x,
                              const std::int32_t* ids, float* out,
                              std::uint32_t n_tokens, std::uint32_t used,
                              const FitqScratch& scratch, hipStream_t stream,
                              float* out_up, hipEvent_t ev_after_rot) {
  const std::uint32_t slots = n_tokens * used;
  const std::uint32_t half_n = gate_up.N >> 1;
  if (slots == 0U || !gate_up.fused_gate_up || (half_n % 64U) != 0U ||
      (gate_up.K % 16U) != 0U || gate_up.K > 4096U ||
      n_tokens > scratch.max_act_rows ||
      static_cast<std::size_t>(n_tokens) * gate_up.K > scratch.act_i8_bytes)
    return false;
  if (gate_up.rot_out == 128U && (half_n % 128U) != 0U)
    return false;
  if (!FitqRotateQuantizeA8(x, gate_up.sign_in, nullptr, n_tokens, gate_up.K,
                            gate_up.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  if (gate_up.rot_out == 64U || (half_n % 128U) != 0U) {
    const dim3 grid(half_n / 64U, slots);
    FitqMoeGateUpGeGluDecode64Kernel<<<grid, 256, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, ids, used,
        out, out_up);
  } else {
    const dim3 grid(half_n / 128U, slots);
    FitqMoeGateUpGeGluDecode128Kernel<<<grid, 512, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, ids, used,
        out, out_up);
  }
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeDownDecode(const FitqExpertStack& down, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_tokens, std::uint32_t used,
                       const FitqScratch& scratch, hipStream_t stream,
                       hipEvent_t ev_after_rot) {
  const std::uint32_t slots = n_tokens * used;
  if (slots == 0U || (down.N % 128U) != 0U || (down.K % 16U) != 0U ||
      down.K > 4096U || slots > scratch.max_act_rows ||
      static_cast<std::size_t>(slots) * down.K > scratch.act_i8_bytes)
    return false;
  if (!FitqRotateQuantizeA8(x, down.sign_in,
                            down.shared_sign_in ? nullptr : ids, slots, down.K,
                            down.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  const dim3 grid(down.N / 128U, slots);
  FitqMoeDownDecodeKernel<<<grid, 256, 0, stream>>>(
      down, scratch.act_i8, scratch.act_scale, scratch.act_sum, ids, out);
  return hipGetLastError() == hipSuccess;
}

bool FitqBuildDecodeGroupsDirect(const std::int32_t* ids, std::uint32_t slots,
                                 std::uint32_t used, std::uint32_t num_experts,
                                 std::uint32_t max_group,
                                 std::int32_t* rows_token,
                                 std::int32_t* rows_slot,
                                 const FitqScratch& scratch,
                                 hipStream_t stream) {
  if (slots == 0U || used == 0U || num_experts == 0U || num_experts > 512U ||
      (max_group != 4U && max_group != 8U) || ids == nullptr ||
      rows_token == nullptr || rows_slot == nullptr ||
      scratch.decode_groups == nullptr || scratch.decode_num_groups == nullptr)
    return false;
  FitqBuildDecodeGroupsDirectKernel<<<1, 512, 0, stream>>>(
      ids, slots, used, num_experts, max_group, rows_token, rows_slot,
      reinterpret_cast<uint2*>(scratch.decode_groups),
      scratch.decode_num_groups);
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeGateUpGeGluDecodeGrouped(
    const FitqExpertStack& gate_up, const float* x,
    const std::int32_t* rows_token, const std::int32_t* rows_slot, float* out,
    std::uint32_t n_tokens, std::uint32_t used, const FitqScratch& scratch,
    hipStream_t stream, hipEvent_t ev_after_rot, std::uint32_t max_group) {
  const std::uint32_t slots = n_tokens * used;
  const std::uint32_t half_n = gate_up.N >> 1;
  if (slots == 0U || !gate_up.fused_gate_up || (half_n % 64U) != 0U ||
      (gate_up.K % 16U) != 0U || gate_up.K > 4096U ||
      n_tokens > scratch.max_act_rows || slots > scratch.max_act_rows ||
      scratch.decode_groups == nullptr || scratch.decode_num_groups == nullptr ||
      static_cast<std::size_t>(n_tokens) * gate_up.K > scratch.act_i8_bytes)
    return false;
  if (gate_up.rot_out == 128U && (half_n % 128U) != 0U)
    return false;
  if (!FitqRotateQuantizeA8(x, gate_up.sign_in, nullptr, n_tokens, gate_up.K,
                            gate_up.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  if (gate_up.rot_out == 64U || (half_n % 128U) != 0U) {
    const dim3 grid(half_n / 64U, slots);
    if (max_group == 8U && gate_up.K <= 2816U) {
      FitqMoeGateUpGeGluDecodeGrouped64Kernel<8, 704><<<grid, 256, 0, stream>>>(
          gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
          reinterpret_cast<const uint2*>(scratch.decode_groups),
          scratch.decode_num_groups, rows_token, rows_slot, out);
    } else {
      FitqMoeGateUpGeGluDecodeGrouped64Kernel<4, 1024><<<grid, 256, 0, stream>>>(
          gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
          reinterpret_cast<const uint2*>(scratch.decode_groups),
          scratch.decode_num_groups, rows_token, rows_slot, out);
    }
  } else {
    const dim3 grid(half_n / 128U, slots);
    if (max_group == 8U && gate_up.K <= 2816U) {
      FitqMoeGateUpGeGluDecodeGrouped128Kernel<8, 704><<<grid, 512, 0, stream>>>(
          gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
          reinterpret_cast<const uint2*>(scratch.decode_groups),
          scratch.decode_num_groups, rows_token, rows_slot, out);
    } else {
      FitqMoeGateUpGeGluDecodeGrouped128Kernel<4, 1024><<<grid, 512, 0, stream>>>(
          gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
          reinterpret_cast<const uint2*>(scratch.decode_groups),
          scratch.decode_num_groups, rows_token, rows_slot, out);
    }
  }
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeDownDecodeGrouped(const FitqExpertStack& down, const float* x,
                              const std::int32_t* ids,
                              const std::int32_t* rows_slot, float* out,
                              std::uint32_t n_tokens, std::uint32_t used,
                              const FitqScratch& scratch, hipStream_t stream,
                              hipEvent_t ev_after_rot,
                              std::uint32_t max_group) {
  const std::uint32_t slots = n_tokens * used;
  if (slots == 0U || (down.N % 128U) != 0U || (down.K % 16U) != 0U ||
      down.K > 4096U || slots > scratch.max_act_rows ||
      scratch.decode_groups == nullptr || scratch.decode_num_groups == nullptr ||
      static_cast<std::size_t>(slots) * down.K > scratch.act_i8_bytes)
    return false;
  if (!FitqRotateQuantizeA8(x, down.sign_in,
                            down.shared_sign_in ? nullptr : ids, slots, down.K,
                            down.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  const dim3 grid(down.N / 128U, slots);
  if (max_group == 8U && down.K <= 1024U) {
    FitqMoeDownDecodeGroupedKernel<8, 256><<<grid, 256, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum,
        reinterpret_cast<const uint2*>(scratch.decode_groups),
        scratch.decode_num_groups, rows_slot, out);
  } else if (max_group == 8U && down.K <= 2816U) {
    FitqMoeDownDecodeGroupedKernel<8, 704><<<grid, 256, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum,
        reinterpret_cast<const uint2*>(scratch.decode_groups),
        scratch.decode_num_groups, rows_slot, out);
  } else {
    FitqMoeDownDecodeGroupedKernel<4, 1024><<<grid, 256, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum,
        reinterpret_cast<const uint2*>(scratch.decode_groups),
        scratch.decode_num_groups, rows_slot, out);
  }
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeGateUpGeGluPrefill(const FitqExpertStack& gate_up,
                               const __half* x_half, const std::int32_t* tiles,
                               std::uint32_t n_tiles,
                               const std::int32_t* bounds,
                               const std::int32_t* rows_token,
                               const std::int32_t* rows_slot, float* out_f32,
                               std::uint32_t n_tokens,
                               const FitqScratch& scratch, hipStream_t stream,
                               hipEvent_t ev_after_rot, __half* out_f16,
                               const FitqCodeBuckets* buckets) {
  const std::uint32_t half_n = gate_up.N >> 1;
  if (n_tiles == 0U)
    return true;
  if (!gate_up.fused_gate_up || (half_n % 64U) != 0U ||
      (gate_up.K % 16U) != 0U || gate_up.K > 4096U ||
      n_tokens > scratch.max_act_rows ||
      static_cast<std::size_t>(n_tokens) * gate_up.K > scratch.act_i8_bytes)
    return false;
  if (gate_up.rot_out == 128U && (half_n % 128U) != 0U)
    return false;
  if (!FitqRotateQuantizeA8Half(x_half, gate_up.sign_in, nullptr, n_tokens,
                                gate_up.K, gate_up.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  LaunchGateUpPrefillBuckets(gate_up, scratch, tiles, n_tiles, bounds,
                             rows_token, rows_slot, out_f32, out_f16, buckets,
                             stream);
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeDownPrefill(const FitqExpertStack& down, const float* x,
                        const std::int32_t* ids, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* bounds,
                        const std::int32_t* rows_slot, float* out_f32,
                        __half* out_f16, std::uint32_t slots,
                        const FitqScratch& scratch, hipStream_t stream,
                        hipEvent_t ev_after_rot,
                        const FitqCodeBuckets* buckets) {
  if (n_tiles == 0U)
    return true;
  if ((down.N % 128U) != 0U || (down.K % 16U) != 0U || down.K > 4096U ||
      slots > scratch.max_act_rows ||
      static_cast<std::size_t>(slots) * down.K > scratch.act_i8_bytes)
    return false;
  if (!FitqRotateQuantizeA8(x, down.sign_in,
                            down.shared_sign_in ? nullptr : ids, slots, down.K,
                            down.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  LaunchDownPrefillBuckets(down, scratch, tiles, n_tiles, bounds, rows_slot,
                           out_f32, out_f16, buckets, stream);
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeDownPrefillHalf(const FitqExpertStack& down, const __half* x_half,
                            const std::int32_t* ids, const std::int32_t* tiles,
                            std::uint32_t n_tiles, const std::int32_t* bounds,
                            const std::int32_t* rows_slot, float* out_f32,
                            __half* out_f16, std::uint32_t slots,
                            const FitqScratch& scratch, hipStream_t stream,
                            hipEvent_t ev_after_rot,
                            const FitqCodeBuckets* buckets) {
  if (n_tiles == 0U)
    return true;
  if ((down.N % 128U) != 0U || (down.K % 16U) != 0U || down.K > 4096U ||
      slots > scratch.max_act_rows ||
      static_cast<std::size_t>(slots) * down.K > scratch.act_i8_bytes)
    return false;
  if (!FitqRotateQuantizeA8Half(x_half, down.sign_in,
                                down.shared_sign_in ? nullptr : ids, slots,
                                down.K, down.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  LaunchDownPrefillBuckets(down, scratch, tiles, n_tiles, bounds, rows_slot,
                           out_f32, out_f16, buckets, stream);
  return hipGetLastError() == hipSuccess;
}

namespace {

__global__ void HouseholderRowsF32Kernel(float* __restrict__ y,
                                         std::uint32_t H,
                                         const float* __restrict__ v_unit,
                                         float lam) {
  const std::uint32_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  float* yr = y + static_cast<std::size_t>(row) * H;

  float acc = 0.0F;
  for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < H; i += 256U)
    acc += yr[i] * v_unit[i];

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, 32);

  __shared__ float s_wave[8];
  if (lane == 0)
    s_wave[wave] = acc;
  __syncthreads();

  float total = 0.0F;
  if (wave == 0) {
    total = (lane < 8) ? s_wave[lane] : 0.0F;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      total += __shfl_xor(total, off, 32);
    if (lane == 0)
      s_wave[0] = total * lam;
  }
  __syncthreads();

  const float scale = s_wave[0];
  if (scale == 0.0F)
    return;
  for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < H; i += 256U)
    yr[i] -= scale * v_unit[i];
}

}  // namespace

bool FitqHouseholderRowsF32(float* y, std::uint32_t rows, std::uint32_t H,
                            const float* v_unit, float lam,
                            hipStream_t stream) {
  if (rows == 0U || H == 0U || v_unit == nullptr || lam == 0.0F)
    return true;
  hipLaunchKernelGGL(HouseholderRowsF32Kernel, dim3(rows), dim3(256), 0, stream,
                     y, H, v_unit, lam);
  return hipGetLastError() == hipSuccess;
}

// ============================================================================
// Dense 2D FITQ projections (Gemma 4 31B, per-256-block dynamic A8)
// ============================================================================
namespace {

// ---- Dense Kernel 1a: Zero-LDS register-only rot_in in {1, 64, 128, 256} ----
// Grid: (K / 256, rows), Block: 32 threads (1 wave32 per 256-element block).
template <typename InT, int RotIn>
__global__ __launch_bounds__(32) void FitqDenseRotSmallBlockKernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    std::uint32_t K, std::int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale, std::int32_t* __restrict__ act_sum) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint32_t n_blocks = K >> 8;
  const std::uint32_t base = blk << 8;
  const InT* x_row = x + static_cast<std::size_t>(row) * K;

  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t c =
        base + static_cast<std::uint32_t>(i * 32) + static_cast<std::uint32_t>(lane);
    float val = LoadInputF32(x_row, c);
    if constexpr (RotIn > 1)
      val *= SignFactor(sign_in, c);
    v[i] = val;
  }

  if constexpr (RotIn > 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = v[i];
      float b = __shfl_xor(a, 1, 32);
      a = (lane & 1) ? (b - a) : (a + b);
      b = __shfl_xor(a, 2, 32);
      a = (lane & 2) ? (b - a) : (a + b);
      b = __shfl_xor(a, 4, 32);
      a = (lane & 4) ? (b - a) : (a + b);
      b = __shfl_xor(a, 8, 32);
      a = (lane & 8) ? (b - a) : (a + b);
      b = __shfl_xor(a, 16, 32);
      v[i] = (lane & 16) ? (b - a) : (a + b);
    }
    if constexpr (RotIn == 64) {
      constexpr float kInv = 0.125F;
      float t0 = v[0] + v[1], t1 = v[0] - v[1];
      float t2 = v[2] + v[3], t3 = v[2] - v[3];
      float t4 = v[4] + v[5], t5 = v[4] - v[5];
      float t6 = v[6] + v[7], t7 = v[6] - v[7];
      v[0] = t0 * kInv; v[1] = t1 * kInv;
      v[2] = t2 * kInv; v[3] = t3 * kInv;
      v[4] = t4 * kInv; v[5] = t5 * kInv;
      v[6] = t6 * kInv; v[7] = t7 * kInv;
    } else if constexpr (RotIn == 128) {
      const float kInv = 1.0F / sqrtf(128.0F);
      float t0 = v[0] + v[1], t1 = v[0] - v[1];
      float t2 = v[2] + v[3], t3 = v[2] - v[3];
      float t4 = v[4] + v[5], t5 = v[4] - v[5];
      float t6 = v[6] + v[7], t7 = v[6] - v[7];
      v[0] = (t0 + t2) * kInv; v[2] = (t0 - t2) * kInv;
      v[1] = (t1 + t3) * kInv; v[3] = (t1 - t3) * kInv;
      v[4] = (t4 + t6) * kInv; v[6] = (t4 - t6) * kInv;
      v[5] = (t5 + t7) * kInv; v[7] = (t5 - t7) * kInv;
    } else if constexpr (RotIn == 256) {
      constexpr float kInv = 0.0625F;
      float t0 = v[0] + v[1], t1 = v[0] - v[1];
      float t2 = v[2] + v[3], t3 = v[2] - v[3];
      float t4 = v[4] + v[5], t5 = v[4] - v[5];
      float t6 = v[6] + v[7], t7 = v[6] - v[7];
      float u0 = t0 + t2, u2 = t0 - t2;
      float u1 = t1 + t3, u3 = t1 - t3;
      float u4 = t4 + t6, u6 = t4 - t6;
      float u5 = t5 + t7, u7 = t5 - t7;
      v[0] = (u0 + u4) * kInv; v[4] = (u0 - u4) * kInv;
      v[1] = (u1 + u5) * kInv; v[5] = (u1 - u5) * kInv;
      v[2] = (u2 + u6) * kInv; v[6] = (u2 - u6) * kInv;
      v[3] = (u3 + u7) * kInv; v[7] = (u3 - u7) * kInv;
    }
  }

  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
  amax = fmaxf(amax, 1e-8F);
  const float inv_s = 127.0F / amax;

  std::int8_t* dst = act_i8 + static_cast<std::size_t>(row) * K + base;
  std::int32_t sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = max(-127, min(127, __float2int_rn(v[i] * inv_s)));
    dst[static_cast<std::uint32_t>(i * 32) + static_cast<std::uint32_t>(lane)] =
        static_cast<std::int8_t>(q);
    sum += q;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_xor(sum, off, 32);
  if (lane == 0) {
    const std::size_t bidx = static_cast<std::size_t>(row) * n_blocks + blk;
    act_scale[bidx] = amax / 127.0F;
    act_sum[bidx] = sum;
  }
}

// ---- Dense Kernel 1b: LDS FWHT for rot_in in {512, 1024, 2048, 4096} ----
// Grid: (K / rot_in, rows), Block: 256 threads (8 waves).
template <typename InT>
__global__ __launch_bounds__(256) void FitqDenseRotLargeBlockKernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    std::uint32_t K, std::uint32_t rot_in, std::int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale, std::int32_t* __restrict__ act_sum) {
  const std::uint32_t seg = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const std::uint32_t seg_base = seg * rot_in;
  const std::uint32_t n_blocks = K >> 8;
  const InT* x_row = x + static_cast<std::size_t>(row) * K;

  __shared__ float s_x[4096];
  for (std::uint32_t c = static_cast<std::uint32_t>(tid); c < rot_in; c += 256U) {
    s_x[c] = LoadInputF32(x_row, seg_base + c) * SignFactor(sign_in, seg_base + c);
  }
  __syncthreads();

  const std::uint32_t half_b = rot_in >> 1;
  unsigned shift = 0U;
  for (std::uint32_t h = 1U; h < rot_in; h <<= 1, ++shift) {
    const std::uint32_t mask = h - 1U;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < half_b;
         idx += 256U) {
      const std::uint32_t grp = idx >> shift;
      const std::uint32_t j = idx & mask;
      const std::uint32_t p = (grp << (shift + 1U)) + j;
      const float a = s_x[p];
      const float b = s_x[p + h];
      s_x[p] = a + b;
      s_x[p + h] = a - b;
    }
    __syncthreads();
  }

  const float inv_sqrt = 1.0F / sqrtf(static_cast<float>(rot_in));
  const std::uint32_t sub_blocks = rot_in >> 8;
  std::int8_t* dst_row = act_i8 + static_cast<std::size_t>(row) * K;
  for (std::uint32_t sb = static_cast<std::uint32_t>(wave); sb < sub_blocks;
       sb += 8U) {
    float v[8];
    float amax = 0.0F;
    const std::uint32_t s_base = sb << 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = s_x[s_base + static_cast<std::uint32_t>(i * 32) +
                          static_cast<std::uint32_t>(lane)] *
                      inv_sqrt;
      v[i] = r;
      amax = fmaxf(amax, fabsf(r));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    amax = fmaxf(amax, 1e-8F);
    const float inv_s = 127.0F / amax;

    const std::uint32_t blk = seg * sub_blocks + sb;
    std::int8_t* dst = dst_row + (blk << 8);
    std::int32_t sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int q = max(-127, min(127, __float2int_rn(v[i] * inv_s)));
      dst[static_cast<std::uint32_t>(i * 32) + static_cast<std::uint32_t>(lane)] =
          static_cast<std::int8_t>(q);
      sum += q;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off, 32);
    if (lane == 0) {
      const std::size_t bidx = static_cast<std::size_t>(row) * n_blocks + blk;
      act_scale[bidx] = amax / 127.0F;
      act_sum[bidx] = sum;
    }
  }
}

template <typename InT>
bool LaunchDenseRotate(const InT* x, const std::uint32_t* sign_in,
                       std::uint32_t rows, std::uint32_t K,
                       std::uint32_t rot_in, const FitqDenseScratch& scratch,
                       hipStream_t stream) {
  const std::uint32_t n_blocks = K >> 8;
  switch (rot_in) {
    case 1U:
      hipLaunchKernelGGL((FitqDenseRotSmallBlockKernel<InT, 1>),
                         dim3(n_blocks, rows), dim3(32), 0, stream, x, sign_in,
                         K, scratch.act_i8, scratch.act_scale, scratch.act_sum);
      return hipGetLastError() == hipSuccess;
    case 64U:
      hipLaunchKernelGGL((FitqDenseRotSmallBlockKernel<InT, 64>),
                         dim3(n_blocks, rows), dim3(32), 0, stream, x, sign_in,
                         K, scratch.act_i8, scratch.act_scale, scratch.act_sum);
      return hipGetLastError() == hipSuccess;
    case 128U:
      hipLaunchKernelGGL((FitqDenseRotSmallBlockKernel<InT, 128>),
                         dim3(n_blocks, rows), dim3(32), 0, stream, x, sign_in,
                         K, scratch.act_i8, scratch.act_scale, scratch.act_sum);
      return hipGetLastError() == hipSuccess;
    case 256U:
      hipLaunchKernelGGL((FitqDenseRotSmallBlockKernel<InT, 256>),
                         dim3(n_blocks, rows), dim3(32), 0, stream, x, sign_in,
                         K, scratch.act_i8, scratch.act_scale, scratch.act_sum);
      return hipGetLastError() == hipSuccess;
    case 512U:
    case 1024U:
    case 2048U:
    case 4096U:
      if ((K % rot_in) != 0U)
        return false;
      hipLaunchKernelGGL((FitqDenseRotLargeBlockKernel<InT>),
                         dim3(K / rot_in, rows), dim3(256), 0, stream, x,
                         sign_in, K, rot_in, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum);
      return hipGetLastError() == hipSuccess;
    default:
      return false;
  }
}

// ---- In-register 128-point inverse output rotation (zero LDS) ----
__device__ __forceinline__ void UnrotateOut128Reg(
    float v[4], const std::uint32_t* __restrict__ out_signs,
    std::uint32_t row_base, std::uint32_t rot_out, int lane) {
  if (rot_out == 128U) {
    const float inv_sqrt = 1.0F / sqrtf(128.0F);
    Wht128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= inv_sqrt * SignFactor(out_signs, row_base + lane * 4 + i);
  } else if (rot_out == 64U) {
    constexpr float kInvSqrt64 = 0.125F;
    Wht64(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= kInvSqrt64 * SignFactor(out_signs, row_base + lane * 4 + i);
  }
}

// ---- Dense Kernel 2: Zero-LDS Split-K Decode / Verify (1 <= n <= 16) ----
// Grid: (N / 128, split_k), Block: 128 threads (4 waves, 1 thread/row).
// Uses branchless 2-tile ping-pong pipelining (prevents LLVM vmcnt(0) stalls on
// 2-load codes t4/t6 and tiled plain8), branchless batched s_load_b128 +
// interleaved Sdot4 for MTP verify (n=2..16), zero LDS and zero barriers.
// `split_k` depends only on (N, K, part_cap_floats), keeping row 0 bit-exact
// across n=1..16 for MTP.
std::uint32_t ChooseDenseDecodeSplitK(std::uint32_t N, std::uint32_t n_blocks,
                                      std::size_t part_cap_floats) noexcept {
  const std::size_t per_sk = static_cast<std::size_t>(16U) * N;
  if (per_sk == 0U || part_cap_floats < per_sk || n_blocks <= 1U)
    return 1U;
  std::uint32_t max_sk = static_cast<std::uint32_t>(part_cap_floats / per_sk);
  if (max_sk > 8U)
    max_sk = 8U;
  if (max_sk > n_blocks)
    max_sk = n_blocks;
  const std::uint32_t n_blks = N >> 7;
  std::uint32_t want = (240U + n_blks - 1U) / n_blks;
  if (want > max_sk)
    want = max_sk;
  if (want < 1U)
    want = 1U;
  const std::uint32_t hi = (want + 3U < max_sk) ? (want + 3U) : max_sk;
  for (std::uint32_t s = want; s <= hi; ++s) {
    if ((n_blocks % s) == 0U)
      return s;
  }
  if (want > 1U && (n_blocks % (want - 1U)) == 0U)
    return want - 1U;
  return want;
}

template <int Code, int StaticW, bool IsPlain8, int MaxM>
__global__ __launch_bounds__(128) void FitqDenseDecodeSplitK128Kernel(
    FitqDenseMatrix mat, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    std::uint32_t n, std::uint32_t split_k, float* __restrict__ part_out) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t sk = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(tid >> 4);
  const int r_in_tile = tid & 15;
  const int half_base = tid & 16;
  const std::uint32_t row = blk * 128U + static_cast<std::uint32_t>(tid);

  const std::uint32_t n_blocks = mat.K >> 8;
  const std::uint32_t nt_k = mat.K >> 4;
  const auto* act_v4 = reinterpret_cast<const uint4*>(act_i8);

  float acc[MaxM];
#pragma unroll
  for (int m = 0; m < MaxM; ++m)
    acc[m] = 0.0F;

  for (std::uint32_t b = sk; b < n_blocks; b += split_k) {
    std::int32_t dot[MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m)
      dot[m] = 0;

    // Clamped per-token activation pointers for branchless batched s_load_b128.
    const uint4* a_row[MaxM];
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      const std::uint32_t mm =
          (static_cast<std::uint32_t>(m) < n) ? static_cast<std::uint32_t>(m)
                                              : (n - 1U);
      a_row[m] = act_v4 + static_cast<std::size_t>(mm) * nt_k + b * 16U;
    }

    const auto dot_tile = [&](const std::uint32_t q[4], std::uint32_t dt) {
      if constexpr (MaxM == 1) {
        const uint4 a4 = act_v4[b * 16U + dt];
        dot[0] = Sdot4(q[0], a4.x, dot[0]);
        dot[0] = Sdot4(q[1], a4.y, dot[0]);
        dot[0] = Sdot4(q[2], a4.z, dot[0]);
        dot[0] = Sdot4(q[3], a4.w, dot[0]);
      } else if constexpr (MaxM == 8) {
        uint4 a4[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
          a4[m] = a_row[m][dt];
#pragma unroll
        for (int m = 0; m < 8; ++m)
          dot[m] = Sdot4(q[0], a4[m].x, dot[m]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          dot[m] = Sdot4(q[1], a4[m].y, dot[m]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          dot[m] = Sdot4(q[2], a4[m].z, dot[m]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          dot[m] = Sdot4(q[3], a4[m].w, dot[m]);
      } else {
        // MaxM == 16: two 8-token scalar-load clauses (keeps SGPRs <= 72).
        {
          uint4 a4[8];
#pragma unroll
          for (int m = 0; m < 8; ++m)
            a4[m] = a_row[m][dt];
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[m] = Sdot4(q[0], a4[m].x, dot[m]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[m] = Sdot4(q[1], a4[m].y, dot[m]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[m] = Sdot4(q[2], a4[m].z, dot[m]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[m] = Sdot4(q[3], a4[m].w, dot[m]);
        }
        {
          uint4 a4[8];
#pragma unroll
          for (int m = 0; m < 8; ++m)
            a4[m] = a_row[8 + m][dt];
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[8 + m] = Sdot4(q[0], a4[m].x, dot[8 + m]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[8 + m] = Sdot4(q[1], a4[m].y, dot[8 + m]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[8 + m] = Sdot4(q[2], a4[m].z, dot[8 + m]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            dot[8 + m] = Sdot4(q[3], a4[m].w, dot[8 + m]);
        }
      }
    };

    if constexpr (IsPlain8) {
      // Block-tiled [N/128][K/16][128_rows][16_cols]: all 128 threads read 2 KiB
      // contiguous per K-tile (32 KiB sequential stream per 256-col block, zero
      // power-of-2 L1D/DRAM aliasing) with branchless 2-tile ping-pong prefetch.
      const auto* tile_v4 =
          reinterpret_cast<const uint4*>(mat.plain8_s8) +
          (static_cast<std::size_t>(blk) * nt_k + b * 16U) * 128ULL +
          static_cast<std::uint32_t>(tid);
      uint4 cur = tile_v4[0U];
#pragma clang loop unroll(disable)
      for (std::uint32_t dt = 0; dt < 14U; dt += 2U) {
        const uint4 odd = tile_v4[(dt + 1U) * 128U];
        __builtin_amdgcn_sched_barrier(0);
        const std::uint32_t q0[4] = {cur.x, cur.y, cur.z, cur.w};
        dot_tile(q0, dt);
        const uint4 nxt = tile_v4[(dt + 2U) * 128U];
        __builtin_amdgcn_sched_barrier(0);
        const std::uint32_t q1[4] = {odd.x, odd.y, odd.z, odd.w};
        dot_tile(q1, dt + 1U);
        cur = nxt;
      }
      {
        const uint4 odd = tile_v4[15U * 128U];
        __builtin_amdgcn_sched_barrier(0);
        const std::uint32_t q0[4] = {cur.x, cur.y, cur.z, cur.w};
        dot_tile(q0, 14U);
        const std::uint32_t q1[4] = {odd.x, odd.y, odd.z, odd.w};
        dot_tile(q1, 15U);
      }
    } else {
      const std::uint64_t row_tile_base =
          static_cast<std::uint64_t>(ti) * nt_k +
          static_cast<std::uint64_t>(b) * 16U;
      const std::uint32_t* tbase =
          mat.streams + row_tile_base * static_cast<std::uint64_t>(StaticW);
      TileWords cur = LoadTileWordsStatic<Code>(tbase, r_in_tile);
#pragma clang loop unroll(disable)
      for (std::uint32_t dt = 0; dt < 14U; dt += 2U) {
        const TileWords odd = LoadTileWordsStatic<Code>(
            tbase + static_cast<std::uint64_t>(dt + 1U) * StaticW, r_in_tile);
        __builtin_amdgcn_sched_barrier(0);
        std::uint32_t q0[4];
        DecodeTileFromWordsStatic<Code>(cur, r_in_tile, half_base, q0);
        dot_tile(q0, dt);
        const TileWords nxt = LoadTileWordsStatic<Code>(
            tbase + static_cast<std::uint64_t>(dt + 2U) * StaticW, r_in_tile);
        __builtin_amdgcn_sched_barrier(0);
        std::uint32_t q1[4];
        DecodeTileFromWordsStatic<Code>(odd, r_in_tile, half_base, q1);
        dot_tile(q1, dt + 1U);
        cur = nxt;
      }
      {
        const TileWords odd =
            LoadTileWordsStatic<Code>(tbase + 15ULL * StaticW, r_in_tile);
        __builtin_amdgcn_sched_barrier(0);
        std::uint32_t q0[4];
        DecodeTileFromWordsStatic<Code>(cur, r_in_tile, half_base, q0);
        dot_tile(q0, 14U);
        std::uint32_t q1[4];
        DecodeTileFromWordsStatic<Code>(odd, r_in_tile, half_base, q1);
        dot_tile(q1, 15U);
      }
    }

    if constexpr (MaxM == 1) {
      const float sc = act_scale[b];
      const float sm = static_cast<float>(act_sum[b]);
      acc[0] = fmaf(static_cast<float>(dot[0]) - mat.c_shift * sm, sc, acc[0]);
    } else {
#pragma unroll
      for (int m = 0; m < MaxM; ++m) {
        if (static_cast<std::uint32_t>(m) < n) {
          const std::size_t bidx = static_cast<std::size_t>(m) * n_blocks + b;
          const float sc = act_scale[bidx];
          const float sm = static_cast<float>(act_sum[bidx]);
          acc[m] =
              fmaf(static_cast<float>(dot[m]) - mat.c_shift * sm, sc, acc[m]);
        }
      }
    }
  }

  if constexpr (MaxM == 1) {
    part_out[static_cast<std::size_t>(sk) * mat.N + row] = acc[0];
  } else {
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (static_cast<std::uint32_t>(m) < n) {
        part_out[(static_cast<std::size_t>(sk) * n +
                  static_cast<std::uint32_t>(m)) *
                     mat.N +
                 row] = acc[m];
      }
    }
  }
}

// ---- Dense Kernel 2b: Zero-LDS 1-Wave Split-K Reduce + R_out^-1 ----
// Grid: (N / 128, n), Block: 32 threads (1 wave, 0 LDS).
__global__ __launch_bounds__(32) void FitqDenseDecodeReduce128Kernel(
    FitqDenseMatrix mat, const float* __restrict__ part, std::uint32_t n,
    std::uint32_t split_k, float* __restrict__ y_out) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t m = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint32_t row_base = blk * 128U;

  float v[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t sk = 0; sk < split_k; ++sk) {
    const float4 p = reinterpret_cast<const float4*>(
        part + (static_cast<std::size_t>(sk) * n + m) * mat.N + row_base)[lane];
    v[0] += p.x;
    v[1] += p.y;
    v[2] += p.z;
    v[3] += p.w;
  }
  const float4 sr = LoadVec4F32(mat.s_row + row_base, lane);
  v[0] *= mat.unit * sr.x;
  v[1] *= mat.unit * sr.y;
  v[2] *= mat.unit * sr.z;
  v[3] *= mat.unit * sr.w;

  UnrotateOut128Reg(v, mat.out_signs, row_base, mat.rot_out, lane);

  reinterpret_cast<float4*>(
      y_out + static_cast<std::size_t>(m) * mat.N + row_base)[lane] =
      make_float4(v[0], v[1], v[2], v[3]);
}

// ---- Dense Kernel 2c: Zero-LDS 1-Wave Split-K Reduce + R_out^-1 + GeGLU ----
// Grid: (N / 128, n), Block: 32 threads (1 wave, 0 LDS).
__global__ __launch_bounds__(32) void FitqDenseDecodeReduceGeGlu128Kernel(
    FitqDenseMatrix gate, FitqDenseMatrix up,
    const float* __restrict__ part_g, const float* __restrict__ part_u,
    std::uint32_t n, std::uint32_t split_k, float* __restrict__ out_f32) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t m = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint32_t row_base = blk * 128U;

  float vg[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float vu[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t sk = 0; sk < split_k; ++sk) {
    const std::size_t off =
        (static_cast<std::size_t>(sk) * n + m) * gate.N + row_base;
    const float4 pg = reinterpret_cast<const float4*>(part_g + off)[lane];
    const float4 pu = reinterpret_cast<const float4*>(part_u + off)[lane];
    vg[0] += pg.x;
    vg[1] += pg.y;
    vg[2] += pg.z;
    vg[3] += pg.w;
    vu[0] += pu.x;
    vu[1] += pu.y;
    vu[2] += pu.z;
    vu[3] += pu.w;
  }
  const float4 srg = LoadVec4F32(gate.s_row + row_base, lane);
  const float4 sru = LoadVec4F32(up.s_row + row_base, lane);
  vg[0] *= gate.unit * srg.x;
  vg[1] *= gate.unit * srg.y;
  vg[2] *= gate.unit * srg.z;
  vg[3] *= gate.unit * srg.w;
  vu[0] *= up.unit * sru.x;
  vu[1] *= up.unit * sru.y;
  vu[2] *= up.unit * sru.z;
  vu[3] *= up.unit * sru.w;

  UnrotateOut128Reg(vg, gate.out_signs, row_base, gate.rot_out, lane);
  UnrotateOut128Reg(vu, up.out_signs, row_base, up.rot_out, lane);

  reinterpret_cast<float4*>(
      out_f32 + static_cast<std::size_t>(m) * gate.N + row_base)[lane] =
      make_float4(GeluTanhMul(vg[0], vu[0]), GeluTanhMul(vg[1], vu[1]),
                  GeluTanhMul(vg[2], vu[2]), GeluTanhMul(vg[3], vu[3]));
}

// ---- Dense Kernel 3: Prefill (rows > 16) via WmmaI8 (BM=128, BN=128, BK=8) ----

constexpr std::uint32_t kDensePrefillTileRows = 128U;
constexpr std::uint32_t kDensePrefillBkTiles = 8U;

__device__ __forceinline__ void WmmaAccumDense8(
    int32x4_t a0, int32x4_t a1,
    const int32x4_t (&s_b)[kDensePrefillBkTiles][8][16], std::uint32_t dt,
    int sub_lane, int32x8_t acc[8]) {
  // Two-pass (a0 across j=0..7, then a1 across j=0..7) with strict 2-buffer
  // LDS ping-pong (8 VGPRs vs 24 VGPRs triple-buffered b0+b1):
  //  1. Eliminates back-to-back VALU_DEP_1 RAW hazards on acc[j].
  //  2. Cuts peak VGPRs by ~16 so ALL static codes stay <= 192 VGPRs
  //     (8 waves/SIMD on gfx1151: 2x occupancy for GateUpPrefill128).
  int32x4_t b_c = s_b[dt][0][sub_lane];
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    const int32x4_t b_n = s_b[dt][j + 1][sub_lane];
    __builtin_amdgcn_sched_barrier(0);
    acc[j] = WmmaI8(a0, b_c, acc[j]);
    __builtin_amdgcn_sched_barrier(0);
    b_c = b_n;
  }
  const int32x4_t b1_0 = s_b[dt + 1U][0][sub_lane];
  __builtin_amdgcn_sched_barrier(0);
  acc[7] = WmmaI8(a0, b_c, acc[7]);
  __builtin_amdgcn_sched_barrier(0);

  b_c = b1_0;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    const int32x4_t b_n = s_b[dt + 1U][j + 1][sub_lane];
    __builtin_amdgcn_sched_barrier(0);
    acc[j] = WmmaI8(a1, b_c, acc[j]);
    __builtin_amdgcn_sched_barrier(0);
    b_c = b_n;
  }
  acc[7] = WmmaI8(a1, b_c, acc[7]);
}

__device__ __forceinline__ void ExtractAccRow8(const float acc_f[8][8], int j,
                                               float out[8]) {
  switch (j) {
    case 0:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[0][l];
      break;
    case 1:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[1][l];
      break;
    case 2:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[2][l];
      break;
    case 3:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[3][l];
      break;
    case 4:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[4][l];
      break;
    case 5:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[5][l];
      break;
    case 6:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[6][l];
      break;
    default:
#pragma unroll
      for (int l = 0; l < 8; ++l) out[l] = acc_f[7][l];
      break;
  }
}

// Block-tiled [N/128][K/16][128][16] plain8 WMMA chunk (n_tj == 8):
// all 8 waves read 4 KiB contiguous per dt pair (zero power-of-2 aliasing).
__device__ __forceinline__ void WmmaChunkDensePlain8(
    const std::int8_t* __restrict__ plain8_s8,
    const int32x4_t (&s_b)[kDensePrefillBkTiles][8][16], std::uint32_t ti,
    int sub_lane, int half_id, std::uint32_t nt_k, std::uint32_t tj0,
    int32x8_t acc[8]) {
  const std::uint32_t blk = ti >> 3;
  const std::uint32_t sub_row =
      (ti & 7U) * 16U + static_cast<std::uint32_t>(sub_lane);
  const auto* tile_v4 =
      reinterpret_cast<const int32x4_t*>(plain8_s8) +
      (static_cast<std::size_t>(blk) * nt_k + tj0) * 128ULL + sub_row;
  const std::uint32_t h_off = static_cast<std::uint32_t>(half_id);
  int32x4_t cur = tile_v4[h_off * 128U];
#pragma clang loop unroll(disable)
  for (std::uint32_t dt = 0; dt < kDensePrefillBkTiles; dt += 2U) {
    const int32x4_t qm = cur;
    if (dt + 2U < kDensePrefillBkTiles)
      cur = tile_v4[(dt + 2U + h_off) * 128U];
    int32x4_t qo;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      qo[k] = static_cast<int>(XorLane16U32(static_cast<std::uint32_t>(qm[k])));
    int32x4_t a0, a1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      a0[k] = (half_id == 0) ? qm[k] : qo[k];
      a1[k] = (half_id == 0) ? qo[k] : qm[k];
    }
    WmmaAccumDense8(a0, a1, s_b, dt, sub_lane, acc);
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <int Code, int StaticW>
__device__ __forceinline__ void WmmaChunkDenseTemplated(
    std::uint8_t dyn_code, std::uint32_t dyn_W,
    const std::uint32_t* __restrict__ streams,
    const int32x4_t (&s_b)[kDensePrefillBkTiles][8][16], std::uint32_t ti,
    int sub_lane, int half_id, int half_base, std::uint32_t nt_k,
    std::uint32_t tj0, int32x8_t acc[8]) {
  const std::uint64_t row_base = static_cast<std::uint64_t>(ti) * nt_k + tj0;
  const std::uint64_t tile_stride =
      (Code >= 0) ? static_cast<std::uint64_t>(StaticW)
                  : static_cast<std::uint64_t>(dyn_W);
  const auto load_w = [&](const std::uint32_t* ptr) {
    if constexpr (Code >= 0)
      return LoadTileWordsStatic<Code>(ptr, sub_lane);
    else
      return LoadTileWordsDynamic(dyn_code, ptr, sub_lane);
  };
  const auto decode_w = [&](const TileWords& tw, std::uint32_t qm[4]) {
    if constexpr (Code >= 0)
      DecodeTileFromWordsStatic<Code>(tw, sub_lane, half_base, qm);
    else
      DecodeTileFromWordsDynamic(dyn_code, tw, sub_lane, half_base, qm);
  };

  const std::uint32_t h_off = static_cast<std::uint32_t>(half_id);
  TileWords cur = load_w(streams + (row_base + h_off) * tile_stride);
#pragma clang loop unroll(disable)
  for (std::uint32_t dt = 0; dt < kDensePrefillBkTiles; dt += 2U) {
    std::uint32_t qm[4];
    decode_w(cur, qm);
    if (dt + 2U < kDensePrefillBkTiles)
      cur = load_w(streams + (row_base + dt + 2U + h_off) * tile_stride);
    std::uint32_t qo[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      qo[k] = XorLane16U32(qm[k]);
    int32x4_t a0, a1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
      a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
    }
    WmmaAccumDense8(a0, a1, s_b, dt, sub_lane, acc);
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <int Code, int StaticW, bool IsPlain8>
__global__ __launch_bounds__(256, 2) void FitqDensePrefill128Kernel(
    FitqDenseMatrix mat, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    std::uint32_t rows, float* __restrict__ y_out) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t m0 = blockIdx.y * kDensePrefillTileRows;
  if (m0 >= rows)
    return;
  const int m_rows = static_cast<int>(min(kDensePrefillTileRows, rows - m0));
  const int live_tok_tiles = (m_rows + 15) >> 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::uint32_t n_blocks = mat.K >> 8;
  const std::uint32_t nt_k = mat.K >> 4;
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(wave);

  union SharedBuf {
    int32x4_t b[kDensePrefillBkTiles][8][16];  // 16 KiB
    float epi[8][128];                         // 4 KiB
  };
  __shared__ SharedBuf sh;
  __shared__ float s_sc[128];
  __shared__ float s_sum[128];
  __shared__ float s_sr[128];

  if (tid < 128) {
    s_sr[tid] = __half2float(mat.s_row[blk * 128U + static_cast<std::uint32_t>(tid)]) *
                mat.unit;
  }

  float acc_f[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l)
      acc_f[j][l] = 0.0F;
  }

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  constexpr std::uint32_t kTotalLoad =
      kDensePrefillTileRows * kDensePrefillBkTiles;

  for (std::uint32_t b = 0; b < n_blocks; ++b) {
    if (tid < 128) {
      if (tid < m_rows) {
        const std::size_t bidx =
            static_cast<std::size_t>(m0 + static_cast<std::uint32_t>(tid)) *
                n_blocks +
            b;
        s_sc[tid] = act_scale[bidx];
        s_sum[tid] = static_cast<float>(act_sum[bidx]);
      } else {
        s_sc[tid] = 0.0F;
        s_sum[tid] = 0.0F;
      }
    }

    int32x8_t acc_i[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc_i[j] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma clang loop unroll(disable)
    for (std::uint32_t sub = 0; sub < 2U; ++sub) {
      const std::uint32_t tj0 = b * 16U + sub * 8U;
#pragma unroll
      for (std::uint32_t idx = static_cast<std::uint32_t>(tid);
           idx < kTotalLoad; idx += 256U) {
        const std::uint32_t m = idx >> 3;
        const std::uint32_t dt = idx & 7U;
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(m0 + m) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
      __syncthreads();

      if constexpr (IsPlain8) {
        WmmaChunkDensePlain8(mat.plain8_s8, sh.b, ti, sub_lane, half_id, nt_k,
                             tj0, acc_i);
      } else {
        WmmaChunkDenseTemplated<Code, StaticW>(
            mat.code, mat.W, mat.streams, sh.b, ti, sub_lane, half_id,
            half_base, nt_k, tj0, acc_i);
      }
      if (sub == 0U)
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int dm = j * 16 + sub_lane;
      const float sc = s_sc[dm];
      const float ct = mat.c_shift * s_sum[dm];
#pragma unroll
      for (int l = 0; l < 8; ++l)
        acc_f[j][l] = fmaf(static_cast<float>(acc_i[j][l]) - ct, sc, acc_f[j][l]);
    }
    __syncthreads();
  }

  // Non-unrolled epilogue keeps kernel well inside 32 KiB L0 I-cache.
#pragma clang loop unroll(disable)
  for (int j = 0; j < live_tok_tiles; ++j) {
    float r_acc[8];
    ExtractAccRow8(acc_f, j, r_acc);
#pragma clang loop unroll(disable)
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int rl = wave * 16 + 2 * l + half_id;
          sh.epi[dm][rl] = r_acc[l] * s_sr[rl];
        }
      }
      __syncthreads();
      if (wave < n_grp) {
        UnrotateOut128Wave(sh.epi[wave], mat.out_signs, blk * 128U, mat.rot_out,
                           lane);
        const std::size_t out_row =
            static_cast<std::size_t>(m0 + tok_group + wave) * mat.N +
            blk * 128U;
        reinterpret_cast<float4*>(y_out + out_row)[lane] = make_float4(
            sh.epi[wave][lane * 4 + 0], sh.epi[wave][lane * 4 + 1],
            sh.epi[wave][lane * 4 + 2], sh.epi[wave][lane * 4 + 3]);
      }
      __syncthreads();
    }
  }
}

// ---- Dense Kernel 3b: Fused gate + up + R_out^-1 + GeGLU Prefill (BM=128, BN=128) ----
// Block: 512 threads (8 gate waves + 8 up waves).
template <int Code, int StaticW, bool IsPlain8>
__global__ __launch_bounds__(512, 1) void FitqDenseGateUpGeGluPrefill128Kernel(
    FitqDenseMatrix gate, FitqDenseMatrix up,
    const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
    const std::int32_t* __restrict__ act_sum, std::uint32_t rows,
    float* __restrict__ out_f32, __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t m0 = blockIdx.y * kDensePrefillTileRows;
  if (m0 >= rows)
    return;
  const int m_rows = static_cast<int>(min(kDensePrefillTileRows, rows - m0));
  const int live_tok_tiles = (m_rows + 15) >> 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int is_up = wave >> 3;   // 0 = gate (waves 0..7), 1 = up (waves 8..15)
  const int r_wave = wave & 7;   // 0..7
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const FitqDenseMatrix& mine = is_up ? up : gate;
  const std::uint32_t n_blocks = gate.K >> 8;
  const std::uint32_t nt_k = gate.K >> 4;
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(r_wave);

  union SharedBuf {
    int32x4_t b[kDensePrefillBkTiles][8][16];  // 16 KiB
    struct {
      float g[8][128];  // 4 KiB
      float u[8][128];  // 4 KiB
    } epi;
  };
  __shared__ SharedBuf sh;
  __shared__ float s_sc[128];
  __shared__ float s_sum[128];
  __shared__ float s_srg[128];
  __shared__ float s_sru[128];

  if (tid < 128) {
    const std::uint32_t r = blk * 128U + static_cast<std::uint32_t>(tid);
    s_srg[tid] = __half2float(gate.s_row[r]) * gate.unit;
    s_sru[tid] = __half2float(up.s_row[r]) * up.unit;
  }

  float acc_f[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l)
      acc_f[j][l] = 0.0F;
  }

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  constexpr std::uint32_t kTotalLoad =
      kDensePrefillTileRows * kDensePrefillBkTiles;

  for (std::uint32_t b = 0; b < n_blocks; ++b) {
    if (tid < 128) {
      if (tid < m_rows) {
        const std::size_t bidx =
            static_cast<std::size_t>(m0 + static_cast<std::uint32_t>(tid)) *
                n_blocks +
            b;
        s_sc[tid] = act_scale[bidx];
        s_sum[tid] = static_cast<float>(act_sum[bidx]);
      } else {
        s_sc[tid] = 0.0F;
        s_sum[tid] = 0.0F;
      }
    }

    int32x8_t acc_i[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc_i[j] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma clang loop unroll(disable)
    for (std::uint32_t sub = 0; sub < 2U; ++sub) {
      const std::uint32_t tj0 = b * 16U + sub * 8U;
#pragma unroll
      for (std::uint32_t idx = static_cast<std::uint32_t>(tid);
           idx < kTotalLoad; idx += 512U) {
        const std::uint32_t m = idx >> 3;
        const std::uint32_t dt = idx & 7U;
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(m0 + m) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
      __syncthreads();

      if constexpr (Code >= 0) {
        if constexpr (IsPlain8) {
          WmmaChunkDensePlain8(mine.plain8_s8, sh.b, ti, sub_lane, half_id,
                               nt_k, tj0, acc_i);
        } else {
          WmmaChunkDenseTemplated<Code, StaticW>(
              mine.code, mine.W, mine.streams, sh.b, ti, sub_lane, half_id,
              half_base, nt_k, tj0, acc_i);
        }
      } else {
        if (mine.is_plain8) {
          WmmaChunkDensePlain8(mine.plain8_s8, sh.b, ti, sub_lane, half_id,
                               nt_k, tj0, acc_i);
        } else {
          WmmaChunkDenseTemplated<-1, 0>(mine.code, mine.W, mine.streams, sh.b,
                                         ti, sub_lane, half_id, half_base, nt_k,
                                         tj0, acc_i);
        }
      }
      if (sub == 0U)
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int dm = j * 16 + sub_lane;
      const float sc = s_sc[dm];
      const float ct = mine.c_shift * s_sum[dm];
#pragma unroll
      for (int l = 0; l < 8; ++l)
        acc_f[j][l] = fmaf(static_cast<float>(acc_i[j][l]) - ct, sc, acc_f[j][l]);
    }
    __syncthreads();
  }

  // Non-unrolled epilogue shrinks code size ~8x (80 KiB -> ~10 KiB, fits L0 I$).
#pragma clang loop unroll(disable)
  for (int j = 0; j < live_tok_tiles; ++j) {
    float r_acc[8];
    ExtractAccRow8(acc_f, j, r_acc);
#pragma clang loop unroll(disable)
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        if (is_up == 0) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.g[dm][rl] = r_acc[l] * s_srg[rl];
          }
        } else {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.u[dm][rl] = r_acc[l] * s_sru[rl];
          }
        }
      }
      __syncthreads();
      if (r_wave < n_grp) {
        if (is_up == 0)
          UnrotateOut128Wave(sh.epi.g[r_wave], gate.out_signs, blk * 128U,
                             gate.rot_out, lane);
        else
          UnrotateOut128Wave(sh.epi.u[r_wave], up.out_signs, blk * 128U,
                             up.rot_out, lane);
      }
      __syncthreads();
      if (is_up == 0 && r_wave < n_grp) {
        const float v0 =
            GeluTanhMul(sh.epi.g[r_wave][lane * 4 + 0], sh.epi.u[r_wave][lane * 4 + 0]);
        const float v1 =
            GeluTanhMul(sh.epi.g[r_wave][lane * 4 + 1], sh.epi.u[r_wave][lane * 4 + 1]);
        const float v2 =
            GeluTanhMul(sh.epi.g[r_wave][lane * 4 + 2], sh.epi.u[r_wave][lane * 4 + 2]);
        const float v3 =
            GeluTanhMul(sh.epi.g[r_wave][lane * 4 + 3], sh.epi.u[r_wave][lane * 4 + 3]);
        const std::size_t out_row =
            static_cast<std::size_t>(m0 + tok_group + r_wave) * gate.N +
            blk * 128U;
        if (out_f16 != nullptr) {
          reinterpret_cast<uint2*>(out_f16 + out_row)[lane] =
              PackHalf4(v0, v1, v2, v3);
        } else {
          reinterpret_cast<float4*>(out_f32 + out_row)[lane] =
              make_float4(v0, v1, v2, v3);
        }
      }
      __syncthreads();
    }
  }
}

// ---- Dense Kernel 4: G4LR low-rank delta `y += scale * (x * A^T) * B^T` ----
template <typename InT>
__global__ __launch_bounds__(256) void LowRankProjectAKernel(
    const InT* __restrict__ x, const float* __restrict__ a_dev, float scale,
    std::uint32_t K, std::uint32_t rank, float* __restrict__ lr_tmp) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const InT* xr = x + static_cast<std::size_t>(row) * K;
  const float* ar = a_dev + static_cast<std::size_t>(r) * K;

  float acc = 0.0F;
  for (std::uint32_t c = static_cast<std::uint32_t>(tid); c < K; c += 256U)
    acc = fmaf(LoadInputF32(xr, c), ar[c], acc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, 32);

  __shared__ float s_w[8];
  if (lane == 0)
    s_w[wave] = acc;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0F;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      tot += __shfl_xor(tot, off, 32);
    if (lane == 0)
      lr_tmp[static_cast<std::size_t>(row) * rank + r] = scale * tot;
  }
}

__global__ __launch_bounds__(256) void LowRankAccumBKernel(
    const float* __restrict__ b_dev, const float* __restrict__ lr_tmp,
    std::uint32_t H, std::uint32_t rank, float* __restrict__ y_out) {
  const std::uint32_t h = blockIdx.x * 256U + threadIdx.x;
  const std::uint32_t row = blockIdx.y;
  if (h >= H)
    return;
  const float* br = b_dev + static_cast<std::size_t>(h) * rank;
  const float* tr = lr_tmp + static_cast<std::size_t>(row) * rank;
  float acc = 0.0F;
  for (std::uint32_t r = 0; r < rank; ++r)
    acc = fmaf(br[r], tr[r], acc);
  y_out[static_cast<std::size_t>(row) * H + h] += acc;
}

template <int MaxM>
bool DispatchDenseDecodeSplitK(const FitqDenseMatrix& mat,
                               const FitqDenseScratch& scratch,
                               std::uint32_t rows, std::uint32_t split_k,
                               float* part_out, hipStream_t stream) {
  const dim3 grid(mat.N >> 7, split_k);
  const dim3 block(128);
  if (mat.is_plain8) {
    hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<0, 0, true, MaxM>), grid,
                       block, 0, stream, mat, scratch.act_i8, scratch.act_scale,
                       scratch.act_sum, rows, split_k, part_out);
    return hipGetLastError() == hipSuccess;
  }
  switch (mat.code) {
    case 6:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<6, 48, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
    case 5:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<5, 40, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
    case 4:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<4, 32, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
    case 3:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<3, 28, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
    case 2:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<2, 24, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
    case 1:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<1, 20, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
    default:
      hipLaunchKernelGGL((FitqDenseDecodeSplitK128Kernel<0, 16, false, MaxM>),
                         grid, block, 0, stream, mat, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, split_k,
                         part_out);
      break;
  }
  return hipGetLastError() == hipSuccess;
}

bool LaunchDenseDecodeSplitK(const FitqDenseMatrix& mat,
                             const FitqDenseScratch& scratch,
                             std::uint32_t rows, std::uint32_t split_k,
                             float* part_out, hipStream_t stream) {
  if (rows == 1U)
    return DispatchDenseDecodeSplitK<1>(mat, scratch, rows, split_k, part_out,
                                        stream);
  if (rows <= 8U)
    return DispatchDenseDecodeSplitK<8>(mat, scratch, rows, split_k, part_out,
                                        stream);
  return DispatchDenseDecodeSplitK<16>(mat, scratch, rows, split_k, part_out,
                                       stream);
}

}  // namespace

bool FitqDenseRotateQuantizeBlock256(const float* x_f32, const __half* x_half,
                                     bool use_half,
                                     const std::uint32_t* sign_in,
                                     std::uint32_t rows, std::uint32_t K,
                                     std::uint32_t rot_in,
                                     const FitqDenseScratch& scratch,
                                     hipStream_t stream) {
  if (rows == 0U || K == 0U || (K & 255U) != 0U || rows > scratch.max_rows ||
      K > scratch.max_K) {
    return false;
  }
  if (use_half)
    return LaunchDenseRotate(x_half, sign_in, rows, K, rot_in, scratch, stream);
  return LaunchDenseRotate(x_f32, sign_in, rows, K, rot_in, scratch, stream);
}

bool FitqDenseProject(const FitqDenseMatrix& mat,
                      const FitqDenseScratch& scratch, std::uint32_t rows,
                      float* y_out, hipStream_t stream) {
  if (rows == 0U || (mat.N & 127U) != 0U || (mat.K & 255U) != 0U)
    return false;
  if (rows <= 16U) {
    if (scratch.decode_part == nullptr ||
        scratch.decode_part_floats < static_cast<std::size_t>(16U) * mat.N) {
      return false;
    }
    const std::uint32_t split_k = ChooseDenseDecodeSplitK(
        mat.N, mat.K >> 8, scratch.decode_part_floats);
    if (!LaunchDenseDecodeSplitK(mat, scratch, rows, split_k,
                                 scratch.decode_part, stream)) {
      return false;
    }
    hipLaunchKernelGGL(FitqDenseDecodeReduce128Kernel,
                       dim3(mat.N >> 7, rows), dim3(32), 0, stream, mat,
                       scratch.decode_part, rows, split_k, y_out);
    return hipGetLastError() == hipSuccess;
  }

  const dim3 grid(mat.N >> 7,
                  (rows + kDensePrefillTileRows - 1U) / kDensePrefillTileRows);
  const dim3 block(256);
  if (mat.is_plain8) {
    hipLaunchKernelGGL((FitqDensePrefill128Kernel<0, 0, true>), grid, block, 0,
                       stream, mat, scratch.act_i8, scratch.act_scale,
                       scratch.act_sum, rows, y_out);
    return hipGetLastError() == hipSuccess;
  }
  switch (mat.code) {
    case 6:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<6, 48, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
    case 5:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<5, 40, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
    case 4:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<4, 32, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
    case 3:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<3, 28, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
    case 2:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<2, 24, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
    case 1:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<1, 20, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
    default:
      hipLaunchKernelGGL((FitqDensePrefill128Kernel<0, 16, false>), grid, block,
                         0, stream, mat, scratch.act_i8, scratch.act_scale,
                         scratch.act_sum, rows, y_out);
      break;
  }
  return hipGetLastError() == hipSuccess;
}

bool FitqDenseGateUpGeGlu(const FitqDenseMatrix& gate,
                          const FitqDenseMatrix& up,
                          const FitqDenseScratch& scratch, std::uint32_t rows,
                          float* out_f32, __half* out_f16, hipStream_t stream) {
  if (rows == 0U || gate.N != up.N || gate.K != up.K || (gate.N & 127U) != 0U ||
      (gate.K & 255U) != 0U) {
    return false;
  }
  if (rows <= 16U && out_f16 == nullptr) {
    const std::size_t half_cap =
        (scratch.decode_part_floats >> 1) & ~static_cast<std::size_t>(127U);
    if (scratch.decode_part == nullptr ||
        half_cap < static_cast<std::size_t>(16U) * gate.N) {
      return false;
    }
    const std::uint32_t split_k =
        ChooseDenseDecodeSplitK(gate.N, gate.K >> 8, half_cap);
    float* part_g = scratch.decode_part;
    float* part_u = scratch.decode_part + half_cap;
    if (!LaunchDenseDecodeSplitK(gate, scratch, rows, split_k, part_g,
                                 stream) ||
        !LaunchDenseDecodeSplitK(up, scratch, rows, split_k, part_u, stream)) {
      return false;
    }
    hipLaunchKernelGGL(FitqDenseDecodeReduceGeGlu128Kernel,
                       dim3(gate.N >> 7, rows), dim3(32), 0, stream, gate, up,
                       part_g, part_u, rows, split_k, out_f32);
    return hipGetLastError() == hipSuccess;
  }

  const dim3 grid(gate.N >> 7,
                  (rows + kDensePrefillTileRows - 1U) / kDensePrefillTileRows);
  const dim3 block(512);
  if (gate.is_plain8 == up.is_plain8 &&
      (gate.is_plain8 != 0U || gate.code == up.code)) {
    if (gate.is_plain8) {
      hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<0, 0, true>),
                         grid, block, 0, stream, gate, up, scratch.act_i8,
                         scratch.act_scale, scratch.act_sum, rows, out_f32,
                         out_f16);
      return hipGetLastError() == hipSuccess;
    }
    switch (gate.code) {
      case 6:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<6, 48, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
      case 5:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<5, 40, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
      case 4:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<4, 32, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
      case 3:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<3, 28, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
      case 2:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<2, 24, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
      case 1:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<1, 20, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
      default:
        hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<0, 16, false>),
                           grid, block, 0, stream, gate, up, scratch.act_i8,
                           scratch.act_scale, scratch.act_sum, rows, out_f32,
                           out_f16);
        break;
    }
  } else {
    hipLaunchKernelGGL((FitqDenseGateUpGeGluPrefill128Kernel<-1, 0, false>),
                       grid, block, 0, stream, gate, up, scratch.act_i8,
                       scratch.act_scale, scratch.act_sum, rows, out_f32,
                       out_f16);
  }
  return hipGetLastError() == hipSuccess;
}

bool FitqAddLowRank(const float* x_f32, const __half* x_half, bool use_half,
                    const float* a_dev, const float* b_dev, float scale,
                    std::uint32_t rows, std::uint32_t K, std::uint32_t H,
                    std::uint32_t rank, float* lr_tmp, float* y_out,
                    hipStream_t stream) {
  if (rows == 0U || rank == 0U || scale == 0.0F || a_dev == nullptr ||
      b_dev == nullptr || lr_tmp == nullptr) {
    return true;
  }
  if (use_half) {
    hipLaunchKernelGGL((LowRankProjectAKernel<__half>), dim3(rank, rows),
                       dim3(256), 0, stream, x_half, a_dev, scale, K, rank,
                       lr_tmp);
  } else {
    hipLaunchKernelGGL((LowRankProjectAKernel<float>), dim3(rank, rows),
                       dim3(256), 0, stream, x_f32, a_dev, scale, K, rank,
                       lr_tmp);
  }
  if (hipGetLastError() != hipSuccess)
    return false;
  hipLaunchKernelGGL(LowRankAccumBKernel, dim3((H + 255U) / 256U, rows),
                     dim3(256), 0, stream, b_dev, lr_tmp, H, rank, y_out);
  return hipGetLastError() == hipSuccess;
}

namespace {
__global__ __launch_bounds__(256) void XorBytes80Kernel(std::uint32_t* p,
                                                        std::size_t nwords) {
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < nwords; i += stride) {
    p[i] ^= 0x80808080U;
  }
}
__global__ __launch_bounds__(256) void RepackPlain8Tiles16x16Kernel(
    const uint4* __restrict__ src_v4, uint4* __restrict__ dst_v4,
    std::uint32_t nt_k) {
  const std::uint32_t tj0 = blockIdx.x * 16U;
  const std::uint32_t ti = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t r = tid >> 4;
  const std::uint32_t dt = tid & 15U;

  __shared__ uint4 s_t[16][17];
  uint4 v =
      src_v4[static_cast<std::size_t>(ti * 16U + r) * nt_k + tj0 + dt];
  v.x ^= 0x80808080U;
  v.y ^= 0x80808080U;
  v.z ^= 0x80808080U;
  v.w ^= 0x80808080U;
  s_t[r][dt] = v;
  __syncthreads();

  const std::uint32_t w_dt = tid >> 4;
  const std::uint32_t w_r = tid & 15U;
  const std::uint32_t blk = ti >> 3;
  const std::uint32_t sub_ti = ti & 7U;
  dst_v4[(static_cast<std::size_t>(blk) * nt_k + tj0 + w_dt) * 128ULL +
         sub_ti * 16U + w_r] = s_t[w_r][w_dt];
}
}  // namespace

bool FitqXorBytes80(void* data, std::size_t nbytes, hipStream_t stream) {
  if (data == nullptr || nbytes == 0U)
    return true;
  if ((nbytes & 3U) != 0U)
    return false;
  const std::size_t nwords = nbytes >> 2;
  const std::size_t grid_sz = (nwords + 255U) / 256U;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>(grid_sz < 4096U ? grid_sz : 4096U);
  hipLaunchKernelGGL(XorBytes80Kernel, dim3(blocks), dim3(256), 0, stream,
                     static_cast<std::uint32_t*>(data), nwords);
  return hipGetLastError() == hipSuccess;
}

bool FitqRepackPlain8Tiles16x16(const void* src_u8, void* dst_s8_tiled,
                                std::uint32_t N, std::uint32_t K,
                                hipStream_t stream) {
  if (src_u8 == nullptr || dst_s8_tiled == nullptr || N == 0U || K == 0U ||
      (N & 127U) != 0U || (K & 255U) != 0U) {
    return false;
  }
  const std::uint32_t nt_k = K >> 4;
  hipLaunchKernelGGL(RepackPlain8Tiles16x16Kernel, dim3(K >> 8, N >> 4),
                     dim3(256), 0, stream,
                     static_cast<const uint4*>(src_u8),
                     static_cast<uint4*>(dst_s8_tiled), nt_k);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::ext::gemma4_fitq::rocm
