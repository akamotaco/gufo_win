// FITQ ROCm/HIP kernels for AMD gfx11 wave32 (Strix Halo gfx1151).
// Implements §6.2–§6.3 branchless lookup-free trellis decoding with wave32
// __shfl coalesced tile loading, §7 Hadamard rotations (DPP register Wht128 /
// hybrid LDS Wht512), §9.3 signed A8 int8*int8 dot products via v_dot4_i32_i8
// (decode) and RDNA3 matrix-core v_wmma_i32_16x16x16_iu8_w32 (BN=64 prefill).
#include "fitq/rocm/fitq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gufo::ext::qwen38_flash_next_fitq::rocm {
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

// ---- Wave32 DPP Walsh-Hadamard transform (128-point in registers) ----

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

/// Unnormalized 128-point WHT of a wave's 4 values/lane (lane l holds 4l..4l+3).
__device__ __forceinline__ void Wht128(float v[4]) {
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
  WhtStage<16>(v, lane);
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

/// Decodes the 4 packed sdot4/WMMA-ready int8 words (16 columns) of row `r`
/// (0..15) inside one 16x16 FITQ tile `w`. All 16 lanes of a half-wave
/// (`half_base = threadIdx.x & 16`) cooperatively load each word of `w` ONCE
/// with full coalescing and distribute overlapping words via wave32 __shfl.
template <int Code>
__device__ __forceinline__ void DecodeTileRowS8(
    const std::uint32_t* __restrict__ w, int r, int half_base,
    std::uint32_t q_out[4]) {
  if constexpr (Code == 0) {
    // t2: monolithic SyAv, W=16, kS=8, L=32, xor80=1
    const std::uint32_t w0 = w[r];
    const std::uint32_t wm1 = ShflTile(w0, (r + 15) & 15, half_base);
    q_out[0] = DevSyav((wm1 << 8) | (w0 >> 24), 0) ^ 0x80808080U;
    q_out[1] = DevSyav((wm1 << 16) | (w0 >> 16), 1) ^ 0x80808080U;
    q_out[2] = DevSyav((wm1 << 24) | (w0 >> 8), 2) ^ 0x80808080U;
    q_out[3] = DevSyav(w0, 3) ^ 0x80808080U;
  } else if constexpr (Code == 1) {
    // t2p5: monolithic SyAv, W=20, kS=10, L=32, xor80=1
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
    // t3: monolithic SyAv, W=24, kS=12, L=32, xor80=1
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
    // t3p5: split Q2, W_c=12, kS_c=6, L=24, f=2, sc=1, delta=4, xor80=0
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
    // t4: split Q3, W_c=16, kS_c=8, L=32, f=2, sc=1, delta=4, xor80=0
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
    // t5: split Q3, W_c=16, kS_c=8, L=32, f=3, sc=4, delta=7, xor80=1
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
    // t6: split Q3, W_c=16, kS_c=8, L=32, f=4, sc=4, delta=3, xor80=1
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

// ---- Kernel 1a: Fast register-only rot_in=128 A8 quantization (zero LDS!) ----
// 4 waves (128 threads) per block, 1 wave per row. Supports K in {128..1024}
// (multiples of 128), e.g., QFN down projection K=640 (5 blocks of 128).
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
          static_cast<std::uint32_t>(b) * 128U + static_cast<std::uint32_t>(lane) * 4U;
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

// ---- Kernel 1b-fast: Single-pass 640-thread rot_in=512 A8 quant for K=2560 ----
// 20 waves (640 threads = 5 blocks of 128) per row: processes all 5x512 blocks
// in one pass with zero LDS writeback (radix-4 outputs stay in registers and
// write coalesced 32-byte sectors directly to act_i8).
template <typename InT>
__global__ __launch_bounds__(640) void FitqRotateQuantizeA8Rot512K2560Kernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    const std::int32_t* __restrict__ ids, std::int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale, std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int blk5 = tid >> 7;
  const int ltid = tid & 127;

  const InT* x_row = x + static_cast<std::size_t>(row) * 2560U;
  const std::uint32_t sig_idx =
      (ids != nullptr) ? static_cast<std::uint32_t>(ids[row]) : 0U;
  const std::uint32_t* sig = sign_in + static_cast<std::size_t>(sig_idx) * 80U;

  __shared__ float s_x[2560];
  __shared__ float s_max[20];
  __shared__ std::int32_t s_sum[20];

  const std::uint32_t b512 = static_cast<std::uint32_t>(blk5) * 512U;
  const std::uint32_t col0 = b512 + static_cast<std::uint32_t>(ltid) * 4U;
  const float4 f = LoadVec4F32(x_row, static_cast<int>(col0 >> 2));
  const std::uint32_t sw = sig[col0 >> 5];
  const std::uint32_t sb = col0 & 31U;
  float v[4];
  v[0] = ((sw >> (sb + 0U)) & 1U) ? -f.x : f.x;
  v[1] = ((sw >> (sb + 1U)) & 1U) ? -f.y : f.y;
  v[2] = ((sw >> (sb + 2U)) & 1U) ? -f.z : f.z;
  v[3] = ((sw >> (sb + 3U)) & 1U) ? -f.w : f.w;
  Wht128(v);
  reinterpret_cast<float4*>(s_x)[col0 >> 2] =
      make_float4(v[0], v[1], v[2], v[3]);
  __syncthreads();

  const float inv_sqrt = 1.0F / sqrtf(512.0F);
  const float p0 = s_x[b512 + ltid + 0];
  const float p1 = s_x[b512 + ltid + 128];
  const float p2 = s_x[b512 + ltid + 256];
  const float p3 = s_x[b512 + ltid + 384];
  const float b0 = p0 + p1;
  const float b1 = p0 - p1;
  const float b2 = p2 + p3;
  const float b3 = p2 - p3;
  const float o0 = (b0 + b2) * inv_sqrt;
  const float o1 = (b1 + b3) * inv_sqrt;
  const float o2 = (b0 - b2) * inv_sqrt;
  const float o3 = (b1 - b3) * inv_sqrt;

  float local_max = fmaxf(fmaxf(fabsf(o0), fabsf(o1)),
                          fmaxf(fabsf(o2), fabsf(o3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  if (wave == 0) {
    float wm = (lane < 20) ? s_max[lane] : 0.0F;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      wm = fmaxf(wm, __shfl_xor(wm, off, 32));
    if (lane == 0)
      s_max[0] = fmaxf(wm, 1e-8F);
  }
  __syncthreads();

  const float amax = s_max[0];
  const float inv_s = 127.0F / amax;
  const int q0 = max(-127, min(127, __float2int_rn(o0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(o1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(o2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(o3 * inv_s)));

  std::int8_t* dst =
      act_i8 + static_cast<std::size_t>(row) * 2560U + b512 + ltid;
  dst[0] = static_cast<std::int8_t>(q0);
  dst[128] = static_cast<std::int8_t>(q1);
  dst[256] = static_cast<std::int8_t>(q2);
  dst[384] = static_cast<std::int8_t>(q3);

  std::int32_t local_sum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0)
    s_sum[wave] = local_sum;
  __syncthreads();
  if (wave == 0) {
    std::int32_t ws = (lane < 20) ? s_sum[lane] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      ws += __shfl_xor(ws, off, 32);
    if (lane == 0) {
      act_scale[row] = amax / 127.0F;
      act_sum[row] = ws;
    }
  }
}

// ---- Kernel 1b: Fast 512-thread rot_in=512 A8 quantization ----
// 16 waves (512 threads) per row, processing 4 blocks of 512 in parallel with
// vectorized 128-bit input loads and 32-bit packed int8 output stores.
template <typename InT>
__global__ __launch_bounds__(512) void FitqRotateQuantizeA8Rot512Kernel(
    const InT* __restrict__ x, const std::uint32_t* __restrict__ sign_in,
    const std::int32_t* __restrict__ ids, std::uint32_t K,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int blk4 = tid >> 7;
  const int ltid = tid & 127;

  const InT* x_row = x + static_cast<std::size_t>(row) * K;
  const std::uint32_t sig_stride = (K + 31U) >> 5;
  const std::uint32_t sig_idx =
      (ids != nullptr) ? static_cast<std::uint32_t>(ids[row]) : 0U;
  const std::uint32_t* sig =
      sign_in + static_cast<std::size_t>(sig_idx) * sig_stride;

  __shared__ float s_x[4096];
  __shared__ float s_max[16];
  __shared__ std::int32_t s_sum[16];

  const float inv_sqrt = 1.0F / sqrtf(512.0F);
  float local_max = 0.0F;
  for (std::uint32_t base = 0; base < K; base += 2048U) {
    const std::uint32_t b512 = base + static_cast<std::uint32_t>(blk4) * 512U;
    if (b512 < K) {
      const std::uint32_t col0 = b512 + static_cast<std::uint32_t>(ltid) * 4U;
      const float4 f = LoadVec4F32(x_row, static_cast<int>(col0 >> 2));
      const std::uint32_t sw = sig[col0 >> 5];
      const std::uint32_t sb = col0 & 31U;
      float v[4];
      v[0] = ((sw >> (sb + 0U)) & 1U) ? -f.x : f.x;
      v[1] = ((sw >> (sb + 1U)) & 1U) ? -f.y : f.y;
      v[2] = ((sw >> (sb + 2U)) & 1U) ? -f.z : f.z;
      v[3] = ((sw >> (sb + 3U)) & 1U) ? -f.w : f.w;
      Wht128(v);
      reinterpret_cast<float4*>(s_x)[col0 >> 2] =
          make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    float o0 = 0.0F, o1 = 0.0F, o2 = 0.0F, o3 = 0.0F;
    if (b512 < K) {
      const float p0 = s_x[b512 + ltid + 0];
      const float p1 = s_x[b512 + ltid + 128];
      const float p2 = s_x[b512 + ltid + 256];
      const float p3 = s_x[b512 + ltid + 384];
      const float b0 = p0 + p1;
      const float b1 = p0 - p1;
      const float b2 = p2 + p3;
      const float b3 = p2 - p3;
      o0 = (b0 + b2) * inv_sqrt;
      o1 = (b1 + b3) * inv_sqrt;
      o2 = (b0 - b2) * inv_sqrt;
      o3 = (b1 - b3) * inv_sqrt;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(o0), fabsf(o1)),
                                         fmaxf(fabsf(o2), fabsf(o3))));
    }
    __syncthreads();
    if (b512 < K) {
      s_x[b512 + ltid + 0] = o0;
      s_x[b512 + ltid + 128] = o1;
      s_x[b512 + ltid + 256] = o2;
      s_x[b512 + ltid + 384] = o3;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  if (wave == 0) {
    float wm = (lane < 16) ? s_max[lane] : 0.0F;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      wm = fmaxf(wm, __shfl_xor(wm, off, 32));
    if (lane == 0)
      s_max[0] = fmaxf(wm, 1e-8F);
  }
  __syncthreads();
  const float amax = s_max[0];
  const float inv_s = 127.0F / amax;

  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(row) * K);
  const std::uint32_t k_words = K >> 2;
  std::int32_t local_sum = 0;
  for (std::uint32_t col4 = static_cast<std::uint32_t>(tid); col4 < k_words;
       col4 += 512U) {
    const float4 qv = reinterpret_cast<const float4*>(s_x)[col4];
    int q0 = max(-127, min(127, __float2int_rn(qv.x * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(qv.y * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(qv.z * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(qv.w * inv_s)));
    local_sum += q0 + q1 + q2 + q3;
    dst_u32[col4] =
        static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0)) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16) |
        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0)
    s_sum[wave] = local_sum;
  __syncthreads();
  if (wave == 0) {
    std::int32_t ws = (lane < 16) ? s_sum[lane] : 0;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      ws += __shfl_xor(ws, off, 32);
    if (lane == 0) {
      act_scale[row] = amax / 127.0F;
      act_sum[row] = ws;
    }
  }
}

// ---- Kernel 1c: General Input Hadamard rotation + dynamic A8 quantization ----
// One block (128 threads = 4 waves) per row. Supports K up to 4096 and
// rot_in in {1, 64, 128, 256, 512, 1024, 2048, 4096}.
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
  if (rot_in == 512U) {
    const float inv_sqrt = 1.0F / sqrtf(512.0F);
    for (std::uint32_t base = 0; base < K; base += 512U) {
      float v[4];
      const std::uint32_t col0 = base + static_cast<std::uint32_t>(tid) * 4U;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = LoadInputF32(x_row, col0 + i) * SignFactor(sig, col0 + i);
      Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        s_x[col0 + i] = v[i];
      __syncthreads();
      const float p0 = s_x[base + tid + 0];
      const float p1 = s_x[base + tid + 128];
      const float p2 = s_x[base + tid + 256];
      const float p3 = s_x[base + tid + 384];
      const float b0 = p0 + p1;
      const float b1 = p0 - p1;
      const float b2 = p2 + p3;
      const float b3 = p2 - p3;
      const float o0 = (b0 + b2) * inv_sqrt;
      const float o1 = (b1 + b3) * inv_sqrt;
      const float o2 = (b0 - b2) * inv_sqrt;
      const float o3 = (b1 - b3) * inv_sqrt;
      __syncthreads();
      s_x[base + tid + 0] = o0;
      s_x[base + tid + 128] = o1;
      s_x[base + tid + 256] = o2;
      s_x[base + tid + 384] = o3;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(o0), fabsf(o1)),
                                         fmaxf(fabsf(o2), fabsf(o3))));
    }
  } else if (rot_in == 128U) {
    const float inv_sqrt = 1.0F / sqrtf(128.0F);
    const std::uint32_t n_blocks = K >> 7;
    for (std::uint32_t b = static_cast<std::uint32_t>(wave); b < n_blocks;
         b += 4U) {
      float v[4];
      const std::uint32_t col0 = b * 128U + static_cast<std::uint32_t>(lane) * 4U;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = LoadInputF32(x_row, col0 + i) * SignFactor(sig, col0 + i);
      Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float r = v[i] * inv_sqrt;
        s_x[col0 + i] = r;
        local_max = fmaxf(local_max, fabsf(r));
      }
    }
  } else {
    for (std::uint32_t c = tid; c < K; c += 128U) {
      const float raw = LoadInputF32(x_row, c);
      const float val = (rot_in > 1U) ? (raw * SignFactor(sig, c)) : raw;
      s_x[c] = val;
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

// Helper: accumulate 16x16 tile row `r` dot product over K-tiles with stride `tj_stride`.
template <int Code, int W>
__device__ __forceinline__ std::int32_t AccumulateRowSingle(
    const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t* __restrict__ s_a, std::uint32_t ti, int r,
    int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride) {
  std::int32_t acc = 0;
  const std::uint64_t row_tile_base =
      static_cast<std::uint64_t>(ti) * nt_k;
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
    case 0: return AccumulateRowSingle<0, 16>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 1: return AccumulateRowSingle<1, 20>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 2: return AccumulateRowSingle<2, 24>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 3: return AccumulateRowSingle<3, 28>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 4: return AccumulateRowSingle<4, 32>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 5: return AccumulateRowSingle<5, 40>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    default: return AccumulateRowSingle<6, 48>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
  }
}

// Helper: in-place 128-point inverse output rotation by one wave (32 threads).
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
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    s_buf[lane * 4 + i] = v[i];
}

// ---- Kernel 2: Decode gate_up + R_out^-1 (+ optional SwiGLU) ----
// Grid: (half_n / 128, slots), Block: 512 threads (4 K-splits x 128 rows).
__global__ __launch_bounds__(512) void FitqMoeGateUpSwiGluDecodeKernel(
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

  __shared__ std::uint32_t s_a[1024];  // up to K=4096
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

  const std::int32_t acc_g = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti_g, r_in_tile, half_base, nt_k, ks, 4U);
  const std::int32_t acc_u = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti_u, r_in_tile, half_base, nt_k, ks, 4U);

  s_acc_g[tid] = acc_g;
  s_acc_u[tid] = acc_u;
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
      out_gate[idx] = (g / (1.0F + expf(-g))) * u;
    } else {
      out_gate[idx] = g;
      out_up[idx] = u;
    }
  }
}

// ---- Kernel 3: Decode down + R_out^-1 ----
// Grid: (N / 128, slots), Block: 256 threads (2 K-splits x 128 rows).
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

// ---- Kernel 2b/3b: Grouped multi-token Decode (DFlash2 verify / multi-session) ----
// Groups up to 8 slots (K <= 2560) or 4 slots (K <= 4096) sharing the same
// expert so each 16x16 FITQ weight tile is loaded from DRAM and trellis-decoded
// ONCE per group instead of per slot. 100% device-side with static grid
// dimensions (HIP graph capture safe).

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
  s_cnt[tid] = 0U;  // reuse as scatter cursor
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

__global__ __launch_bounds__(512) void FitqBuildDecodeGroupsKernel(
    const std::int32_t* __restrict__ bounds,
    const std::uint32_t* __restrict__ counts, std::uint32_t num_experts,
    uint2* __restrict__ groups, std::uint32_t* __restrict__ num_groups) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ std::uint32_t s_wave_tot[16];

  std::uint32_t b0 = 0U, cnt = 0U, ng = 0U;
  if (static_cast<std::uint32_t>(tid) < num_experts) {
    b0 = static_cast<std::uint32_t>(bounds[tid]);
    cnt = counts[tid];
    ng = (cnt + 3U) >> 2;
  }

  std::uint32_t scan = ng;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::uint32_t up = __shfl_up(scan, off, 32);
    if (lane >= off)
      scan += up;
  }
  if (lane == 31)
    s_wave_tot[wave] = scan;
  __syncthreads();

  if (wave == 0) {
    std::uint32_t wv = (lane < 16) ? s_wave_tot[lane] : 0U;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const std::uint32_t up = __shfl_up(wv, off, 32);
      if (lane >= off)
        wv += up;
    }
    if (lane < 16)
      s_wave_tot[lane] = wv;
  }
  __syncthreads();

  const std::uint32_t wave_off = (wave > 0) ? s_wave_tot[wave - 1] : 0U;
  const std::uint32_t excl = wave_off + scan - ng;
  if (tid == 511)
    *num_groups = s_wave_tot[15];

  for (std::uint32_t k = 0; k < ng; ++k) {
    const std::uint32_t off = k * 4U;
    const std::uint32_t m = min(4U, cnt - off);
    groups[excl + k] =
        make_uint2(static_cast<std::uint32_t>(tid) | (m << 16), b0 + off);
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
    case 3: AccumulateRowGrouped<3, 28, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 2: AccumulateRowGrouped<2, 24, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 5: AccumulateRowGrouped<5, 40, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 0: AccumulateRowGrouped<0, 16, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 1: AccumulateRowGrouped<1, 20, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    default: AccumulateRowGrouped<6, 48, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
  }
}

// Grid: (half_n / 128, slots), Block: 512 threads (4 K-splits x 128 rows).
template <int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(512) void FitqMoeGateUpSwiGluDecodeGroupedKernel(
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
  __syncthreads();  // all threads done reading sh.s_a before reusing union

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
      const float g = sh.ep.s_g[tid];
      const float u = sh.ep.s_u[tid];
      const std::size_t idx =
          static_cast<std::size_t>(slts[i]) * half_n + blk * 128U + tid;
      out_gate[idx] = (g / (1.0F + expf(-g))) * u;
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
      const float tot = static_cast<float>(sh.ep.s_acc[tid] + sh.ep.s_acc[tid + 128]);
      sh.ep.s_y[tid] = (tot - c_term) * sc * sr_v;
    }
    __syncthreads();
    if (tid < 32) {
      UnrotateOut128Wave(sh.ep.s_y, os_e, blk * 128U, st.rot_out, tid);
    }
    __syncthreads();
    if (tid < 128) {
      out[static_cast<std::size_t>(slts[i]) * st.N + blk * 128U + tid] = sh.ep.s_y[tid];
    }
    if (i + 1 < m)
      __syncthreads();
  }
}

// ---- Prefill RDNA3 WMMA_I32_16x16x16_IU8 accumulators (BN = 64, BK = 16) ----

constexpr std::uint32_t kPrefillBkTiles = 16U;  // 16 K-tiles = 256 cols per stage

struct TileWords {
  std::uint32_t w0;
  std::uint32_t w1;
  std::uint32_t w2;
};

/// Compile-time specialized coalesced 1-load-per-word fetch of a 16x16 tile.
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

/// Compile-time specialized decode of 4 WMMA-ready int8 words from TileWords.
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
    case 3: return LoadTileWordsStatic<3>(w, r);
    case 2: return LoadTileWordsStatic<2>(w, r);
    case 5: return LoadTileWordsStatic<5>(w, r);
    case 0: return LoadTileWordsStatic<0>(w, r);
    case 1: return LoadTileWordsStatic<1>(w, r);
    default: return LoadTileWordsStatic<6>(w, r);
  }
}

__device__ __forceinline__ void DecodeTileFromWordsDynamic(
    std::uint8_t code, const TileWords& t, int r, int half_base,
    std::uint32_t q_out[4]) {
  switch (code) {
    case 4: DecodeTileFromWordsStatic<4>(t, r, half_base, q_out); break;
    case 3: DecodeTileFromWordsStatic<3>(t, r, half_base, q_out); break;
    case 2: DecodeTileFromWordsStatic<2>(t, r, half_base, q_out); break;
    case 5: DecodeTileFromWordsStatic<5>(t, r, half_base, q_out); break;
    case 0: DecodeTileFromWordsStatic<0>(t, r, half_base, q_out); break;
    case 1: DecodeTileFromWordsStatic<1>(t, r, half_base, q_out); break;
    default: DecodeTileFromWordsStatic<6>(t, r, half_base, q_out); break;
  }
}

/// Software-pipelined dual-K-tile WMMA step. When `Code >= 0`, both the FITQ
/// code and tile word stride `W` are compile-time constants (zero inner-loop
/// switch, zero dead-code register bloat).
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

// ---- Kernel 4: Prefill compacted gate_up + R_out^-1 + SwiGLU (BN=64 WMMA) ----
// Grid: (half_n / 128, bucket_tiles), Block: 512 threads (8 gate + 8 up waves).
// Compact 8 KiB LDS + zero cross-loop prefetch VGPRs keeps all QFN codes under
// 96 VGPRs (max wave occupancy on gfx1151), with `half4` vectorized epilogue stores.
template <int Code, int StaticW>
__global__ __launch_bounds__(512, 2) void FitqMoeGateUpSwiGluPrefillKernel(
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
  const int is_up = wave >> 3;    // 0 = gate (waves 0..7), 1 = up (waves 8..15)
  const int r_wave = wave & 7;    // 0..7 row-tile inside 128-row block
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

  // 16 KiB union shared between BK=16 K-stage activations and 8-token epilogue.
  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];  // 16 * 64 * 16 B = 16 KiB
    struct {
      float g[8][128];  // 4 KiB
      float u[8][128];  // 4 KiB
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

  // Epilogue: all 16 waves work in parallel (waves 0..7 unrotate 8 gate tokens
  // while waves 8..15 simultaneously unrotate the matching 8 up tokens).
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
          const float g0 = sh.epi.g[dmi][r0 + 0], u0 = sh.epi.u[dmi][r0 + 0];
          const float g1 = sh.epi.g[dmi][r0 + 1], u1 = sh.epi.u[dmi][r0 + 1];
          const float g2 = sh.epi.g[dmi][r0 + 2], u2 = sh.epi.u[dmi][r0 + 2];
          const float g3 = sh.epi.g[dmi][r0 + 3], u3 = sh.epi.u[dmi][r0 + 3];
          const float sw0 = (g0 / (1.0F + __expf(-g0))) * u0;
          const float sw1 = (g1 / (1.0F + __expf(-g1))) * u1;
          const float sw2 = (g2 / (1.0F + __expf(-g2))) * u2;
          const float sw3 = (g3 / (1.0F + __expf(-g3))) * u3;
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
          const float g = sh.epi.g[dmi][r];
          const float u = sh.epi.u[dmi][r];
          const float sw = (g / (1.0F + __expf(-g))) * u;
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
// Compact 8 KiB LDS + zero cross-loop prefetch VGPRs keeps VGPRs low while
// halving redundant `act_i8` loads, metadata fetches, and workgroup count.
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
  const int half_blk = wave >> 3;  // 0 = rows 0..127, 1 = rows 128..255
  const int r_wave = wave & 7;     // 0..7 row-tile inside 128-row half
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
        UnrotateOut128Wave(sh.y[half_blk][r_wave], os_e,
                           blk256 * 256U + static_cast<std::uint32_t>(half_blk) * 128U,
                           st.rot_out, lane);
      }
      __syncthreads();
      if (out_f32 == nullptr && out_f16 != nullptr) {
        // Fast vectorized `half4` (`uint2`) store: 64 vec4s per token (<=512 threads).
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
    int32x4_t b[kPrefillBkTiles][4][16];  // 8 KiB
    float y[8][128];                      // 4 KiB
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
  const std::uint32_t live_m_padded = static_cast<std::uint32_t>(live_tok_tiles) * 16U;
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
  const dim3 grid(half_n / 128U, n_tiles);
  FitqMoeGateUpSwiGluPrefillKernel<Code, StaticW><<<grid, 512, 0, stream>>>(
      gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
      bounds, rows_token, rows_slot, out_f32, out_f16);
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
  if (buckets->count[3] > 0U)
    LaunchGateUpPrefillCode<3, 28>(gate_up, scratch, tiles + buckets->offset[3],
                                   buckets->count[3], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[2] > 0U)
    LaunchGateUpPrefillCode<2, 24>(gate_up, scratch, tiles + buckets->offset[2],
                                   buckets->count[2], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[5] > 0U)
    LaunchGateUpPrefillCode<5, 40>(gate_up, scratch, tiles + buckets->offset[5],
                                   buckets->count[5], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[0] > 0U)
    LaunchGateUpPrefillCode<0, 16>(gate_up, scratch, tiles + buckets->offset[0],
                                   buckets->count[0], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[1] > 0U)
    LaunchGateUpPrefillCode<1, 20>(gate_up, scratch, tiles + buckets->offset[1],
                                   buckets->count[1], bounds, rows_token,
                                   rows_slot, out_f32, out_f16, stream);
  if (buckets->count[6] > 0U)
    LaunchGateUpPrefillCode<6, 48>(gate_up, scratch, tiles + buckets->offset[6],
                                   buckets->count[6], bounds, rows_token,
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
  if (buckets->count[3] > 0U)
    LaunchDownPrefillCode<3, 28>(down, scratch, tiles + buckets->offset[3],
                                 buckets->count[3], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[2] > 0U)
    LaunchDownPrefillCode<2, 24>(down, scratch, tiles + buckets->offset[2],
                                 buckets->count[2], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[5] > 0U)
    LaunchDownPrefillCode<5, 40>(down, scratch, tiles + buckets->offset[5],
                                 buckets->count[5], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[0] > 0U)
    LaunchDownPrefillCode<0, 16>(down, scratch, tiles + buckets->offset[0],
                                 buckets->count[0], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[1] > 0U)
    LaunchDownPrefillCode<1, 20>(down, scratch, tiles + buckets->offset[1],
                                 buckets->count[1], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[6] > 0U)
    LaunchDownPrefillCode<6, 48>(down, scratch, tiles + buckets->offset[6],
                                 buckets->count[6], bounds, rows_slot, out_f32,
                                 out_f16, stream);
}

}  // namespace

bool FitqRotateQuantizeA8(const float* x, const std::uint32_t* sign_in,
                          const std::int32_t* ids, std::uint32_t rows,
                          std::uint32_t K, std::uint32_t rot_in,
                          std::int8_t* act_i8, float* act_scale,
                          std::int32_t* act_sum, hipStream_t stream) {
  if (rows == 0U || K == 0U || K > 4096U)
    return false;
  if (rot_in == 128U && (K % 128U) == 0U && K <= 1024U) {
    const std::uint32_t grid = (rows + 3U) / 4U;
    if (K <= 640U) {
      FitqRotateQuantizeA8Rot128Kernel<float, 5><<<grid, 128, 0, stream>>>(
          x, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    } else {
      FitqRotateQuantizeA8Rot128Kernel<float, 8><<<grid, 128, 0, stream>>>(
          x, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    }
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 512U && K == 2560U && rows <= 64U) {
    FitqRotateQuantizeA8Rot512K2560Kernel<float><<<rows, 640, 0, stream>>>(
        x, sign_in, ids, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 512U && (K % 512U) == 0U && K <= 4096U && rows <= 64U) {
    FitqRotateQuantizeA8Rot512Kernel<float><<<rows, 512, 0, stream>>>(
        x, sign_in, ids, K, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  FitqRotateQuantizeA8Kernel<float><<<rows, 128, 0, stream>>>(
      x, sign_in, ids, K, rot_in, act_i8, act_scale, act_sum);
  return hipGetLastError() == hipSuccess;
}

bool FitqRotateQuantizeA8Half(const __half* x_half,
                              const std::uint32_t* sign_in,
                              const std::int32_t* ids, std::uint32_t rows,
                              std::uint32_t K, std::uint32_t rot_in,
                              std::int8_t* act_i8, float* act_scale,
                              std::int32_t* act_sum, hipStream_t stream) {
  if (rows == 0U || K == 0U || K > 4096U)
    return false;
  if (rot_in == 128U && (K % 128U) == 0U && K <= 1024U) {
    const std::uint32_t grid = (rows + 3U) / 4U;
    if (K <= 640U) {
      FitqRotateQuantizeA8Rot128Kernel<__half, 5><<<grid, 128, 0, stream>>>(
          x_half, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    } else {
      FitqRotateQuantizeA8Rot128Kernel<__half, 8><<<grid, 128, 0, stream>>>(
          x_half, sign_in, ids, rows, K, act_i8, act_scale, act_sum);
    }
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 512U && K == 2560U && rows <= 64U) {
    FitqRotateQuantizeA8Rot512K2560Kernel<__half><<<rows, 640, 0, stream>>>(
        x_half, sign_in, ids, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 512U && (K % 512U) == 0U && K <= 4096U && rows <= 64U) {
    FitqRotateQuantizeA8Rot512Kernel<__half><<<rows, 512, 0, stream>>>(
        x_half, sign_in, ids, K, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  FitqRotateQuantizeA8Kernel<__half><<<rows, 128, 0, stream>>>(
      x_half, sign_in, ids, K, rot_in, act_i8, act_scale, act_sum);
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeGateUpSwiGluDecode(const FitqExpertStack& gate_up, const float* x,
                               const std::int32_t* ids, float* out,
                               std::uint32_t n_tokens, std::uint32_t used,
                               const FitqScratch& scratch, hipStream_t stream,
                               float* out_up, hipEvent_t ev_after_rot) {
  const std::uint32_t slots = n_tokens * used;
  const std::uint32_t half_n = gate_up.N >> 1;
  if (slots == 0U || !gate_up.fused_gate_up || (half_n % 128U) != 0U ||
      (gate_up.K % 16U) != 0U || n_tokens > scratch.max_act_rows ||
      static_cast<std::size_t>(n_tokens) * gate_up.K > scratch.act_i8_bytes)
    return false;
  if (!FitqRotateQuantizeA8(x, gate_up.sign_in, nullptr, n_tokens, gate_up.K,
                            gate_up.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  const dim3 grid(half_n / 128U, slots);
  FitqMoeGateUpSwiGluDecodeKernel<<<grid, 512, 0, stream>>>(
      gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, ids, used,
      out, out_up);
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeDownDecode(const FitqExpertStack& down, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_tokens, std::uint32_t used,
                       const FitqScratch& scratch, hipStream_t stream,
                       hipEvent_t ev_after_rot) {
  const std::uint32_t slots = n_tokens * used;
  if (slots == 0U || (down.N % 128U) != 0U || (down.K % 16U) != 0U ||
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

bool FitqBuildDecodeGroups(const std::int32_t* bounds,
                           const std::uint32_t* counts,
                           std::uint32_t num_experts,
                           const FitqScratch& scratch, hipStream_t stream) {
  if (num_experts == 0U || num_experts > 512U || bounds == nullptr ||
      counts == nullptr || scratch.decode_groups == nullptr ||
      scratch.decode_num_groups == nullptr)
    return false;
  FitqBuildDecodeGroupsKernel<<<1, 512, 0, stream>>>(
      bounds, counts, num_experts,
      reinterpret_cast<uint2*>(scratch.decode_groups),
      scratch.decode_num_groups);
  return hipGetLastError() == hipSuccess;
}

bool FitqMoeGateUpSwiGluDecodeGrouped(
    const FitqExpertStack& gate_up, const float* x,
    const std::int32_t* rows_token, const std::int32_t* rows_slot, float* out,
    std::uint32_t n_tokens, std::uint32_t used, const FitqScratch& scratch,
    hipStream_t stream, hipEvent_t ev_after_rot, std::uint32_t max_group) {
  const std::uint32_t slots = n_tokens * used;
  const std::uint32_t half_n = gate_up.N >> 1;
  if (slots == 0U || !gate_up.fused_gate_up || (half_n % 128U) != 0U ||
      (gate_up.K % 16U) != 0U || gate_up.K > 4096U ||
      n_tokens > scratch.max_act_rows || slots > scratch.max_act_rows ||
      scratch.decode_groups == nullptr || scratch.decode_num_groups == nullptr ||
      static_cast<std::size_t>(n_tokens) * gate_up.K > scratch.act_i8_bytes)
    return false;
  if (!FitqRotateQuantizeA8(x, gate_up.sign_in, nullptr, n_tokens, gate_up.K,
                            gate_up.rot_in, scratch.act_i8, scratch.act_scale,
                            scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  const dim3 grid(half_n / 128U, slots);
  if (max_group == 8U && gate_up.K <= 2560U) {
    FitqMoeGateUpSwiGluDecodeGroupedKernel<8, 640><<<grid, 512, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
        reinterpret_cast<const uint2*>(scratch.decode_groups),
        scratch.decode_num_groups, rows_token, rows_slot, out);
  } else {
    FitqMoeGateUpSwiGluDecodeGroupedKernel<4, 1024><<<grid, 512, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
        reinterpret_cast<const uint2*>(scratch.decode_groups),
        scratch.decode_num_groups, rows_token, rows_slot, out);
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
  } else if (max_group == 8U && down.K <= 2560U) {
    FitqMoeDownDecodeGroupedKernel<8, 640><<<grid, 256, 0, stream>>>(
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

bool FitqMoeGateUpSwiGluPrefill(const FitqExpertStack& gate_up,
                                const __half* x_half,
                                const std::int32_t* tiles,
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
  if (!gate_up.fused_gate_up || (half_n % 128U) != 0U ||
      (gate_up.K % 16U) != 0U || gate_up.K > 4096U ||
      n_tokens > scratch.max_act_rows ||
      static_cast<std::size_t>(n_tokens) * gate_up.K > scratch.act_i8_bytes)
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

}  // namespace gufo::ext::qwen38_flash_next_fitq::rocm
