#pragma once

// Shared AMD gfx11 wave32 (RDNA3 / RDNA3.5) FITQ device primitives:
// - RDNA3 WMMA_I32_16x16x16_IU8_W32 & v_dot4_i32_i8
// - Wave32 DPP Walsh-Hadamard transforms (64-pt & 128-pt in registers)
// - Branchless lookup-free 7-code FITQ trellis tile loaders & decoders
// - Activation functors (SwiGLU, GeLU-tanh) & inverse output rotations
//
// NOTE: Include inside an extension-private anonymous namespace in a `.hip.cpp`
// AFTER `<hip/hip_fp16.h>`, `<hip/hip_runtime.h>`, `<cmath>`, `<cstdint>`, and
// `<fitq_common/rocm/types.hpp>`.

#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32))
#error "fitq_common/rocm/trellis_gfx11.cuh requires wave32 execution (AMD gfx11)."
#endif
#if !defined(__GFX11__) && !defined(__gfx1100__) && !defined(__gfx1101__) && \
    !defined(__gfx1102__) && !defined(__gfx1103__) && !defined(__gfx1150__) && \
    !defined(__gfx1151__) && !defined(__gfx1152__) && !defined(__gfx1153__)
#error "fitq_common/rocm/trellis_gfx11.cuh requires AMD RDNA3/3.5 (gfx11) WMMA + DPP."
#endif
#endif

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

// ---- Gated MLP activation functors ----

struct ActSwiGlu {
  static __device__ __forceinline__ float Decode(float g, float u) {
    return (g / (1.0F + expf(-g))) * u;
  }
  static __device__ __forceinline__ float Prefill(float g, float u) {
    return (g / (1.0F + __expf(-g))) * u;
  }
};

struct ActGeluTanh {
  static __device__ __forceinline__ float Decode(float x, float u) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
    constexpr float kCoefA = 0.044715F;
    return 0.5F * x *
           (1.0F + tanhf(kSqrt2OverPi * x * (1.0F + kCoefA * x * x))) * u;
  }
  static __device__ __forceinline__ float Prefill(float x, float u) {
    return Decode(x, u);
  }
};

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

// ---- Compile-time specialized 1-load-per-word FITQ tile loader & decoder ----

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

// ---- Vectorized input loads & FP16 output packing ----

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

__device__ __forceinline__ uint2 PackHalf4(float v0, float v1, float v2,
                                           float v3) {
  const __half2 h01 = __halves2half2(__float2half(v0), __float2half(v1));
  const __half2 h23 = __halves2half2(__float2half(v2), __float2half(v3));
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                    *reinterpret_cast<const std::uint32_t*>(&h23));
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
    const std::uint32_t col0 =
        row_base + static_cast<std::uint32_t>(sub_lane) * 4U;
    const std::uint32_t sw = out_signs[col0 >> 5];
    const std::uint32_t sb = col0 & 31U;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= ((sw >> (sb + static_cast<std::uint32_t>(i))) & 1U)
                  ? -kInvSqrt64
                  : kInvSqrt64;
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
  if (rot_out == 128U || rot_out == 64U) {
    const float inv_sqrt = (rot_out == 128U) ? (1.0F / sqrtf(128.0F)) : 0.125F;
    Wht64(v);
    if (rot_out == 128U)
      WhtStage<16>(v, lane);
    const std::uint32_t col0 = row_base + static_cast<std::uint32_t>(lane) * 4U;
    const std::uint32_t sw = out_signs[col0 >> 5];
    const std::uint32_t sb = col0 & 31U;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] *= ((sw >> (sb + static_cast<std::uint32_t>(i))) & 1U) ? -inv_sqrt
                                                                   : inv_sqrt;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    s_buf[lane * 4 + i] = v[i];
}
