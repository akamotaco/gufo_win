#pragma once

// Shared FITQ per-row input Hadamard rotation + dynamic A8 quantization
// kernels for AMD gfx11 wave32. Supports rot_in in {1, 64, 128, 256, 512,
// 1024, 2048, 4096} and K <= 4096 with specialized zero-LDS / hybrid-LDS
// fast paths.
//
// NOTE: Include inside an extension-private anonymous namespace AFTER
// `<fitq_common/rocm/trellis_gfx11.cuh>`.

// ---- Kernel 1a: Zero-LDS register-only rot_in=64 A8 quantization ----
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
    const std::uint32_t b = static_cast<std::uint32_t>(it * 2 + half_id);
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
    const std::uint32_t b = static_cast<std::uint32_t>(it * 2 + half_id);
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

// ---- Kernel 1b: Zero-LDS register-only rot_in=128 A8 quantization ----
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

// ---- Kernel 1c: Register Wht256 A8 quantization (64 B LDS reduction only) ----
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

// ---- Kernel 1d-fast: Single-pass 640-thread rot_in=512 A8 quant for K=2560 ----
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

// ---- Kernel 1d: Fast 512-thread rot_in=512 A8 quantization ----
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

// ---- Kernel 1e: General Input Hadamard rotation + dynamic A8 quantization ----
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
      const std::uint32_t col0 =
          b * 128U + static_cast<std::uint32_t>(lane) * 4U;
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
  if (rot_in == 512U && K == 2560U && rows <= 64U) {
    FitqRotateQuantizeA8Rot512K2560Kernel<InT><<<rows, 640, 0, stream>>>(
        x, sign_in, ids, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  if (rot_in == 512U && (K % 512U) == 0U && K <= 4096U && rows <= 64U) {
    FitqRotateQuantizeA8Rot512Kernel<InT><<<rows, 512, 0, stream>>>(
        x, sign_in, ids, K, act_i8, act_scale, act_sum);
    return hipGetLastError() == hipSuccess;
  }
  FitqRotateQuantizeA8Kernel<InT><<<rows, 128, 0, stream>>>(
      x, sign_in, ids, K, rot_in, act_i8, act_scale, act_sum);
  return hipGetLastError() == hipSuccess;
}
