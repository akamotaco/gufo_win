// Native FITQ ROCm/HIP wave32 kernels for DFlash2 speculative drafters on
// AMD gfx11 (RDNA3 / Strix Halo gfx1151). Uses RDNA3 matrix-core
// v_wmma_i32_16x16x16_iu8_w32 with adaptive 4/8-wave K-split, pipelined
// weight+activation loads, compile-time t6 (plus dynamic t2..t6 fallback), and
// LDS-resident batched WHT512 / WHT4096 / K=7680 A8 input quantizers.
#include "fitq/rocm/dflash2_fitq_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace gufo::ext::qwen38_flash_next_fitq::rocm {
namespace {

#include <fitq_common/rocm/trellis_gfx11.cuh>

struct FitqSignBatch {
  const std::uint32_t* sign_in[kFitqDflashMaxMats];
  int n;
};

struct FitqGemmBatch {
  const std::uint32_t* streams[kFitqDflashMaxMats];
  const __half* s_row[kFitqDflashMaxMats];
  float* y[kFitqDflashMaxMats];
  std::uint32_t M[kFitqDflashMaxMats];
  std::uint32_t blocks_prefix[kFitqDflashMaxMats + 1];
  float unit[kFitqDflashMaxMats];
  float c_shift[kFitqDflashMaxMats];
  std::uint16_t W[kFitqDflashMaxMats];
  std::uint8_t code[kFitqDflashMaxMats];
  int n;
};

// ---- Batched WHT512 + A8 quantizer for K = 2560 (128 threads / 4 waves) ----
// 4-wave workgroup holds all 5 x 4 rotated values per thread in 20 VGPRs,
// cuts workgroup barrier fan-in 5x (4 waves vs 20), eliminates the 2nd amax
// sync, and repacks quantized bytes into coalesced uint32_t global stores.
__global__ __launch_bounds__(128) void FitqDflashRot512K2560BatchKernel(
    const __half* __restrict__ x, FitqSignBatch signs, std::uint32_t rows,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t mi = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const __half* x_row = x + static_cast<std::size_t>(row) * 2560U;
  const std::uint32_t* sig = signs.sign_in[mi];

  __shared__ float s_x[2560];
  __shared__ float s_max[4];
  __shared__ std::int32_t s_sum[4];

#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const std::uint32_t col0 =
        static_cast<std::uint32_t>(b) * 512U + static_cast<std::uint32_t>(tid) * 4U;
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

  const float inv_sqrt = 1.0F / sqrtf(512.0F);
  float o[5][4];
  float local_max = 0.0F;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const std::uint32_t b512 = static_cast<std::uint32_t>(b) * 512U;
    const float p0 = s_x[b512 + tid + 0];
    const float p1 = s_x[b512 + tid + 128];
    const float p2 = s_x[b512 + tid + 256];
    const float p3 = s_x[b512 + tid + 384];
    const float a0 = p0 + p1;
    const float a1 = p0 - p1;
    const float a2 = p2 + p3;
    const float a3 = p2 - p3;
    o[b][0] = (a0 + a2) * inv_sqrt;
    o[b][1] = (a1 + a3) * inv_sqrt;
    o[b][2] = (a0 - a2) * inv_sqrt;
    o[b][3] = (a1 - a3) * inv_sqrt;
    local_max = fmaxf(local_max,
                      fmaxf(fmaxf(fabsf(o[b][0]), fabsf(o[b][1])),
                            fmaxf(fabsf(o[b][2]), fabsf(o[b][3]))));
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();

  const float amax = fmaxf(
      fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])), 1e-8F);
  const float inv_s = 127.0F / amax;

  auto* s_q = reinterpret_cast<std::int8_t*>(s_x);
  std::int32_t local_sum = 0;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const std::uint32_t b512 = static_cast<std::uint32_t>(b) * 512U;
    const int q0 = max(-127, min(127, __float2int_rn(o[b][0] * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(o[b][1] * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(o[b][2] * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(o[b][3] * inv_s)));
    s_q[b512 + tid + 0] = static_cast<std::int8_t>(q0);
    s_q[b512 + tid + 128] = static_cast<std::int8_t>(q1);
    s_q[b512 + tid + 256] = static_cast<std::int8_t>(q2);
    s_q[b512 + tid + 384] = static_cast<std::int8_t>(q3);
    local_sum += q0 + q1 + q2 + q3;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0)
    s_sum[wave] = local_sum;
  __syncthreads();

  const std::size_t out_row = static_cast<std::size_t>(mi) * rows + row;
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(act_i8 + out_row * 2560U);
  const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(s_q);
#pragma unroll
  for (int b = 0; b < 5; ++b)
    dst_u32[b * 128 + tid] = src_u32[b * 128 + tid];

  if (tid == 0) {
    act_scale[out_row] = amax / 127.0F;
    act_sum[out_row] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  }
}

// ---- Fast 512-thread WHT4096 + A8 quantizer for K = 4096 (16 KB LDS) ----
// H_4096 = H_8 x H_4 x H_128: register Wht128 -> radix-4 -> radix-8,
// coalesced uint32_t global stores via s_x reuse (zero extra syncs).
__global__ __launch_bounds__(512) void FitqDflashRot4096BatchKernel(
    const __half* __restrict__ x, FitqSignBatch signs, std::uint32_t rows,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t mi = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  const __half* x_row = x + static_cast<std::size_t>(row) * 4096U;
  const std::uint32_t* sig = signs.sign_in[mi];

  __shared__ float s_x[4096];
  __shared__ float s_max[16];
  __shared__ std::int32_t s_sum[16];

  // Phase 1: 32 independent 128-point WHTs in registers (2 per wave).
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const std::uint32_t b = static_cast<std::uint32_t>(rep * 16 + wave);
    const std::uint32_t col0 = b * 128U + static_cast<std::uint32_t>(lane) * 4U;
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

  // Phase 2: radix-4 across strides 128 & 256 (8 blocks of 512).
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int idx = rep * 512 + tid;
    const int base = (idx >> 7) * 512 + (idx & 127);
    const float p0 = s_x[base + 0];
    const float p1 = s_x[base + 128];
    const float p2 = s_x[base + 256];
    const float p3 = s_x[base + 384];
    const float a0 = p0 + p1;
    const float a1 = p0 - p1;
    const float a2 = p2 + p3;
    const float a3 = p2 - p3;
    s_x[base + 0] = a0 + a2;
    s_x[base + 128] = a1 + a3;
    s_x[base + 256] = a0 - a2;
    s_x[base + 384] = a1 - a3;
  }
  __syncthreads();

  // Phase 3: radix-8 across strides 512, 1024, 2048 (1 thread per 0..511).
  const float q0 = s_x[tid + 0 * 512];
  const float q1 = s_x[tid + 1 * 512];
  const float q2 = s_x[tid + 2 * 512];
  const float q3 = s_x[tid + 3 * 512];
  const float q4 = s_x[tid + 4 * 512];
  const float q5 = s_x[tid + 5 * 512];
  const float q6 = s_x[tid + 6 * 512];
  const float q7 = s_x[tid + 7 * 512];

  const float r0 = q0 + q1, r1 = q0 - q1;
  const float r2 = q2 + q3, r3 = q2 - q3;
  const float r4 = q4 + q5, r5 = q4 - q5;
  const float r6 = q6 + q7, r7 = q6 - q7;

  const float t0 = r0 + r2, t2 = r0 - r2;
  const float t1 = r1 + r3, t3 = r1 - r3;
  const float t4 = r4 + r6, t6 = r4 - r6;
  const float t5 = r5 + r7, t7 = r5 - r7;

  constexpr float kInv64 = 0.015625F;  // 1 / sqrt(4096)
  float u[8];
  u[0] = (t0 + t4) * kInv64;
  u[4] = (t0 - t4) * kInv64;
  u[1] = (t1 + t5) * kInv64;
  u[5] = (t1 - t5) * kInv64;
  u[2] = (t2 + t6) * kInv64;
  u[6] = (t2 - t6) * kInv64;
  u[3] = (t3 + t7) * kInv64;
  u[7] = (t3 - t7) * kInv64;

  float local_max = 0.0F;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    local_max = fmaxf(local_max, fabsf(u[k]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  float wm = (lane < 16) ? s_max[lane] : 0.0F;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    wm = fmaxf(wm, __shfl_xor(wm, off, 32));
  const float amax = fmaxf(wm, 1e-8F);
  const float inv_s = 127.0F / amax;
  auto* s_q = reinterpret_cast<std::int8_t*>(s_x);
  std::int32_t local_sum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int q = max(-127, min(127, __float2int_rn(u[k] * inv_s)));
    s_q[tid + k * 512] = static_cast<std::int8_t>(q);
    local_sum += q;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor(local_sum, off, 32);
  if (lane == 0)
    s_sum[wave] = local_sum;
  __syncthreads();

  const std::size_t out_row = static_cast<std::size_t>(mi) * rows + row;
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(act_i8 + out_row * 4096U);
  const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(s_q);
  dst_u32[tid] = src_u32[tid];
  dst_u32[tid + 512] = src_u32[tid + 512];

  if (wave == 0) {
    std::int32_t ws = (lane < 16) ? s_sum[lane] : 0;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      ws += __shfl_xor(ws, off, 32);
    if (lane == 0) {
      act_scale[out_row] = amax / 127.0F;
      act_sum[out_row] = ws;
    }
  }
}

// ---- Zero-global-scratch LDS-resident WHT512 + A8 for K = 7680 (down_proj) ----
// 7680 = 3 sweeps x (5 x 512) on 640 threads, 30 KB LDS (zero rot_f32 traffic).
__global__ __launch_bounds__(640) void FitqDflashRot512K7680Kernel(
    const __half* __restrict__ x, const std::uint32_t* __restrict__ sig,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int blk5 = tid >> 7;
  const int ltid = tid & 127;

  const __half* x_row = x + static_cast<std::size_t>(row) * 7680U;
  __shared__ float s_x[7680];
  __shared__ float s_max[20];
  __shared__ std::int32_t s_sum[20];

  const float inv_sqrt = 1.0F / sqrtf(512.0F);
  float local_max = 0.0F;
  const std::uint32_t local_b512 = static_cast<std::uint32_t>(blk5) * 512U;

#pragma unroll
  for (int sweep = 0; sweep < 3; ++sweep) {
    const std::uint32_t b512 = static_cast<std::uint32_t>(sweep) * 2560U + local_b512;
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

#pragma unroll
  for (int sweep = 0; sweep < 3; ++sweep) {
    const std::uint32_t b512 = static_cast<std::uint32_t>(sweep) * 2560U + local_b512;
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
    s_x[b512 + ltid + 0] = o0;
    s_x[b512 + ltid + 128] = o1;
    s_x[b512 + ltid + 256] = o2;
    s_x[b512 + ltid + 384] = o3;
    local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(o0), fabsf(o1)),
                                       fmaxf(fabsf(o2), fabsf(o3))));
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  float wm = (lane < 20) ? s_max[lane] : 0.0F;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    wm = fmaxf(wm, __shfl_xor(wm, off, 32));
  const float amax = fmaxf(wm, 1e-8F);
  const float inv_s = 127.0F / amax;
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(row) * 7680U);
  const auto* src_f4 = reinterpret_cast<const float4*>(s_x);
  std::int32_t local_sum = 0;
#pragma unroll
  for (int sweep = 0; sweep < 3; ++sweep) {
    const std::uint32_t col4 = static_cast<std::uint32_t>(sweep * 640 + tid);
    const float4 qv = src_f4[col4];
    const int q0 = max(-127, min(127, __float2int_rn(qv.x * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(qv.y * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(qv.z * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(qv.w * inv_s)));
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

// ---- Fast 512-thread WHT512 + A8 quantizer for arbitrary K (% 512 == 0) ----
// Uses 8 KB LDS (4 x 512 blocks per sweep) + L2-resident rot_f32 scratch so
// K = 12800 (fc) runs in a single HIP-graph-safe launch.
__global__ __launch_bounds__(512) void FitqDflashRot512LargeKernel(
    const __half* __restrict__ x, const std::uint32_t* __restrict__ sig,
    std::uint32_t K, float* __restrict__ rot_f32,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int blk4 = tid >> 7;
  const int ltid = tid & 127;

  const __half* x_row = x + static_cast<std::size_t>(row) * K;
  float* r_row = rot_f32 + static_cast<std::size_t>(row) * K;

  __shared__ float s_x[2048];
  __shared__ float s_max[16];
  __shared__ std::int32_t s_sum[16];

  const float inv_sqrt = 1.0F / sqrtf(512.0F);
  float local_max = 0.0F;
  const std::uint32_t local_b512 = static_cast<std::uint32_t>(blk4) * 512U;

  for (std::uint32_t base = 0; base < K; base += 2048U) {
    const std::uint32_t b512 = base + local_b512;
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
      reinterpret_cast<float4*>(s_x)[(local_b512 + ltid * 4U) >> 2] =
          make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (b512 < K) {
      const float p0 = s_x[local_b512 + ltid + 0];
      const float p1 = s_x[local_b512 + ltid + 128];
      const float p2 = s_x[local_b512 + ltid + 256];
      const float p3 = s_x[local_b512 + ltid + 384];
      const float b0 = p0 + p1;
      const float b1 = p0 - p1;
      const float b2 = p2 + p3;
      const float b3 = p2 - p3;
      const float o0 = (b0 + b2) * inv_sqrt;
      const float o1 = (b1 + b3) * inv_sqrt;
      const float o2 = (b0 - b2) * inv_sqrt;
      const float o3 = (b1 - b3) * inv_sqrt;
      r_row[b512 + ltid + 0] = o0;
      r_row[b512 + ltid + 128] = o1;
      r_row[b512 + ltid + 256] = o2;
      r_row[b512 + ltid + 384] = o3;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(o0), fabsf(o1)),
                                         fmaxf(fabsf(o2), fabsf(o3))));
    }
    __syncthreads();
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
  if (lane == 0)
    s_max[wave] = local_max;
  __syncthreads();
  float wm = (lane < 16) ? s_max[lane] : 0.0F;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    wm = fmaxf(wm, __shfl_xor(wm, off, 32));
  const float amax = fmaxf(wm, 1e-8F);
  const float inv_s = 127.0F / amax;
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(row) * K);
  const auto* src_f4 = reinterpret_cast<const float4*>(r_row);
  const std::uint32_t k_words = K >> 2;
  std::int32_t local_sum = 0;
  for (std::uint32_t col4 = static_cast<std::uint32_t>(tid); col4 < k_words;
       col4 += 512U) {
    const float4 qv = src_f4[col4];
    const int q0 = max(-127, min(127, __float2int_rn(qv.x * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(qv.y * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(qv.z * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(qv.w * inv_s)));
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

// ---- Generic fallback WHT (any power-of-2 rot_in <= 4096, any K) ----
__global__ __launch_bounds__(256) void FitqDflashRotGenericKernel(
    const __half* __restrict__ x, const std::uint32_t* __restrict__ sig,
    std::uint32_t K, std::uint32_t rot_in, float* __restrict__ rot_f32,
    std::int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    std::int32_t* __restrict__ act_sum) {
  const std::uint32_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const __half* x_row = x + static_cast<std::size_t>(row) * K;
  float* r_row = rot_f32 + static_cast<std::size_t>(row) * K;

  __shared__ float s_b[4096];
  __shared__ float s_max[8];
  __shared__ std::int32_t s_sum[8];

  float local_max = 0.0F;
  const float inv_sqrt = (rot_in > 1U) ? (1.0F / sqrtf(static_cast<float>(rot_in))) : 1.0F;
  const std::uint32_t blk_sz = (rot_in > 1U) ? rot_in : 256U;
  for (std::uint32_t base = 0; base < K; base += blk_sz) {
    const std::uint32_t len = min(blk_sz, K - base);
    for (std::uint32_t c = tid; c < len; c += 256U) {
      const float raw = __half2float(x_row[base + c]);
      s_b[c] = (rot_in > 1U) ? (raw * SignFactor(sig, base + c)) : raw;
    }
    __syncthreads();
    if (rot_in > 1U) {
      const std::uint32_t half_b = rot_in >> 1;
      for (std::uint32_t h = 1; h < rot_in; h <<= 1) {
        for (std::uint32_t idx = tid; idx < half_b; idx += 256U) {
          const std::uint32_t grp = idx / h;
          const std::uint32_t j = idx - grp * h;
          const std::uint32_t p = grp * (h << 1) + j;
          const float a = s_b[p];
          const float b = s_b[p + h];
          s_b[p] = a + b;
          s_b[p + h] = a - b;
        }
        __syncthreads();
      }
    }
    for (std::uint32_t c = tid; c < len; c += 256U) {
      const float r = s_b[c] * inv_sqrt;
      r_row[base + c] = r;
      local_max = fmaxf(local_max, fabsf(r));
    }
    __syncthreads();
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
  std::int8_t* dst = act_i8 + static_cast<std::size_t>(row) * K;
  std::int32_t local_sum = 0;
  for (std::uint32_t c = tid; c < K; c += 256U) {
    const int q = max(-127, min(127, __float2int_rn(r_row[c] * inv_s)));
    dst[c] = static_cast<std::int8_t>(q);
    local_sum += q;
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

// ---- Batched RDNA3 Wave32 WMMA FITQ GEMM (adaptive 4/8-wave K-split) ----
// Each block computes one 16-row weight tile of one matrix in `batch` across
// `rows <= TokTiles * 16` activation rows, writing F32 directly with rot_out=1.
// Weight tile loads and activation B-tile loads are overlapped with trellis
// decoding and lane shuffles to eliminate WMMA load-use stalls.
template <int Code, int StaticW, int TokTiles, int Waves>
__global__ __launch_bounds__(Waves * 32) void FitqDflashGemmWmmaKernel(
    FitqGemmBatch batch, std::uint32_t K, std::uint32_t rows,
    const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
    const std::int32_t* __restrict__ act_sum) {
  const std::uint32_t blk = blockIdx.x;
  int mi = 0;
  while (mi + 1 < batch.n && blk >= batch.blocks_prefix[mi + 1])
    ++mi;
  const std::uint32_t ti = blk - batch.blocks_prefix[mi];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::uint32_t nt_k = K >> 4;
  constexpr std::uint32_t kStrideDiv = static_cast<std::uint32_t>(Waves * 2);
  const std::uint32_t per_wave =
      ((nt_k + kStrideDiv - 1U) / kStrideDiv) << 1;  // even pair stride
  const std::uint32_t tj0 = static_cast<std::uint32_t>(wave) * per_wave;
  const std::uint32_t tj1 = min(nt_k, tj0 + per_wave);

  const std::uint32_t* streams = batch.streams[mi];
  const std::uint8_t dyn_code = batch.code[mi];
  const std::uint64_t tile_stride =
      (Code >= 0) ? static_cast<std::uint64_t>(StaticW)
                  : static_cast<std::uint64_t>(batch.W[mi]);
  const std::size_t act_row_off = static_cast<std::size_t>(mi) * rows;
  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(
      act_i8 + act_row_off * K);

  const int32x4_t* act_ptr[TokTiles];
  bool valid_tok[TokTiles];
#pragma unroll
  for (int j = 0; j < TokTiles; ++j) {
    const std::uint32_t tok =
        static_cast<std::uint32_t>(j) * 16U + static_cast<std::uint32_t>(sub_lane);
    valid_tok[j] = (tok < rows);
    act_ptr[j] = valid_tok[j] ? (act_v4 + static_cast<std::size_t>(tok) * nt_k)
                              : nullptr;
  }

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

  int32x8_t acc[TokTiles];
#pragma unroll
  for (int j = 0; j < TokTiles; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  if (tj0 < tj1) {
    const std::uint64_t row_base = static_cast<std::uint64_t>(ti) * nt_k;
    const std::uint32_t dt0_mine =
        (half_id == 0 || (tj1 - tj0) <= 1U) ? 0U : 1U;
    TileWords cur = load_w(streams + (row_base + tj0 + dt0_mine) * tile_stride);
#pragma clang loop unroll(disable)
    for (std::uint32_t tj = tj0; tj < tj1; tj += 2U) {
      const bool has_pair = (tj + 1U < tj1);
      // Issue activation B-tile loads BEFORE trellis decode & lane shuffle so
      // L1/L2 latency overlaps with ALU work.
      int32x4_t b0[TokTiles], b1[TokTiles];
#pragma unroll
      for (int j = 0; j < TokTiles; ++j) {
        b0[j] = valid_tok[j] ? act_ptr[j][tj] : int32x4_t{0, 0, 0, 0};
        b1[j] = (valid_tok[j] && has_pair) ? act_ptr[j][tj + 1U]
                                           : int32x4_t{0, 0, 0, 0};
      }
      std::uint32_t qm[4];
      decode_w(cur, qm);
      if (tj + 2U < tj1) {
        const bool next_pair = (tj + 3U < tj1);
        const std::uint32_t tj_next =
            (half_id == 0 || !next_pair) ? (tj + 2U) : (tj + 3U);
        cur = load_w(streams + (row_base + tj_next) * tile_stride);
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
      for (int j = 0; j < TokTiles; ++j) {
        acc[j] = WmmaI8(a0, b0[j], acc[j]);
        if (has_pair)
          acc[j] = WmmaI8(a1, b1[j], acc[j]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }

  __shared__ std::int32_t s_red[Waves][16][17];
  __shared__ float s_sr[16];
  if (tid < 16)
    s_sr[tid] = __half2float(batch.s_row[mi][ti * 16U + tid]);

  const std::uint32_t M = batch.M[mi];
  float* y_out = batch.y[mi];
  const float unit = batch.unit[mi];
  const float c_shift = batch.c_shift[mi];
  const float* sc_m = act_scale + act_row_off;
  const std::int32_t* sum_m = act_sum + act_row_off;

  constexpr int kBlockThreads = Waves * 32;
#pragma unroll
  for (int j = 0; j < TokTiles; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l)
      s_red[wave][sub_lane][2 * l + half_id] = acc[j][l];
    __syncthreads();

    for (int idx = tid; idx < 256; idx += kBlockThreads) {
      const int tok_l = idx >> 4;
      const int m_l = idx & 15;
      const std::uint32_t tok = static_cast<std::uint32_t>(j * 16 + tok_l);
      if (tok < rows) {
        std::int32_t sum = 0;
#pragma unroll
        for (int w = 0; w < Waves; ++w)
          sum += s_red[w][tok_l][m_l];
        const float sc = sc_m[tok] * unit;
        const float ct = c_shift * static_cast<float>(sum_m[tok]);
        y_out[static_cast<std::size_t>(tok) * M + ti * 16U + m_l] =
            (static_cast<float>(sum) - ct) * sc * s_sr[m_l];
      }
    }
    if (j + 1 < TokTiles)
      __syncthreads();
  }
}

template <int Code, int StaticW, int Waves>
bool DispatchWmmaWaves(hipStream_t stream, const FitqGemmBatch& batch,
                       std::uint32_t total_blocks, std::uint32_t K,
                       std::uint32_t rows, const FitqDflashScratch& scratch) {
  constexpr unsigned kThreads = static_cast<unsigned>(Waves * 32);
  if (rows <= 16U) {
    FitqDflashGemmWmmaKernel<Code, StaticW, 1, Waves>
        <<<total_blocks, kThreads, 0, stream>>>(batch, K, rows, scratch.act_i8,
                                                scratch.act_scale,
                                                scratch.act_sum);
  } else if (rows <= 32U) {
    FitqDflashGemmWmmaKernel<Code, StaticW, 2, Waves>
        <<<total_blocks, kThreads, 0, stream>>>(batch, K, rows, scratch.act_i8,
                                                scratch.act_scale,
                                                scratch.act_sum);
  } else if (rows <= 48U) {
    FitqDflashGemmWmmaKernel<Code, StaticW, 3, Waves>
        <<<total_blocks, kThreads, 0, stream>>>(batch, K, rows, scratch.act_i8,
                                                scratch.act_scale,
                                                scratch.act_sum);
  } else {
    FitqDflashGemmWmmaKernel<Code, StaticW, 4, Waves>
        <<<total_blocks, kThreads, 0, stream>>>(batch, K, rows, scratch.act_i8,
                                                scratch.act_scale,
                                                scratch.act_sum);
  }
  return hipGetLastError() == hipSuccess;
}

template <int Code, int StaticW>
bool DispatchWmma(hipStream_t stream, const FitqGemmBatch& batch,
                  std::uint32_t total_blocks, std::uint32_t K,
                  std::uint32_t rows, const FitqDflashScratch& scratch) {
  // Use 8-wave K-split when block count is modest (e.g. aconv/fconv=40,
  // sel_h=16, wo/wd/fc=160) and K is wide enough so all 40 CUs stay saturated.
  if (total_blocks <= 192U && K >= 2048U)
    return DispatchWmmaWaves<Code, StaticW, 8>(stream, batch, total_blocks, K,
                                               rows, scratch);
  return DispatchWmmaWaves<Code, StaticW, 4>(stream, batch, total_blocks, K,
                                             rows, scratch);
}

bool LaunchChunk(hipStream_t stream, int n, const FitqDflashMatDesc* const* mats,
                 std::uint32_t K, const __half* x_chunk,
                 float* const* y_chunk, std::uint32_t rows,
                 const FitqDflashScratch& scratch) {
  const std::uint32_t rot0 = mats[0]->rot_in;
  bool same_rot = true;
  bool all_t6 = true;
  FitqSignBatch signs{};
  signs.n = n;
  FitqGemmBatch batch{};
  batch.n = n;
  batch.blocks_prefix[0] = 0U;
  for (int i = 0; i < n; ++i) {
    const FitqDflashMatDesc* m = mats[i];
    if (m->K != K || (m->M & 15U) != 0U)
      return false;
    same_rot = same_rot && (m->rot_in == rot0);
    all_t6 = all_t6 && (m->code == 6U && m->W == 48U);
    signs.sign_in[i] = m->sign_in;
    batch.streams[i] = m->streams;
    batch.s_row[i] = m->s_row;
    batch.y[i] = y_chunk[i];
    batch.M[i] = m->M;
    batch.blocks_prefix[i + 1] = batch.blocks_prefix[i] + (m->M >> 4);
    batch.unit[i] = m->unit;
    batch.c_shift[i] = m->c_shift;
    batch.W[i] = m->W;
    batch.code[i] = m->code;
  }

  // Step 1: Rotate + dynamic A8 quantize input for each matrix in the batch.
  if (same_rot && rot0 == 512U && K == 2560U) {
    FitqDflashRot512K2560BatchKernel<<<dim3(rows, static_cast<unsigned>(n)),
                                       128, 0, stream>>>(
        x_chunk, signs, rows, scratch.act_i8, scratch.act_scale,
        scratch.act_sum);
  } else if (same_rot && rot0 == 4096U && K == 4096U) {
    FitqDflashRot4096BatchKernel<<<dim3(rows, static_cast<unsigned>(n)), 512, 0,
                                   stream>>>(
        x_chunk, signs, rows, scratch.act_i8, scratch.act_scale,
        scratch.act_sum);
  } else if (n == 1 && rot0 == 512U && K == 7680U) {
    FitqDflashRot512K7680Kernel<<<rows, 640, 0, stream>>>(
        x_chunk, mats[0]->sign_in, scratch.act_i8, scratch.act_scale,
        scratch.act_sum);
  } else {
    if (static_cast<std::size_t>(rows) * K > scratch.rot_f32_elems)
      return false;
    for (int i = 0; i < n; ++i) {
      const std::size_t row_off = static_cast<std::size_t>(i) * rows;
      std::int8_t* dst_i8 = scratch.act_i8 + row_off * K;
      float* dst_sc = scratch.act_scale + row_off;
      std::int32_t* dst_sm = scratch.act_sum + row_off;
      if (mats[i]->rot_in == 512U && K == 7680U) {
        FitqDflashRot512K7680Kernel<<<rows, 640, 0, stream>>>(
            x_chunk, mats[i]->sign_in, dst_i8, dst_sc, dst_sm);
      } else if (mats[i]->rot_in == 512U && (K % 512U) == 0U) {
        FitqDflashRot512LargeKernel<<<rows, 512, 0, stream>>>(
            x_chunk, mats[i]->sign_in, K, scratch.rot_f32, dst_i8, dst_sc,
            dst_sm);
      } else {
        FitqDflashRotGenericKernel<<<rows, 256, 0, stream>>>(
            x_chunk, mats[i]->sign_in, K, mats[i]->rot_in, scratch.rot_f32,
            dst_i8, dst_sc, dst_sm);
      }
    }
  }
  if (hipGetLastError() != hipSuccess)
    return false;

  // Step 2: Batched Wave32 WMMA FITQ GEMM.
  const std::uint32_t total_blocks = batch.blocks_prefix[n];
  if (all_t6)
    return DispatchWmma<6, 48>(stream, batch, total_blocks, K, rows, scratch);
  return DispatchWmma<-1, 0>(stream, batch, total_blocks, K, rows, scratch);
}

}  // namespace

bool LaunchFitqDflashGemm(hipStream_t stream, int n,
                          const FitqDflashMatDesc* const* mats,
                          std::uint32_t K, const __half* x, float* const* y,
                          std::uint32_t rows, const FitqDflashScratch& scratch) {
  if (n < 1 || n > kFitqDflashMaxMats || rows == 0U || (K & 15U) != 0U)
    return false;
  for (std::uint32_t done = 0; done < rows; done += kFitqDflashBatchRows) {
    const std::uint32_t m_rows = std::min(rows - done, kFitqDflashBatchRows);
    const std::size_t need_i8 =
        static_cast<std::size_t>(n) * m_rows * static_cast<std::size_t>(K);
    if (need_i8 > scratch.act_i8_bytes)
      return false;
    const __half* x_chunk = x + static_cast<std::size_t>(done) * K;
    float* y_chunk[kFitqDflashMaxMats] = {};
    for (int i = 0; i < n; ++i)
      y_chunk[i] = y[i] + static_cast<std::size_t>(done) * mats[i]->M;
    if (!LaunchChunk(stream, n, mats, K, x_chunk, y_chunk, m_rows, scratch))
      return false;
  }
  return true;
}

}  // namespace gufo::ext::qwen38_flash_next_fitq::rocm
