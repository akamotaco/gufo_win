// FITQ ROCm/HIP kernels for AMD gfx11 wave32 (Strix Halo gfx1151) — Gemma 4.
// Shared gfx11 trellis, Hadamard rotation, MoE decode, and WMMA prefill kernels
// live in `fitq-common/include/fitq_common/rocm/*.cuh` and are instantiated
// inside this extension's private anonymous namespace with `ActGeluTanh`.
// Gemma 4 31B Dense 2D FITQ kernels (per-256-block A8) follow below.
#include "fitq/rocm/fitq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gufo::ext::gemma4_fitq::rocm {
namespace {

#include <fitq_common/rocm/trellis_gfx11.cuh>
#include <fitq_common/rocm/rotate_quant.cuh>
#include <fitq_common/rocm/moe_decode.cuh>
#include <fitq_common/rocm/moe_prefill.cuh>

__device__ __forceinline__ float GeluTanhMul(float x, float u) {
  return ActGeluTanh::Decode(x, u);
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
    FitqMoeGateUpDecode64Kernel<ActGeluTanh><<<grid, 256, 0, stream>>>(
        gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, ids, used,
        out, out_up);
  } else {
    const dim3 grid(half_n / 128U, slots);
    FitqMoeGateUpDecode128WaveSplitKernel<ActGeluTanh><<<grid, 512, 0, stream>>>(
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
      FitqMoeGateUpDecodeGrouped64Kernel<ActGeluTanh, 8, 704>
          <<<grid, 256, 0, stream>>>(
              gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
              reinterpret_cast<const uint2*>(scratch.decode_groups),
              scratch.decode_num_groups, rows_token, rows_slot, out);
    } else {
      FitqMoeGateUpDecodeGrouped64Kernel<ActGeluTanh, 4, 1024>
          <<<grid, 256, 0, stream>>>(
              gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
              reinterpret_cast<const uint2*>(scratch.decode_groups),
              scratch.decode_num_groups, rows_token, rows_slot, out);
    }
  } else {
    const dim3 grid(half_n / 128U, slots);
    if (max_group == 8U && gate_up.K <= 2816U) {
      FitqMoeGateUpDecodeGrouped128WaveSplitKernel<ActGeluTanh, 8, 704>
          <<<grid, 512, 0, stream>>>(
              gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
              reinterpret_cast<const uint2*>(scratch.decode_groups),
              scratch.decode_num_groups, rows_token, rows_slot, out);
    } else {
      FitqMoeGateUpDecodeGrouped128WaveSplitKernel<ActGeluTanh, 4, 1024>
          <<<grid, 512, 0, stream>>>(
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
  LaunchGateUpPrefillBuckets<ActGeluTanh, /*Allow64Row=*/true>(
      gate_up, scratch, tiles, n_tiles, bounds, rows_token, rows_slot, out_f32,
      out_f16, buckets, stream);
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
