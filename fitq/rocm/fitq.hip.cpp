// FITQ ROCm/HIP kernels for AMD gfx11 wave32 (Strix Halo gfx1151) — Qwen3.8 Flash-Next.
// Shared gfx11 trellis, Hadamard rotation, decode, and WMMA prefill kernels
// live in `fitq-common/include/fitq_common/rocm/*.cuh` and are instantiated
// inside this extension's private anonymous namespace with `ActSwiGlu`.
#include "fitq/rocm/fitq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gufo::ext::qwen38_flash_next_fitq::rocm {
namespace {

#include <fitq_common/rocm/trellis_gfx11.cuh>
#include <fitq_common/rocm/rotate_quant.cuh>
#include <fitq_common/rocm/moe_decode.cuh>
#include <fitq_common/rocm/moe_prefill.cuh>

}  // namespace

bool FitqRotateQuantizeA8(const float* x, const std::uint32_t* sign_in,
                          const std::int32_t* ids, std::uint32_t rows,
                          std::uint32_t K, std::uint32_t rot_in,
                          std::int8_t* act_i8, float* act_scale,
                          std::int32_t* act_sum, hipStream_t stream) {
  return DispatchRotateQuantizeA8(x, sign_in, ids, rows, K, rot_in, act_i8,
                                  act_scale, act_sum, stream);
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
  if (!DispatchRotateQuantizeA8(x, gate_up.sign_in, nullptr, n_tokens,
                                gate_up.K, gate_up.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  const dim3 grid(half_n / 128U, slots);
  FitqMoeGateUpDecode128KSplit4Kernel<ActSwiGlu><<<grid, 512, 0, stream>>>(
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
  if (!DispatchRotateQuantizeA8(x, down.sign_in,
                                down.shared_sign_in ? nullptr : ids, slots,
                                down.K, down.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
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
  if (!DispatchRotateQuantizeA8(x, gate_up.sign_in, nullptr, n_tokens,
                                gate_up.K, gate_up.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  const dim3 grid(half_n / 128U, slots);
  if (max_group == 8U && gate_up.K <= 2560U) {
    FitqMoeGateUpDecodeGrouped128KSplit4Kernel<ActSwiGlu, 8, 640>
        <<<grid, 512, 0, stream>>>(
            gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
            reinterpret_cast<const uint2*>(scratch.decode_groups),
            scratch.decode_num_groups, rows_token, rows_slot, out);
  } else {
    FitqMoeGateUpDecodeGrouped128KSplit4Kernel<ActSwiGlu, 4, 1024>
        <<<grid, 512, 0, stream>>>(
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
  if (!DispatchRotateQuantizeA8(x, down.sign_in,
                                down.shared_sign_in ? nullptr : ids, slots,
                                down.K, down.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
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
  if (!DispatchRotateQuantizeA8(x_half, gate_up.sign_in, nullptr, n_tokens,
                                gate_up.K, gate_up.rot_in, scratch.act_i8,
                                scratch.act_scale, scratch.act_sum, stream))
    return false;
  if (ev_after_rot != nullptr)
    (void)hipEventRecord(ev_after_rot, stream);
  LaunchGateUpPrefillBuckets<ActSwiGlu, /*Allow64Row=*/false>(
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
  if (!DispatchRotateQuantizeA8(x, down.sign_in,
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
  if (!DispatchRotateQuantizeA8(x_half, down.sign_in,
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
