#pragma once

#include <fitq_common/rocm/types.hpp>

namespace gufo::ext::qwen38_flash_next_fitq::rocm {

using ::gufo::fitq_rocm::FitqCodeBuckets;
using ::gufo::fitq_rocm::FitqExpertDesc;
using ::gufo::fitq_rocm::FitqExpertStack;
using ::gufo::fitq_rocm::FitqScratch;
using ::gufo::fitq_rocm::kFitqPrefillTileRows;

/// Applies R_in(x) = had_{rot_in}(sign_in * x) and dynamic per-row int8
/// quantization (§9.2). When `ids != nullptr`, row `r` uses sign vector
/// `sign_in[ids[r] * (K/32)]`; otherwise all rows share `sign_in[0..]`.
bool FitqRotateQuantizeA8(const float* x, const std::uint32_t* sign_in,
                          const std::int32_t* ids, std::uint32_t rows,
                          std::uint32_t K, std::uint32_t rot_in,
                          std::int8_t* act_i8, float* act_scale,
                          std::int32_t* act_sum, hipStream_t stream);

/// Decode/verify `gate_up` + R_out^-1 (+ optional fused SwiGLU) for routed FITQ
/// experts. When `out_up == nullptr`, writes `silu(gate) * up` into `out`;
/// otherwise writes `gate` into `out` and `up` into `out_up`.
bool FitqMoeGateUpSwiGluDecode(const FitqExpertStack& gate_up, const float* x,
                               const std::int32_t* ids, float* out,
                               std::uint32_t n_tokens, std::uint32_t used,
                               const FitqScratch& scratch, hipStream_t stream,
                               float* out_up = nullptr,
                               hipEvent_t ev_after_rot = nullptr);

/// Decode/verify `down` + R_out^-1 for routed FITQ experts.
bool FitqMoeDownDecode(const FitqExpertStack& down, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_tokens, std::uint32_t used,
                       const FitqScratch& scratch, hipStream_t stream,
                       hipEvent_t ev_after_rot = nullptr);

/// Builds device-side grouped decode worklist directly from `ids[0..slots-1]`.
bool FitqBuildDecodeGroupsDirect(const std::int32_t* ids, std::uint32_t slots,
                                 std::uint32_t used, std::uint32_t num_experts,
                                 std::uint32_t max_group,
                                 std::int32_t* rows_token,
                                 std::int32_t* rows_slot,
                                 const FitqScratch& scratch,
                                 hipStream_t stream);

/// Legacy wrapper building decode groups from `CompactRoutes` `bounds`/`counts`.
bool FitqBuildDecodeGroups(const std::int32_t* bounds,
                           const std::uint32_t* counts,
                           std::uint32_t num_experts,
                           const FitqScratch& scratch, hipStream_t stream);

/// Grouped multi-token decode/verify `gate_up` + R_out^-1 + SwiGLU.
bool FitqMoeGateUpSwiGluDecodeGrouped(
    const FitqExpertStack& gate_up, const float* x,
    const std::int32_t* rows_token, const std::int32_t* rows_slot, float* out,
    std::uint32_t n_tokens, std::uint32_t used, const FitqScratch& scratch,
    hipStream_t stream, hipEvent_t ev_after_rot = nullptr,
    std::uint32_t max_group = 4U);

/// Grouped multi-token decode/verify `down` + R_out^-1.
bool FitqMoeDownDecodeGrouped(const FitqExpertStack& down, const float* x,
                              const std::int32_t* ids,
                              const std::int32_t* rows_slot, float* out,
                              std::uint32_t n_tokens, std::uint32_t used,
                              const FitqScratch& scratch, hipStream_t stream,
                              hipEvent_t ev_after_rot = nullptr,
                              std::uint32_t max_group = 4U);

/// Prefill compacted `gate_up` + R_out^-1 + SwiGLU (`tile_rows = 64`).
bool FitqMoeGateUpSwiGluPrefill(const FitqExpertStack& gate_up,
                                const __half* x_half,
                                const std::int32_t* tiles,
                                std::uint32_t n_tiles,
                                const std::int32_t* bounds,
                                const std::int32_t* rows_token,
                                const std::int32_t* rows_slot, float* out_f32,
                                std::uint32_t n_tokens,
                                const FitqScratch& scratch, hipStream_t stream,
                                hipEvent_t ev_after_rot = nullptr,
                                __half* out_f16 = nullptr,
                                const FitqCodeBuckets* buckets = nullptr);

/// Prefill compacted `down` + R_out^-1 (`tile_rows = 64`).
bool FitqMoeDownPrefill(const FitqExpertStack& down, const float* x,
                        const std::int32_t* ids, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* bounds,
                        const std::int32_t* rows_slot, float* out_f32,
                        __half* out_f16, std::uint32_t slots,
                        const FitqScratch& scratch, hipStream_t stream,
                        hipEvent_t ev_after_rot = nullptr,
                        const FitqCodeBuckets* buckets = nullptr);

/// Prefill compacted `down` + R_out^-1 (`tile_rows = 64`) taking F16 inputs.
bool FitqMoeDownPrefillHalf(const FitqExpertStack& down, const __half* x_half,
                            const std::int32_t* ids, const std::int32_t* tiles,
                            std::uint32_t n_tiles, const std::int32_t* bounds,
                            const std::int32_t* rows_slot, float* out_f32,
                            __half* out_f16, std::uint32_t slots,
                            const FitqScratch& scratch, hipStream_t stream,
                            hipEvent_t ev_after_rot = nullptr,
                            const FitqCodeBuckets* buckets = nullptr);

}  // namespace gufo::ext::qwen38_flash_next_fitq::rocm
