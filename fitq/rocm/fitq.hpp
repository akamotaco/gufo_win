#pragma once

#include <fitq_common/rocm/types.hpp>

namespace gufo::ext::gemma4_fitq::rocm {

using ::gufo::fitq_rocm::FitqCodeBuckets;
using ::gufo::fitq_rocm::FitqExpertDesc;
using ::gufo::fitq_rocm::FitqExpertStack;
using ::gufo::fitq_rocm::FitqScratch;
using ::gufo::fitq_rocm::kFitqPrefillTileRows;

/// Applies R_in(x) = had_{rot_in}(sign_in * x) and dynamic per-row int8
/// quantization (§9.2).
bool FitqRotateQuantizeA8(const float* x, const std::uint32_t* sign_in,
                          const std::int32_t* ids, std::uint32_t rows,
                          std::uint32_t K, std::uint32_t rot_in,
                          std::int8_t* act_i8, float* act_scale,
                          std::int32_t* act_sum, hipStream_t stream);

/// Same as `FitqRotateQuantizeA8`, reading binary16 inputs directly.
bool FitqRotateQuantizeA8Half(const __half* x_half,
                              const std::uint32_t* sign_in,
                              const std::int32_t* ids, std::uint32_t rows,
                              std::uint32_t K, std::uint32_t rot_in,
                              std::int8_t* act_i8, float* act_scale,
                              std::int32_t* act_sum, hipStream_t stream);

/// Decode/verify `gate_up` + R_out^-1 (+ optional fused GeGLU) for routed FITQ
/// experts. Supports `half_n % 64 == 0` (`rot_out in {1, 64}`) and
/// `half_n % 128 == 0` (`rot_out in {1, 64, 128}`).
bool FitqMoeGateUpGeGluDecode(const FitqExpertStack& gate_up, const float* x,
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

/// Grouped multi-token decode/verify `gate_up` + R_out^-1 + GeGLU.
bool FitqMoeGateUpGeGluDecodeGrouped(
    const FitqExpertStack& gate_up, const float* x,
    const std::int32_t* rows_token, const std::int32_t* rows_slot, float* out,
    std::uint32_t n_tokens, std::uint32_t used, const FitqScratch& scratch,
    hipStream_t stream, hipEvent_t ev_after_rot = nullptr,
    std::uint32_t max_group = 8U);

/// Grouped multi-token decode/verify `down` + R_out^-1.
bool FitqMoeDownDecodeGrouped(const FitqExpertStack& down, const float* x,
                              const std::int32_t* ids,
                              const std::int32_t* rows_slot, float* out,
                              std::uint32_t n_tokens, std::uint32_t used,
                              const FitqScratch& scratch, hipStream_t stream,
                              hipEvent_t ev_after_rot = nullptr,
                              std::uint32_t max_group = 8U);

/// Prefill compacted `gate_up` + R_out^-1 + GeGLU (`tile_rows = 64`).
bool FitqMoeGateUpGeGluPrefill(const FitqExpertStack& gate_up,
                               const __half* x_half, const std::int32_t* tiles,
                               std::uint32_t n_tiles,
                               const std::int32_t* bounds,
                               const std::int32_t* rows_token,
                               const std::int32_t* rows_slot, float* out_f32,
                               std::uint32_t n_tokens,
                               const FitqScratch& scratch, hipStream_t stream,
                               hipEvent_t ev_after_rot = nullptr,
                               __half* out_f16 = nullptr,
                               const FitqCodeBuckets* buckets = nullptr);

/// Prefill compacted `down` + R_out^-1 (`tile_rows = 64`), taking FP32 inputs.
bool FitqMoeDownPrefill(const FitqExpertStack& down, const float* x,
                        const std::int32_t* ids, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* bounds,
                        const std::int32_t* rows_slot, float* out_f32,
                        __half* out_f16, std::uint32_t slots,
                        const FitqScratch& scratch, hipStream_t stream,
                        hipEvent_t ev_after_rot = nullptr,
                        const FitqCodeBuckets* buckets = nullptr);

/// Prefill compacted `down` + R_out^-1 (`tile_rows = 64`), taking F16 inputs.
bool FitqMoeDownPrefillHalf(const FitqExpertStack& down, const __half* x_half,
                            const std::int32_t* ids, const std::int32_t* tiles,
                            std::uint32_t n_tiles, const std::int32_t* bounds,
                            const std::int32_t* rows_slot, float* out_f32,
                            __half* out_f16, std::uint32_t slots,
                            const FitqScratch& scratch, hipStream_t stream,
                            hipEvent_t ev_after_rot = nullptr,
                            const FitqCodeBuckets* buckets = nullptr);

/// In-place row-wise Householder/orthogonal projection on FP32 rows `[rows, H]`.
bool FitqHouseholderRowsF32(float* y, std::uint32_t rows, std::uint32_t H,
                            const float* v_unit, float lam, hipStream_t stream);

// ---- Dense 2D FITQ projections (Gemma 4 31B, per-256-block A8) ----

struct FitqDenseMatrix {
  const std::uint32_t* streams{nullptr};
  const std::int8_t* plain8_s8{nullptr};
  const __half* s_row{nullptr};
  const std::uint32_t* sign_in{nullptr};
  const std::uint32_t* out_signs{nullptr};
  float unit{1.0F};
  float c_shift{0.0F};
  std::uint32_t N{0};
  std::uint32_t K{0};
  std::uint32_t rot_in{1};
  std::uint32_t rot_out{1};
  std::uint16_t W{0};
  std::uint8_t code{0};
  std::uint8_t is_plain8{0};
};

struct FitqDenseScratch {
  std::int8_t* act_i8{nullptr};
  float* act_scale{nullptr};
  std::int32_t* act_sum{nullptr};
  float* lr_tmp{nullptr};
  float* decode_part{nullptr};
  std::size_t decode_part_floats{0};
  std::uint32_t max_rows{0};
  std::uint32_t max_K{0};
  std::uint32_t max_rank{0};
};

bool FitqDenseRotateQuantizeBlock256(const float* x_f32, const __half* x_half,
                                     bool use_half,
                                     const std::uint32_t* sign_in,
                                     std::uint32_t rows, std::uint32_t K,
                                     std::uint32_t rot_in,
                                     const FitqDenseScratch& scratch,
                                     hipStream_t stream);

bool FitqDenseProject(const FitqDenseMatrix& mat,
                      const FitqDenseScratch& scratch, std::uint32_t rows,
                      float* y_out, hipStream_t stream);

bool FitqDenseGateUpGeGlu(const FitqDenseMatrix& gate,
                          const FitqDenseMatrix& up,
                          const FitqDenseScratch& scratch, std::uint32_t rows,
                          float* out_f32, __half* out_f16, hipStream_t stream);

bool FitqAddLowRank(const float* x_f32, const __half* x_half, bool use_half,
                    const float* a_dev, const float* b_dev, float scale,
                    std::uint32_t rows, std::uint32_t K, std::uint32_t H,
                    std::uint32_t rank, float* lr_tmp, float* y_out,
                    hipStream_t stream);

bool FitqXorBytes80(void* data, std::size_t nbytes, hipStream_t stream);

bool FitqRepackPlain8Tiles16x16(const void* src_u8, void* dst_s8_tiled,
                                std::uint32_t N, std::uint32_t K,
                                hipStream_t stream);

}  // namespace gufo::ext::gemma4_fitq::rocm
