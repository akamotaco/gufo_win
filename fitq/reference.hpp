#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fitq/format.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {

/// Decodes a `packed` matrix [N, K] into rotated-basis FP32 weights W~ [N, K].
void DecodePackedRotated(const FitqCodeInfo& ci, const std::uint32_t* streams,
                         double unit, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K, float* out);

/// Decodes a `plain8` matrix [N, K] into rotated-basis FP32 weights W~ [N, K].
void DecodePlain8Rotated(const std::uint8_t* u8, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K, float* out);

/// Decodes an `int8row` table [R, d] into FP32 [R, d].
void DecodeInt8Row(const std::uint8_t* u8, const std::uint16_t* scale,
                   std::uint32_t R, std::uint32_t d, float* out);

/// Decodes a `packedrow` table [R, d] into FP32 [R, d].
bool DecodePackedRow(const FitqCodeInfo& ci, const std::uint32_t* streams,
                     double unit, const std::uint16_t* scale,
                     std::uint32_t R, std::uint32_t d, float* out);

/// Unrotates W~ [N, K] (FP32) into original-basis W [N, K] (FP32) in FP64 per §7.4:
///   W = diag(s_out) * had_out * W~ * had_in * diag(s_in).
void UnrotateMatrixF64(const float* w_tilde, std::uint32_t N, std::uint32_t K,
                       const std::uint32_t* sign_in, std::uint32_t rot_in,
                       const std::uint32_t* sign_out, std::uint32_t rot_out,
                       float* out);

/// Optional additive low-rank delta `W[r, :] += sum_k b[r, k] * a[k, :]`
/// baked in FP32 prior to Q8_0 quantization (used for QFNL lm_head HanziFix).
struct FitqAddLowRank {
  const float* a{nullptr};  // [rank, K] (pre-scaled by strength)
  const float* b{nullptr};  // [N, rank] (pre-scaled by latin_scale)
  std::uint32_t rank{0};
};

/// Fast FP32 multithreaded unrotation of a `plain8` matrix directly into Q8_0
/// rows (with optional row/column block permutation for DeltaNet heads,
/// optional left-side Householder projection W <- (I - lam * v * v^T) * W,
/// and optional additive low-rank delta W <- W + B * A).
void UnrotatePlain8ToQ8_0(const std::uint8_t* u8, const std::uint16_t* s_row,
                          std::uint32_t N, std::uint32_t K,
                          const std::uint32_t* sign_in, std::uint32_t rot_in,
                          const std::uint32_t* sign_out, std::uint32_t rot_out,
                          const std::vector<std::uint32_t>& row_blocks,
                          std::uint32_t row_block_size,
                          const std::vector<std::uint32_t>& col_blocks,
                          std::uint32_t col_block_size,
                          std::uint8_t* q8_out,
                          const float* left_ablate_vec = nullptr,
                          float left_ablate_lam = 0.0F,
                          const FitqAddLowRank* add_low_rank = nullptr);

/// Fast FP32 multithreaded unrotation of a `plain8` matrix directly into F16
/// rows (with optional row/column block permutation; enables gufo's fused
/// `IndexerDecodeFused` path for sparse-attention indexer projections).
void UnrotatePlain8ToF16(const std::uint8_t* u8, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K,
                         const std::uint32_t* sign_in, std::uint32_t rot_in,
                         const std::uint32_t* sign_out, std::uint32_t rot_out,
                         const std::vector<std::uint32_t>& row_blocks,
                         std::uint32_t row_block_size,
                         const std::vector<std::uint32_t>& col_blocks,
                         std::uint32_t col_block_size,
                         std::uint16_t* f16_out);

/// Reference A8 linear (§9.2 / §9.3): y = R_out^-1(W~ * q_a8(R_in(x))).
void ReferencePackedLinearA8(const FitqCodeInfo& ci,
                             const std::uint32_t* streams, double unit,
                             const std::uint16_t* s_row,
                             const std::uint32_t* sign_in, std::uint32_t rot_in,
                             const std::uint32_t* sign_out,
                             std::uint32_t rot_out, std::uint32_t N,
                             std::uint32_t K, const float* x, float* y);

}  // namespace gufo::ext::qwen38_flash_next_fitq
