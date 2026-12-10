#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::ext::gemma4_fitq::rocm {

/// Per-expert device metadata for mixed-width FITQ routed expert stacks.
struct FitqExpertDesc {
  std::uint64_t stream_word_offset{0};  // u32 word offset into stack.streams
  float unit{0.0F};
  float c_shift{0.0F};   // c256_s8 / 256.0f
  std::uint8_t code{0};  // FitqCode (0..6: t2..t6)
  std::uint8_t xor80{0}; // 1 if q ^ 0x80808080 needed for signed sdot4
  std::uint16_t W{0};    // u32 words per 16x16 tile (16..48)
  std::uint32_t pad{0};
};

/// Resident device view of one FITQ routed expert stack (`gate_up` or `down`).
struct FitqExpertStack {
  const std::uint32_t* streams{nullptr};
  const __half* s_row{nullptr};             // [E][N]
  const std::uint32_t* out_signs{nullptr};  // [E][N/32] (null if rot_out == 1)
  const std::uint32_t* sign_in{nullptr};    // [1][K/32] if shared_sign_in, else [E][K/32]
  const FitqExpertDesc* descs{nullptr};     // [E]
  std::uint32_t N{0};                       // rows per expert (1408 for gate_up, 2816 for down)
  std::uint32_t K{0};                       // cols per expert (2816 for gate_up, 704 for down)
  std::uint32_t experts{0};
  std::uint32_t rot_in{1};
  std::uint32_t rot_out{1};
  bool shared_sign_in{false};
  bool fused_gate_up{false};
};

/// Reusable device scratch for A8 rotated activations and decode expert groups.
struct FitqScratch {
  std::int8_t* act_i8{nullptr};               // [max_act_rows][max_K]
  float* act_scale{nullptr};                  // [max_act_rows]
  std::int32_t* act_sum{nullptr};             // [max_act_rows]
  std::uint64_t* decode_groups{nullptr};      // [max_act_rows] packed {e | (m<<16), start}
  std::uint32_t* decode_num_groups{nullptr};  // [1] active group count
  std::size_t act_i8_bytes{0};
  std::uint32_t max_act_rows{0};
};

inline constexpr std::uint32_t kFitqPrefillTileRows = 64U;

/// Applies R_in(x) = had_{rot_in}(sign_in * x) and dynamic per-row int8
/// quantization (§9.2). When `ids != nullptr`, row `r` uses sign vector
/// `sign_in[ids[r] * (K/32)]`; otherwise all rows share `sign_in[0..]`.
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
/// When `out_up == nullptr`, writes `gelu_tanh(gate) * up` into `out`.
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

/// Builds device-side grouped decode worklist directly from `ids[0..slots-1]`
/// (groups of <= `max_group` slots sharing the same expert). Single 1-block
/// launch, zero host sync.
bool FitqBuildDecodeGroupsDirect(const std::int32_t* ids, std::uint32_t slots,
                                 std::uint32_t used, std::uint32_t num_experts,
                                 std::uint32_t max_group,
                                 std::int32_t* rows_token,
                                 std::int32_t* rows_slot,
                                 const FitqScratch& scratch,
                                 hipStream_t stream);

/// Grouped multi-token decode/verify `gate_up` + R_out^-1 + GeGLU.
/// Shares loaded/decoded FITQ weight tiles across up to 8 tokens (K <= 2816)
/// or 4 tokens (K <= 4096) per expert.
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

/// Per-code tile ranges for bucketed `<Code, W>` specialized prefill launches.
struct FitqCodeBuckets {
  std::uint32_t offset[7]{};
  std::uint32_t count[7]{};
};

/// Prefill compacted `gate_up` + R_out^-1 + GeGLU (`tile_rows = 64`).
/// Supports `half_n % 64 == 0` (`rot_out in {1, 64}`) and `half_n % 128 == 0`
/// (`rot_out in {1, 64, 128}`), with bucketed `<Code, W>` launches.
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

/// Prefill compacted `down` + R_out^-1 (`tile_rows = 64`), taking binary16
/// intermediate activations directly from `FitqMoeGateUpGeGluPrefill`.
bool FitqMoeDownPrefillHalf(const FitqExpertStack& down, const __half* x_half,
                            const std::int32_t* ids, const std::int32_t* tiles,
                            std::uint32_t n_tiles, const std::int32_t* bounds,
                            const std::int32_t* rows_slot, float* out_f32,
                            __half* out_f16, std::uint32_t slots,
                            const FitqScratch& scratch, hipStream_t stream,
                            hipEvent_t ev_after_rot = nullptr,
                            const FitqCodeBuckets* buckets = nullptr);

/// In-place row-wise Householder/orthogonal projection on FP32 rows `[rows, H]`:
///   y[r, :] <- y[r, :] - lam * <y[r, :], v_unit> * v_unit
/// Used for optional runtime MoE expert abliteration (HIP-graph safe).
bool FitqHouseholderRowsF32(float* y, std::uint32_t rows, std::uint32_t H,
                            const float* v_unit, float lam, hipStream_t stream);

}  // namespace gufo::ext::gemma4_fitq::rocm
