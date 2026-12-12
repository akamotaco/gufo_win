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

// ---- Dense 2D FITQ projections (Gemma 4 31B, per-256-block A8) ----

/// Resident device view of one FITQ dense 2D projection (`packed` or `plain8`).
/// For `plain8`, `plain8_s8` holds GPU-repacked block-tiled signed int8
/// (`[N/128][K/16][128_rows][16_cols]`), produced by `FitqRepackPlain8Tiles16x16`.
struct FitqDenseMatrix {
  const std::uint32_t* streams{nullptr};    // packed tile streams (null if plain8)
  const std::int8_t* plain8_s8{nullptr};    // block-tiled int8 (null if packed)
  const __half* s_row{nullptr};             // [N] FP16 row scales
  const std::uint32_t* sign_in{nullptr};    // [K/32] bit-packed input signs (null if rot_in==1)
  const std::uint32_t* out_signs{nullptr};  // [N/32] bit-packed output signs (null if rot_out==1)
  float unit{1.0F};                         // 1.0f for plain8
  float c_shift{0.0F};                      // c256_s8 / 256.0f (0.0f for plain8)
  std::uint32_t N{0};                       // output rows (multiple of 128)
  std::uint32_t K{0};                       // input cols (multiple of 256)
  std::uint32_t rot_in{1};                  // 1, 64, 128, 256, 512, 1024, 2048, 4096
  std::uint32_t rot_out{1};                 // 1, 64, 128
  std::uint16_t W{0};                       // u32 words per 16x16 tile (0 for plain8)
  std::uint8_t code{0};                     // FitqCode (0..6 for packed)
  std::uint8_t is_plain8{0};                // 1 if plain8_s8, 0 if packed
};

/// Reusable device scratch for per-256-block rotated A8 activations + G4LR tmp
/// + split-K decode partial reduction buffers.
struct FitqDenseScratch {
  std::int8_t* act_i8{nullptr};       // [max_rows][max_K]
  float* act_scale{nullptr};          // [max_rows][max_K / 256]
  std::int32_t* act_sum{nullptr};     // [max_rows][max_K / 256]
  float* lr_tmp{nullptr};             // [max_rows][max_rank]
  float* decode_part{nullptr};        // split-K partial sums for decode (n <= 16)
  std::size_t decode_part_floats{0};  // capacity of `decode_part` in floats
  std::uint32_t max_rows{0};
  std::uint32_t max_K{0};             // multiple of 256
  std::uint32_t max_rank{0};
};

/// Applies R_in(x) = had_{rot_in}(sign_in * x) and per-256-block dynamic A8
/// quantization into `scratch`. Supports `K % 256 == 0` and
/// `rot_in in {1, 64, 128, 256, 512, 1024, 2048, 4096}`.
bool FitqDenseRotateQuantizeBlock256(const float* x_f32, const __half* x_half,
                                     bool use_half,
                                     const std::uint32_t* sign_in,
                                     std::uint32_t rows, std::uint32_t K,
                                     std::uint32_t rot_in,
                                     const FitqDenseScratch& scratch,
                                     hipStream_t stream);

/// Dense FITQ matrix multiply on pre-rotated per-256-block `scratch`
/// activations (`1 <= rows <= 16` decode/verify via Sdot4, `rows > 16` prefill
/// via WmmaI8). Writes FP32 `[rows][mat.N]` to `y_out`.
bool FitqDenseProject(const FitqDenseMatrix& mat,
                      const FitqDenseScratch& scratch, std::uint32_t rows,
                      float* y_out, hipStream_t stream);

/// Fused dense FITQ `gate + up + R_out^-1 + GeGLU` on pre-rotated per-256-block
/// `scratch` activations (`gate` and `up` share `N`, `K`, and `scratch`).
/// When `out_f16 != nullptr` (prefill), writes binary16 `[rows][gate.N]`;
/// otherwise writes FP32 `[rows][gate.N]` to `out_f32`.
bool FitqDenseGateUpGeGlu(const FitqDenseMatrix& gate,
                          const FitqDenseMatrix& up,
                          const FitqDenseScratch& scratch, std::uint32_t rows,
                          float* out_f32, __half* out_f16, hipStream_t stream);

/// Adds low-rank delta `y += scale * (x * A^T) * B^T` in FP32 for optional
/// runtime G4LR abliteration (`A: [rank][K]`, `B: [H][rank]`).
bool FitqAddLowRank(const float* x_f32, const __half* x_half, bool use_half,
                    const float* a_dev, const float* b_dev, float scale,
                    std::uint32_t rows, std::uint32_t K, std::uint32_t H,
                    std::uint32_t rank, float* lr_tmp, float* y_out,
                    hipStream_t stream);

/// In-place XOR 0x80 on `nbytes` device bytes (converts raw FITQ `plain8`
/// uint8 payload uploaded via async DMA into signed int8 in-place on GPU).
bool FitqXorBytes80(void* data, std::size_t nbytes, hipStream_t stream);

/// Repacks raw row-major `plain8` uint8 `[N][K]` into signed int8 block-tiled
/// `[N/128][K/16][128_rows][16_cols]` (`val ^ 0x80`) on GPU (`N % 128 == 0`,
/// `K % 256 == 0`). Eliminates power-of-2 stride L1D/DRAM aliasing and streams
/// 32 KiB sequentially per 256-col block in decode & 4 KiB/pair in prefill.
bool FitqRepackPlain8Tiles16x16(const void* src_u8, void* dst_s8_tiled,
                                std::uint32_t N, std::uint32_t K,
                                hipStream_t stream);

}  // namespace gufo::ext::gemma4_fitq::rocm
