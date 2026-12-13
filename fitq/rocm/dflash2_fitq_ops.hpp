#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::ext::qwen38_flash_next_fitq::rocm {

inline constexpr int kFitqDflashMaxMats = 12;
inline constexpr std::uint32_t kFitqDflashBatchRows = 64;

struct FitqDflashMatDesc {
  const std::uint32_t* streams = nullptr;
  const __half* s_row = nullptr;
  const std::uint32_t* sign_in = nullptr;
  std::uint32_t M = 0;
  std::uint32_t K = 0;
  std::uint32_t rot_in = 1;
  std::uint16_t W = 0;
  std::uint8_t code = 6;
  float unit = 0.0F;
  float c_shift = 0.0F;
};

struct FitqDflashScratch {
  std::int8_t* act_i8 = nullptr;   // >= max(10 * 64 * 2560, 64 * 12800) bytes
  float* act_scale = nullptr;      // kFitqDflashMaxMats * kFitqDflashBatchRows
  std::int32_t* act_sum = nullptr; // kFitqDflashMaxMats * kFitqDflashBatchRows
  float* rot_f32 = nullptr;        // kFitqDflashBatchRows * max_K (for K > 4096)
  std::size_t act_i8_bytes = 0;
  std::size_t rot_f32_elems = 0;
};

/// Batched native FITQ DFlash2 GEMM/GEMV:
/// y[i][r][m] = (W[i] * x[r])[m] for i in [0, n), r in [0, rows).
/// x is F16 [rows][K], y[i] is F32 [rows][mats[i]->M].
/// Supports arbitrary rows (chunked internally by kFitqDflashBatchRows) and is
/// HIP-graph-capture safe (all descriptors passed by value, zero H2D copies).
bool LaunchFitqDflashGemm(hipStream_t stream, int n,
                          const FitqDflashMatDesc* const* mats,
                          std::uint32_t K, const __half* x, float* const* y,
                          std::uint32_t rows, const FitqDflashScratch& scratch);

}  // namespace gufo::ext::qwen38_flash_next_fitq::rocm
