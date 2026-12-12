#ifndef GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXTERNAL_DENSE_HPP_
#define GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXTERNAL_DENSE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// Optional device-resident dense layer projection backend supplied by an
/// external weight format (e.g. FITQ). When attached to `DeviceModel`,
/// `Executor` delegates attention Q/K/V, attention O, FFN gate+up+GeGLU, and
/// FFN down projections for every target layer here instead of DeviceLayer
/// GGUF tensors.
class ExternalDense {
public:
  virtual ~ExternalDense() = default;

  /// Total device bytes owned by this backend (weights + private scratch).
  [[nodiscard]] virtual std::size_t ResidentBytes() const noexcept = 0;

  /// True if `layer` has a separate V projection (sliding layers).
  /// False on global k_eq_v layers where V shares K.
  [[nodiscard]] virtual bool HasV(std::uint32_t layer) const noexcept = 0;

  /// Q, K (and V when `HasV(layer)`) projections for `n` rows.
  /// `x_f32` ([n][hidden] FP32) is used when `!use_half`;
  /// `x_half` ([n][hidden] binary16) is used when `use_half`.
  /// Writes contiguous FP32 rows to `q_out` [n][QDim], `k_out` [n][KvDim],
  /// and `v_out` [n][KvDim] (ignored when `!HasV(layer)`).
  virtual void ProjectQkv(std::uint32_t layer, const float* x_f32,
                          const void* x_half, bool use_half, std::uint32_t n,
                          float* q_out, float* k_out, float* v_out,
                          hipStream_t stream) = 0;

  /// Attention output projection `[QDim -> hidden]` for `n` rows.
  virtual void ProjectAttnOut(std::uint32_t layer, const float* x_f32,
                              const void* x_half, bool use_half,
                              std::uint32_t n, float* y_out,
                              hipStream_t stream) = 0;

  /// Fused FFN gate + up + GeGLU `[hidden -> ffn_size]` for `n` rows.
  /// When `out_half != nullptr` (prefill), writes binary16 GeGLU rows to
  /// `out_half`; otherwise writes FP32 GeGLU rows to `out_f32`.
  virtual void ProjectFfnGateUpGeGlu(std::uint32_t layer, const float* x_f32,
                                     const void* x_half, bool use_half,
                                     std::uint32_t n, float* out_f32,
                                     void* out_half, hipStream_t stream) = 0;

  /// FFN down projection `[ffn_size -> hidden]` for `n` rows.
  virtual void ProjectFfnDown(std::uint32_t layer, const float* x_f32,
                              const void* x_half, bool use_half,
                              std::uint32_t n, float* y_out,
                              hipStream_t stream) = 0;
};

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXTERNAL_DENSE_HPP_
