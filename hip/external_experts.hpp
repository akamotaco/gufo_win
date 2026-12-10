#ifndef GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXTERNAL_EXPERTS_HPP_
#define GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXTERNAL_EXPERTS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// Optional device-resident routed expert backend supplied by an external
/// weight format (e.g. FITQ). Executor runs router scoring and selection via
/// MoeRoute, then delegates the gate/up GeGLU + down projection here.
class ExternalExperts {
public:
  virtual ~ExternalExperts() = default;

  /// Total device bytes owned by this backend (weights + private scratch).
  [[nodiscard]] virtual std::size_t ResidentBytes() const noexcept = 0;

  /// Decode / verification widths (n_tokens <= kMaxGroupSlots). May run on
  /// `expert_stream_` concurrently with the dense MLP.
  /// `x_f32`: [n_tokens][hidden] FP32 normalized expert inputs.
  /// `ids`: [n_tokens * used] int32 routed expert indices.
  /// `rows_token`, `rows_slot`: executor scratch arrays (at least slots ints).
  /// `act_f32`: [n_tokens * used][expert_ffn_size] FP32 scratch (`moe_act_`).
  /// `out_f32`: [n_tokens * used][hidden] FP32 expert outputs (`moe_out_`).
  virtual void Decode(std::uint32_t layer, const float* x_f32,
                      const std::int32_t* ids, std::int32_t* rows_token,
                      std::int32_t* rows_slot, float* act_f32, float* out_f32,
                      std::uint32_t n_tokens, std::uint32_t used,
                      hipStream_t stream) = 0;

  /// Prefill widths (n_tokens > kMaxGroupSlots).
  /// `x_half`: [n_tokens][hidden] binary16 normalized expert inputs.
  /// `ids`: [n_tokens * used] int32 routed expert indices.
  /// `counts`: [num_experts] uint32 routed assignment counts.
  /// `bounds`: [num_experts + 1] int32 compaction bounds scratch.
  /// `cursors`: [num_experts] int32 compaction cursors scratch.
  /// `rows_token`, `rows_slot`: compacted (token, slot) mapping scratch.
  /// `act_half`: [n_tokens * used][expert_ffn_size] binary16 scratch.
  /// `out_f32`: [n_tokens * used][hidden] FP32 expert outputs.
  virtual void Prefill(std::uint32_t layer, const void* x_half,
                       const std::int32_t* ids, const std::uint32_t* counts,
                       std::int32_t* bounds, std::int32_t* cursors,
                       std::int32_t* rows_token, std::int32_t* rows_slot,
                       void* act_half, float* out_f32, std::uint32_t n_tokens,
                       std::uint32_t used, hipStream_t stream) = 0;
};

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_KERNELS_ROCM_EXTERNAL_EXPERTS_HPP_
