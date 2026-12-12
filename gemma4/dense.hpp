#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "fitq/container.hpp"
#include "fitq/rocm/fitq.hpp"
#include "hip/external_dense.hpp"

namespace gufo::ext::gemma4_fitq {

struct DenseLowRankSpec {
  std::uint32_t layer{0};
  std::uint32_t target_kind{0};  // 0 = attn.o_proj, 1 = mlp.down_proj
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  std::uint32_t rank{0};
  const float* b{nullptr};  // [rows * rank]
  const float* a{nullptr};  // [rank * cols]
};

struct DenseAbliterateSpec {
  float scale{1.0F};
  const std::vector<float>* lam_attn{nullptr};
  const std::vector<float>* v_attn{nullptr};
  const std::vector<float>* lam_mlp{nullptr};
  const std::vector<float>* v_mlp{nullptr};
  std::vector<DenseLowRankSpec> low_rank;
};

/// Native GPU-resident FITQ dense projection backend for Gemma 4 dense models
/// (e.g. Gemma 4 31B). Keeps all 60 layers' `packed` (`t2`..`t6`) and `plain8`
/// projections in native FITQ layout on GPU, executing per-256-block rotated
/// A8 `Sdot4` decode (`n <= 16`) and `WmmaI8` prefill (`n > 16`).
class FitqGemma4Dense final : public models::gemma4::rocm::ExternalDense {
public:
  ~FitqGemma4Dense() override;
  FitqGemma4Dense(const FitqGemma4Dense&) = delete;
  FitqGemma4Dense& operator=(const FitqGemma4Dense&) = delete;

  /// Returns true if every target layer's dense projections in `file` match
  /// the native GPU FITQ dense constraints (`packed`/`plain8`, `N%128==0`,
  /// `K%256==0`, supported `rot_in`/`rot_out`).
  [[nodiscard]] static bool CanServe(const FitqFile& file,
                                     const models::gemma4::Config& config);

  [[nodiscard]] static std::shared_ptr<FitqGemma4Dense> Create(
      const FitqFile& file, const models::gemma4::Config& config,
      std::uint32_t max_rows, const DenseAbliterateSpec* abliterate,
      std::string* error);

  [[nodiscard]] std::size_t ResidentBytes() const noexcept override {
    return resident_bytes_;
  }

  [[nodiscard]] bool HasV(std::uint32_t layer) const noexcept override {
    return layer < layers_.size() && layers_[layer].has_v;
  }

  void ProjectQkv(std::uint32_t layer, const float* x_f32, const void* x_half,
                  bool use_half, std::uint32_t n, float* q_out, float* k_out,
                  float* v_out, hipStream_t stream) override;

  void ProjectAttnOut(std::uint32_t layer, const float* x_f32,
                      const void* x_half, bool use_half, std::uint32_t n,
                      float* y_out, hipStream_t stream) override;

  void ProjectFfnGateUpGeGlu(std::uint32_t layer, const float* x_f32,
                             const void* x_half, bool use_half, std::uint32_t n,
                             float* out_f32, void* out_half,
                             hipStream_t stream) override;

  void ProjectFfnDown(std::uint32_t layer, const float* x_f32,
                      const void* x_half, bool use_half, std::uint32_t n,
                      float* y_out, hipStream_t stream) override;

private:
  FitqGemma4Dense() = default;

  struct LowRankDev {
    const float* a{nullptr};  // [rank][K]
    const float* b{nullptr};  // [H][rank]
    std::uint32_t rank{0};
  };

  struct LayerData {
    rocm::FitqDenseMatrix q;
    rocm::FitqDenseMatrix k;
    rocm::FitqDenseMatrix v;
    rocm::FitqDenseMatrix o;
    rocm::FitqDenseMatrix gate;
    rocm::FitqDenseMatrix up;
    rocm::FitqDenseMatrix down;
    bool has_v{false};
    bool qkv_shared_sign{false};
    bool gate_up_shared_sign{false};
    float attn_lam{0.0F};
    const float* attn_v{nullptr};
    float mlp_lam{0.0F};
    const float* mlp_v{nullptr};
    LowRankDev attn_lr;
    LowRankDev mlp_lr;
  };

  std::vector<LayerData> layers_;
  std::vector<void*> allocations_;
  void* scratch_dev_{nullptr};
  rocm::FitqDenseScratch scratch_{};
  std::size_t resident_bytes_{0};
  float lr_scale_{1.0F};
};

}  // namespace gufo::ext::gemma4_fitq
