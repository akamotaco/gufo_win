#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "fitq/container.hpp"
#include "fitq/rocm/fitq.hpp"
#include "hip/external_experts.hpp"

namespace gufo::ext::gemma4_fitq {

/// Device-resident FITQ routed experts backend for Gemma 4 26B-A4B.
class FitqGemma4Experts final : public models::gemma4::rocm::ExternalExperts {
public:
  ~FitqGemma4Experts() override;
  FitqGemma4Experts(const FitqGemma4Experts&) = delete;
  FitqGemma4Experts& operator=(const FitqGemma4Experts&) = delete;

  /// Uploads all `config.num_layers` layers of routed FITQ `gate_up` and `down`
  /// expert stacks from `file` and allocates reusable A8/tile scratch sized for
  /// `max_rows` tokens. Optional `moe_ablate_lam[L]` and `moe_ablate_vec[L*H]`
  /// enable per-layer runtime Householder projection on MoE expert outputs.
  [[nodiscard]] static std::shared_ptr<FitqGemma4Experts> Create(
      const FitqFile& file, const models::gemma4::Config& config,
      std::uint32_t max_rows, std::string* error = nullptr,
      const std::vector<float>* moe_ablate_lam = nullptr,
      const std::vector<float>* moe_ablate_vec = nullptr);

  [[nodiscard]] std::size_t ResidentBytes() const noexcept override {
    return resident_bytes_;
  }

  void Decode(std::uint32_t layer, const float* x_f32, const std::int32_t* ids,
              std::int32_t* rows_token, std::int32_t* rows_slot, float* act_f32,
              float* out_f32, std::uint32_t n_tokens, std::uint32_t used,
              hipStream_t stream) override;

  void Prefill(std::uint32_t layer, const void* x_half, const std::int32_t* ids,
               const std::uint32_t* counts, std::int32_t* bounds,
               std::int32_t* cursors, std::int32_t* rows_token,
               std::int32_t* rows_slot, void* act_half, float* out_f32,
               std::uint32_t n_tokens, std::uint32_t used,
               hipStream_t stream) override;

private:
  FitqGemma4Experts() = default;

  struct StackEntry {
    rocm::FitqExpertStack stack{};
    std::vector<std::uint8_t> host_codes;
  };
  struct LayerEntry {
    StackEntry gate_up;
    StackEntry down;
  };

  std::uint32_t num_experts_{0};
  std::uint32_t experts_used_{0};
  std::uint32_t hidden_size_{0};
  std::vector<LayerEntry> layers_;
  std::vector<void*> allocations_;
  std::size_t resident_bytes_{0};
  std::vector<float> moe_ablate_lam_;
  float* moe_ablate_vec_dev_{nullptr};

  // Scratch allocations (owned by this instance; serialized by Executor).
  void* scratch_dev_{nullptr};
  rocm::FitqScratch scratch_{};
  std::int32_t* dev_tiles_{nullptr};
  std::int32_t* pinned_tiles_{nullptr};
  std::uint32_t* pinned_counts_{nullptr};
  std::uint32_t max_tiles_{0};

  // Optional GUFO_FITQ_PROFILE=1 timing.
  bool prof_enabled_{false};
  struct ProfBucket {
    std::uint64_t calls{0};
    std::uint64_t tokens{0};
    std::uint64_t tiles{0};
    double prep_ms{0.0};
    double rot_g_ms{0.0};
    double gate_up_ms{0.0};
    double rot_d_ms{0.0};
    double down_ms{0.0};
  };
  hipEvent_t ev_[6]{};
  ProfBucket pre_prof_{};
  ProfBucket dec_prof_{};
  void AccumulateProfile(ProfBucket& b, std::uint32_t n_tokens,
                         std::uint32_t n_tiles);
  void PrintProfile() const;
};

}  // namespace gufo::ext::gemma4_fitq
