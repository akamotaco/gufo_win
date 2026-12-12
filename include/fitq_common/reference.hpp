#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::fitq {

/// Canonical view of an additive low-rank delta
/// `W[r, :] += scale * sum_k b[r, k] * a[k, :]` baked in FP32 prior to Q8_0 /
/// F16 quantization.
struct AddLowRankView {
  const float* b{nullptr};  // [N, rank] row-major
  const float* a{nullptr};  // [rank, K] row-major
  std::uint32_t rank{0};
  float scale{1.0F};
};

}  // namespace gufo::fitq
