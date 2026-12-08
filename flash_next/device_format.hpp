#pragma once

#include <cstdint>
#include <gufo/ext/families/qwen/models/flash_next/primitives.hpp>
#include <vector>

#include "fitq/rocm/fitq.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {

/// Stored in `Tensor::format_state()` for uploaded FITQ routed expert tensors.
struct DeviceFormat {
  rocm::FitqExpertStack stack;
  bool is_up_alias{false};  // true for ffn_up_exps when fused inside ffn_gate_exps
  std::vector<std::uint8_t> host_codes;  // [experts] FitqCode (0..6) for host bucketing
};

inline const DeviceFormat* DeviceFormatOf(
    const ::gufo::ext::qwen::qwen4exp::Tensor& t) noexcept {
  return static_cast<const DeviceFormat*>(t.format_state());
}

inline bool IsFitq(const ::gufo::ext::qwen::qwen4exp::Tensor& t) noexcept {
  return t.format_state() != nullptr;
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
