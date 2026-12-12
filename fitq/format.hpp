#pragma once

// FITQ v1.0 format primitives (delegated to shared fitq-common).
#include <fitq_common/format.hpp>

namespace gufo::ext::qwen38_flash_next_fitq {

using namespace ::gufo::fitq;

inline constexpr std::uint32_t kNgramRowDim = 160;

}  // namespace gufo::ext::qwen38_flash_next_fitq
