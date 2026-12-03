#pragma once

#include "src/runtime/quant/ggml_dequant.hpp"

// Compatibility with pre-0.39 extensions (e.g. gemma4-ext 0.2.2) before these
// helpers moved from gufo::quant to gufo::core.
namespace gufo::quant {
using core::EncodedSizeBytes;
using core::QuantizedBlockElements;
using core::QuantizedRowBytes;
}  // namespace gufo::quant
