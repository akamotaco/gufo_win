#pragma once

#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>
#include <memory>

namespace gufo::ext::qwen38_flash_next_fitq {

std::unique_ptr<::gufo::ext::qwen::qwen4exp::WeightSource>
CreateFitqWeightSource();

}  // namespace gufo::ext::qwen38_flash_next_fitq
