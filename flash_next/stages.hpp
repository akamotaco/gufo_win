#pragma once

#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>
#include <memory>

namespace gufo::ext::qwen38_flash_next_fitq {

std::unique_ptr<::gufo::ext::qwen::qwen4exp::Stages> CreateFitqStages();

}  // namespace gufo::ext::qwen38_flash_next_fitq
