#pragma once

#include <string>

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {

/// External DFlash2 loader registered with `gufo::models::qwen4exp::Dflash2`.
/// Recognizes native `.fitq` drafter files or folders containing `*.fitq`,
/// uploads raw packed FITQ `t6` (or `t2`..`t6`) weights & exact BF16 codebooks,
/// and dispatches GEMV/GEMM through gfx11 Wave32 WMMA FITQ kernels.
bool LoadFitqDflash2(const std::string& path,
                     gufo::models::qwen4exp::Dflash2::ExternalModel* out,
                     std::string* error);

}  // namespace gufo::ext::qwen38_flash_next_fitq
