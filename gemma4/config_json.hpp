#pragma once

#include <cstdint>
#include <string>

#include "config.hpp"
#include "fitq/container.hpp"
#include "weights.hpp"

namespace gufo::ext::gemma4_fitq {

/// Parses HuggingFace Gemma 4 `config.json` (`text_config`) into Gemma 4
/// engine `Config`, global `RopeFactors`, and `vocab_size`.
bool ParseGemma4Config(const FitqFile& file,
                       models::gemma4::Config* config_out,
                       models::gemma4::RopeFactors* rope_out,
                       std::uint32_t* vocab_out, std::string* error = nullptr);

}  // namespace gufo::ext::gemma4_fitq
