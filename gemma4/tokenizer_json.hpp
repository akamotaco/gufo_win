#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "fitq/container.hpp"
#include "tokenizer.hpp"

namespace gufo::ext::gemma4_fitq {

/// Builds a `gemma4::Tokenizer` from a HuggingFace `tokenizer.json` string
/// (with exact Gemma 4 token types matching llama.cpp / GGUF).
std::unique_ptr<models::gemma4::Tokenizer> LoadGemma4TokenizerFromJsonText(
    std::string_view tokenizer_json_text, std::string* error = nullptr);

/// Loads `tokenizer.json` beside `file` into a `gemma4::Tokenizer`.
std::unique_ptr<models::gemma4::Tokenizer> LoadGemma4Tokenizer(
    const FitqFile& file, std::string* error = nullptr);

}  // namespace gufo::ext::gemma4_fitq
