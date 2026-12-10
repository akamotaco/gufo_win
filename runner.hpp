#ifndef GUFO_MODELS_GEMMA4_RUNNER_HPP_
#define GUFO_MODELS_GEMMA4_RUNNER_HPP_

#include <functional>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <string>

#include "engine.hpp"

namespace gufo::models::gemma4 {

/// Callback loading an external-format Gemma 4 model (e.g. FITQ) into an
/// `ExternalModelSource`.
using ExternalModelLoader = std::function<std::optional<ExternalModelSource>(
    const std::string& model_path, const ModelOptions& options,
    std::string* error)>;

/// `TextProvider::create`: the serving runner over component-cache sessions,
/// with the MTP drafter for `--speculative mtp` and the vision sidecar when
/// one matches.
std::shared_ptr<ext::TextModelRunner> CreateGemma4TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

/// Serving runner over an external-format Gemma 4 model loaded via `loader`.
std::shared_ptr<ext::TextModelRunner> CreateGemma4ExternalTextRunner(
    const ext::TextRunnerOptions& options, const ExternalModelLoader& loader,
    std::string* error);

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_RUNNER_HPP_
