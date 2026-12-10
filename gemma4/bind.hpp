#pragma once

#include <optional>
#include <string>

#include "engine.hpp"

namespace gufo::ext::gemma4_fitq {

/// Opens a Gemma 4 FITQ model folder or `.fitq` file, decodes dense weights,
/// embeddings, head, and exact norms/routers into temporary host buffers,
/// uploads native FITQ routed experts to the GPU, and returns an
/// `ExternalModelSource` ready for `gemma4::Model::LoadExternal`.
std::optional<models::gemma4::ExternalModelSource> LoadGemma4FitqSource(
    const std::string& model_path, const models::gemma4::ModelOptions& options,
    std::string* error = nullptr);

}  // namespace gufo::ext::gemma4_fitq
