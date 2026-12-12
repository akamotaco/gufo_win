#pragma once

// FITQ container reader (delegated to shared fitq-common).
#include <fitq_common/container.hpp>

#include "fitq/format.hpp"

namespace gufo::ext::gemma4_fitq {

using ::gufo::fitq::FitqNames;
using ::gufo::fitq::FitqPart;
using ::gufo::fitq::FitqRecord;

struct Gemma4FitqContainerTag {};
using FitqFile = ::gufo::fitq::BasicFitqFile<Gemma4FitqContainerTag>;

/// Fast probe of a model directory or `.fitq` file without parsing the full
/// tensor table: checks FITQ magic/version and config.json Gemma 4 model_type.
bool IsGemma4Fitq(const std::filesystem::path& path);

/// Native context length from config.json beside the `.fitq` file; 0 on failure.
std::uint32_t FitqContextLength(const std::filesystem::path& path);

/// Resolves a directory (holding exactly one `*.fitq` file) or direct `.fitq`
/// file path into `(directory, fitq_file)`.
bool ResolveFitqPath(const std::filesystem::path& path,
                     std::filesystem::path* dir_out,
                     std::filesystem::path* file_out,
                     std::string* error = nullptr);

}  // namespace gufo::ext::gemma4_fitq

namespace gufo::fitq {
extern template class BasicFitqFile<
    ::gufo::ext::gemma4_fitq::Gemma4FitqContainerTag>;
}  // namespace gufo::fitq
