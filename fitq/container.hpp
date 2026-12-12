#pragma once

// FITQ container reader (delegated to shared fitq-common).
#include <fitq_common/container.hpp>

#include "fitq/format.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {

using ::gufo::fitq::FitqNames;
using ::gufo::fitq::FitqPart;
using ::gufo::fitq::FitqRecord;

struct QfnFitqContainerTag {};
using FitqFile = ::gufo::fitq::BasicFitqFile<QfnFitqContainerTag>;

/// Fast probe of a model directory or `.fitq` file without parsing the full
/// tensor table: checks FITQ magic/version and config.json model_type.
bool IsFlashNextFitq(const std::filesystem::path& path);

/// Native context length from config.json beside the `.fitq` file; 0 on failure.
std::uint32_t FitqContextLength(const std::filesystem::path& path);

/// Resolves a directory (holding exactly one `*.fitq` file) or direct `.fitq`
/// file path into `(directory, fitq_file)`.
bool ResolveFitqPath(const std::filesystem::path& path,
                     std::filesystem::path* dir_out,
                     std::filesystem::path* file_out,
                     std::string* error = nullptr);

}  // namespace gufo::ext::qwen38_flash_next_fitq

namespace gufo::fitq {
extern template class BasicFitqFile<
    ::gufo::ext::qwen38_flash_next_fitq::QfnFitqContainerTag>;
}  // namespace gufo::fitq
