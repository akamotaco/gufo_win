#include "fitq/container.hpp"

#include <fitq_common/container_impl.hpp>

namespace gufo::fitq {
template class BasicFitqFile<
    ::gufo::ext::qwen38_flash_next_fitq::QfnFitqContainerTag>;
}  // namespace gufo::fitq

namespace gufo::ext::qwen38_flash_next_fitq {

bool ResolveFitqPath(const std::filesystem::path& path,
                     std::filesystem::path* dir_out,
                     std::filesystem::path* file_out, std::string* error) {
  return ::gufo::fitq::detail::ResolveFitqPathImpl(path, dir_out, file_out,
                                                   error);
}

bool IsFlashNextFitq(const std::filesystem::path& path) {
  return ::gufo::fitq::detail::FitqMatchesModelImpl(
      path, {"qwen4_exp"}, {"Qwen4ExpForConditionalGeneration"});
}

std::uint32_t FitqContextLength(const std::filesystem::path& path) {
  return ::gufo::fitq::detail::FitqContextLengthImpl(path);
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
