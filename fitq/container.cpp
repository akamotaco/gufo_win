#include "fitq/container.hpp"

#include <fitq_common/container_impl.hpp>

namespace gufo::fitq {
template class BasicFitqFile<
    ::gufo::ext::gemma4_fitq::Gemma4FitqContainerTag>;
}  // namespace gufo::fitq

namespace gufo::ext::gemma4_fitq {

bool ResolveFitqPath(const std::filesystem::path& path,
                     std::filesystem::path* dir_out,
                     std::filesystem::path* file_out, std::string* error) {
  return ::gufo::fitq::detail::ResolveFitqPathImpl(path, dir_out, file_out,
                                                   error);
}

bool IsGemma4Fitq(const std::filesystem::path& path) {
  return ::gufo::fitq::detail::FitqMatchesModelImpl(
      path, {"gemma4", "gemma4_text"},
      {"Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"});
}

std::uint32_t FitqContextLength(const std::filesystem::path& path) {
  return ::gufo::fitq::detail::FitqContextLengthImpl(path);
}

}  // namespace gufo::ext::gemma4_fitq
