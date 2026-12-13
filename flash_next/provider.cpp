#include <exception>
#include <filesystem>
#include <gufo/ext/families/qwen/models/flash_next/runner.hpp>
#include <gufo/ext/generated/qwen38_flash_next_fitq_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "fitq/container.hpp"
#include "flash_next/dflash2_fitq.hpp"
#include "flash_next/stages.hpp"
#include "flash_next/weight_source.hpp"

namespace {

namespace fitq = gufo::ext::qwen38_flash_next_fitq;
namespace generated = gufo::ext::generated::extension_qwen38_flash_next_fitq;

bool ProbeFitq(std::string_view model_root) {
  try {
    return fitq::IsFlashNextFitq(std::filesystem::path(model_root));
  } catch (const std::exception&) {
    return false;
  }
}

std::shared_ptr<gufo::ext::TextModelRunner> Create(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  return gufo::models::qwen38_flash_next::CreateQwenFlashNextTextRunner(
      options, fitq::CreateFitqStages(), fitq::CreateFitqWeightSource(), error);
}

}  // namespace

void qwen38_flash_next_fitq_provider_register(gufo::ext::Registry& registry) {
  gufo::models::qwen4exp::Dflash2::RegisterExternalLoader(
      &fitq::LoadFitqDflash2);
  gufo::ext::ProviderInfo provider = generated::kProvider_flash_next_fitq;
  gufo::ext::TextProvider text;
  text.id = provider.id;
  text.probe = &ProbeFitq;
  text.create = &Create;
  registry.AddProvider(std::move(provider));
  registry.AddTextProvider(std::move(text));
}
