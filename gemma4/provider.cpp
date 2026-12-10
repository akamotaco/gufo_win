#include <exception>
#include <filesystem>
#include <gufo/ext/generated/gemma4_fitq_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "fitq/container.hpp"
#include "gemma4/bind.hpp"
#include "runner.hpp"

namespace {

namespace fitq = gufo::ext::gemma4_fitq;
namespace g4 = gufo::models::gemma4;
namespace generated = gufo::ext::generated::extension_gemma4_fitq;

bool ProbeGemma4Fitq(std::string_view model_root) {
  try {
    return fitq::IsGemma4Fitq(std::filesystem::path(model_root));
  } catch (const std::exception&) {
    return false;
  }
}

std::shared_ptr<gufo::ext::TextModelRunner> CreateGemma4Fitq(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  return g4::CreateGemma4ExternalTextRunner(
      options, &fitq::LoadGemma4FitqSource, error);
}

}  // namespace

void gemma4_fitq_provider_register(gufo::ext::Registry& registry) {
  gufo::ext::ProviderInfo provider = generated::kProvider_gemma4_fitq;
  gufo::ext::TextProvider text;
  text.id = provider.id;
  text.probe = &ProbeGemma4Fitq;
  text.create = &CreateGemma4Fitq;
  text.speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 15,
                                .min_draft_tokens = 1,
                                .draft_policy = "calibrated"}};
  registry.AddProvider(std::move(provider));
  registry.AddTextProvider(std::move(text));
}
