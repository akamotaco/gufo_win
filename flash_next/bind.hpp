#pragma once

#include <cstdint>
#include <deque>
#include <gufo/ext/families/qwen/models/flash_next/config.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weights.hpp>
#include <optional>
#include <string>
#include <vector>

#include "fitq/container.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {

using ::gufo::models::qwen4exp::Config;
using ::gufo::models::qwen4exp::ModelWeights;
using ::gufo::models::qwen4exp::TensorRef;

/// Per-expert source descriptor inside the `.fitq` file.
struct FitqExpertPartRef {
  FitqCode code{FitqCode::kUnknown};
  double unit{0.0};
  std::uint64_t streams_offset{0};
  std::uint64_t streams_bytes{0};
  std::uint64_t s_row_offset{0};
  std::uint64_t s_row_bytes{0};
  std::uint64_t out_signs_offset{0};
  std::uint64_t out_signs_bytes{0};
  std::uint64_t sign_in_offset{0};  // used when !shared_sign_in
  std::uint64_t sign_in_bytes{0};
};

/// Bound host descriptor stored in `TensorRef::format_state` for FITQ routed
/// expert stacks (`gate_up` and `down`), plus lightweight `up` alias.
struct FitqStackRef {
  bool is_up_alias{false};
  bool fused_gate_up{false};
  bool shared_sign_in{false};
  std::uint32_t N{0};        // total rows per expert (1280 for fused gate_up, 2560 for down)
  std::uint32_t K{0};        // cols per expert
  std::uint32_t rot_in{1};
  std::uint32_t rot_out{1};
  std::uint64_t shared_sign_in_offset{0};
  std::uint64_t shared_sign_in_bytes{0};
  std::vector<FitqExpertPartRef> parts;
};

struct FitqNgramShard {
  std::uint64_t scale_offset{0};
  std::uint64_t u8_offset{0};
  std::uint32_t rows{0};
};

struct FitqNgramRef {
  std::uint64_t total_rows{0};
  std::uint32_t row_dim{0};
  std::vector<FitqNgramShard> shards;
  std::vector<std::uint64_t> shard_starts;  // prefix sums of shard rows
};

struct HostTensors {
  std::deque<std::string> names;
  std::deque<std::vector<std::uint8_t>> buffers;
  std::deque<FitqStackRef> refs;

  void ReleaseBuffers() noexcept {
    buffers.clear();
  }
};

inline const FitqStackRef* RefOf(const TensorRef& t) noexcept {
  return static_cast<const FitqStackRef*>(t.format_state);
}

std::optional<Config> ConfigFromFitq(const FitqFile& file,
                                     std::string* error_msg = nullptr);

std::optional<ModelWeights> BindTrunk(const FitqFile& file, HostTensors& host,
                                      FitqNgramRef* ngram_out,
                                      std::string* error_msg = nullptr);

}  // namespace gufo::ext::qwen38_flash_next_fitq
