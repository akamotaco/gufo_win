#include "gemma4/config_json.hpp"

#include <cmath>
#include <gufo/ext/json.hpp>
#include <string>
#include <vector>

namespace gufo::ext::gemma4_fitq {
namespace {

bool Fail(std::string* error, std::string msg) {
  if (error != nullptr)
    *error = std::move(msg);
  return false;
}

std::uint32_t GetU32(const json::Value& obj, const std::string& key,
                     std::uint32_t fallback = 0U) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null())
    return fallback;
  return static_cast<std::uint32_t>(v->as_double());
}

float GetF32(const json::Value& obj, const std::string& key,
             float fallback = 0.0F) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null())
    return fallback;
  return static_cast<float>(v->as_double());
}

bool GetBool(const json::Value& obj, const std::string& key,
             bool fallback = false) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null())
    return fallback;
  return v->as_bool();
}

}  // namespace

bool ParseGemma4Config(const FitqFile& file,
                       models::gemma4::Config* config_out,
                       models::gemma4::RopeFactors* rope_out,
                       std::uint32_t* vocab_out, std::string* error) {
  const json::Value& tc = file.TextConfig();
  if (!tc.is_object())
    return Fail(error, "Gemma 4 FITQ missing config.json text_config");

  models::gemma4::Config c{};
  c.num_layers = GetU32(tc, "num_hidden_layers");
  c.hidden_size = GetU32(tc, "hidden_size");
  c.ffn_size = GetU32(tc, "intermediate_size");
  c.context_length = GetU32(tc, "max_position_embeddings");
  c.rms_eps = GetF32(tc, "rms_norm_eps", 1e-6F);
  c.num_heads = GetU32(tc, "num_attention_heads");
  c.head_dim_sliding = GetU32(tc, "head_dim", 256U);
  c.head_dim_global = GetU32(tc, "global_head_dim", c.head_dim_sliding);
  c.rope_dim_sliding = c.head_dim_sliding;
  c.rope_dim_global = c.head_dim_global;
  c.sliding_window = GetU32(tc, "sliding_window", 1024U);
  c.final_logit_softcap = GetF32(tc, "final_logit_softcapping", 30.0F);

  if (GetU32(tc, "hidden_size_per_layer_input", 0U) != 0U) {
    return Fail(error,
                "Gemma 4 per-layer embeddings (PLE) are not supported");
  }
  if (GetU32(tc, "num_kv_shared_layers", 0U) != 0U) {
    return Fail(error,
                "Gemma 4 KV-shared target layers are not supported");
  }
  if (c.num_layers == 0 || c.hidden_size == 0 || c.ffn_size == 0 ||
      c.num_heads == 0 || c.head_dim_global == 0 || c.head_dim_sliding == 0) {
    return Fail(error, "incomplete Gemma 4 dimensions in config.json");
  }

  const std::uint32_t kv_sliding = GetU32(tc, "num_key_value_heads", c.num_heads);
  const std::uint32_t kv_global =
      GetU32(tc, "num_global_key_value_heads", kv_sliding);

  c.sliding.resize(c.num_layers, 1U);
  c.kv_heads.resize(c.num_layers, kv_sliding);
  if (const json::Value* lt = tc.find("layer_types");
      lt != nullptr && lt->is_array()) {
    const auto& items = lt->items();
    if (items.size() != c.num_layers) {
      return Fail(error, "config.json layer_types length != num_hidden_layers");
    }
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      const std::string kind = items[l].str();
      const bool is_sliding = (kind == "sliding_attention");
      c.sliding[l] = is_sliding ? 1U : 0U;
      c.kv_heads[l] = is_sliding ? kv_sliding : kv_global;
    }
  } else {
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      const bool is_global = ((l + 1U) % 6U == 0U);
      c.sliding[l] = is_global ? 0U : 1U;
      c.kv_heads[l] = is_global ? kv_global : kv_sliding;
    }
  }

  // RoPE parameters & proportional global frequency factors.
  c.rope_theta_global = 1000000.0F;
  c.rope_theta_sliding = 10000.0F;
  double partial_rotary_factor = 1.0;
  if (const json::Value* rp = tc.find("rope_parameters");
      rp != nullptr && rp->is_object()) {
    if (const json::Value* fa = rp->find("full_attention");
        fa != nullptr && fa->is_object()) {
      c.rope_theta_global = GetF32(*fa, "rope_theta", 1000000.0F);
      if (const json::Value* prf = fa->find("partial_rotary_factor");
          prf != nullptr && !prf->is_null()) {
        partial_rotary_factor = prf->as_double();
      }
    }
    if (const json::Value* sa = rp->find("sliding_attention");
        sa != nullptr && sa->is_object()) {
      c.rope_theta_sliding = GetF32(*sa, "rope_theta", 10000.0F);
    }
  }

  // MoE parameters (26B-A4B).
  const bool moe =
      GetBool(tc, "enable_moe_block", false) || GetU32(tc, "num_experts", 0U) > 0U;
  if (moe) {
    c.num_experts = GetU32(tc, "num_experts");
    c.experts_used = GetU32(tc, "top_k_experts");
    c.expert_ffn_size = GetU32(tc, "moe_intermediate_size");
    if (c.num_experts == 0 || c.num_experts > models::gemma4::kMaxExperts ||
        c.experts_used == 0 || c.experts_used > models::gemma4::kMaxExpertsUsed ||
        c.expert_ffn_size == 0) {
      return Fail(error, "unsupported Gemma 4 MoE parameters in config.json");
    }
  }

  const std::uint32_t vocab = GetU32(tc, "vocab_size", 262144U);
  if (vocab == 0 || vocab > 0x7fffffffU)
    return Fail(error, "invalid vocab_size in config.json");

  models::gemma4::RopeFactors rope;
  const std::uint32_t pairs = c.head_dim_global / 2U;
  const auto rotating = static_cast<std::uint32_t>(
      std::lround(static_cast<double>(pairs) * partial_rotary_factor));
  rope.values.assign(pairs, 1e30F);
  for (std::uint32_t i = 0; i < std::min(rotating, pairs); ++i)
    rope.values[i] = 1.0F;

  if (config_out != nullptr)
    *config_out = std::move(c);
  if (rope_out != nullptr)
    *rope_out = std::move(rope);
  if (vocab_out != nullptr)
    *vocab_out = vocab;
  return true;
}

}  // namespace gufo::ext::gemma4_fitq
