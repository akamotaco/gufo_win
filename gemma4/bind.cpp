#include "gemma4/bind.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "fitq/container.hpp"
#include "fitq/format.hpp"
#include "fitq/reference.hpp"
#include "gemma4/config_json.hpp"
#include "gemma4/dense.hpp"
#include "gemma4/experts.hpp"
#include "gemma4/tokenizer_json.hpp"
#include "hip/kernels.hpp"

namespace gufo::ext::gemma4_fitq {
namespace {

using models::gemma4::Config;
using models::gemma4::ExternalModelSource;
using models::gemma4::LayerWeights;
using models::gemma4::ModelOptions;
using models::gemma4::ModelWeights;
using models::gemma4::RopeFactors;
using models::gemma4::TensorRef;

struct HostStorage {
  std::deque<std::vector<std::uint8_t>> buffers;
  std::deque<std::string> names;

  std::uint8_t* Alloc(std::size_t bytes) {
    auto& buf = buffers.emplace_back(bytes);
    return buf.data();
  }
  std::string_view InternName(std::string name) {
    auto& s = names.emplace_back(std::move(name));
    return s;
  }
};

struct Gemma4LowRankEntry {
  std::uint32_t layer{0};
  std::uint32_t target_kind{0};  // 0 = self_attn.o_proj, 1 = mlp.down_proj
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  std::uint32_t rank{0};
  std::vector<float> b;  // [rows * rank]
  std::vector<float> a;  // [rank * cols]
};

struct Gemma4AbliterateVectors {
  bool enabled{false};
  std::uint32_t layers{0};
  std::uint32_t hidden{0};
  float scale{1.0F};
  std::string path;
  std::uint64_t file_size{0};
  std::vector<float> lam_attn;
  std::vector<float> lam_mlp;
  std::vector<float> lam_moe;
  std::vector<float> v_attn;  // [layers][hidden]
  std::vector<float> v_mlp;   // [layers][hidden]
  std::vector<float> v_moe;   // [layers][hidden]
  bool has_moe{false};
  std::vector<Gemma4LowRankEntry> low_rank;

  const float* VecAttn(std::uint32_t l) const {
    return (enabled && l < lam_attn.size() && lam_attn[l] != 0.0F)
               ? (v_attn.data() + static_cast<std::size_t>(l) * hidden)
               : nullptr;
  }
  float LamAttn(std::uint32_t l) const {
    return (enabled && l < lam_attn.size()) ? lam_attn[l] : 0.0F;
  }
  const float* VecMlp(std::uint32_t l) const {
    return (enabled && l < lam_mlp.size() && lam_mlp[l] != 0.0F)
               ? (v_mlp.data() + static_cast<std::size_t>(l) * hidden)
               : nullptr;
  }
  float LamMlp(std::uint32_t l) const {
    return (enabled && l < lam_mlp.size()) ? lam_mlp[l] : 0.0F;
  }
  bool FindLowRank(std::uint32_t l, std::uint32_t target_kind,
                   std::uint64_t rows, std::uint64_t cols,
                   FitqAddLowRank* out_lr) const {
    if (!enabled || low_rank.empty() || out_lr == nullptr)
      return false;
    for (const auto& e : low_rank) {
      if (e.layer == l && e.target_kind == target_kind) {
        if (e.rows != rows || e.cols != cols)
          return false;
        out_lr->b = e.b.data();
        out_lr->a = e.a.data();
        out_lr->rank = e.rank;
        out_lr->scale = scale;
        return true;
      }
    }
    return false;
  }
};

/// Loads optional Gemma 4 abliteration vectors from `GUFO_GEMMA4_ABLITERATE`
/// (fallback `GUFO_FITQ_ABLITERATE`), with optional global multiplier
/// `GUFO_GEMMA4_ABLITERATE_SCALE` (default 1.0).
/// Supports `G4LR` v1 (exact low-rank delta `W += scale * B * A`, e.g. Heretic
/// ARA), `G4AB` v1 (3-branch Householder), and `QFNV` v1 (2-branch Householder).
bool LoadGemma4AbliterateIfSet(std::uint32_t num_layers, std::uint32_t hidden,
                               Gemma4AbliterateVectors* out,
                               std::string* error) {
  const char* path = std::getenv("GUFO_GEMMA4_ABLITERATE");
  if (path == nullptr || path[0] == '\0')
    path = std::getenv("GUFO_FITQ_ABLITERATE");
  if (path == nullptr || path[0] == '\0')
    return true;

  float scale = 1.0F;
  if (const char* sc = std::getenv("GUFO_GEMMA4_ABLITERATE_SCALE");
      sc != nullptr && sc[0] != '\0') {
    char* end = nullptr;
    const float parsed = std::strtof(sc, &end);
    if (end == sc || !std::isfinite(parsed)) {
      if (error != nullptr)
        *error = std::string("GUFO_GEMMA4_ABLITERATE_SCALE: invalid float '") +
                 sc + "'";
      return false;
    }
    scale = parsed;
  }
  if (scale == 0.0F)
    return true;

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_GEMMA4_ABLITERATE: failed to open ") + path;
    return false;
  }
  std::uint32_t hdr[4]{};
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_GEMMA4_ABLITERATE: truncated header in ") +
               path;
    return false;
  }
  const bool is_g4lr = (std::memcmp(&hdr[0], "G4LR", 4) == 0);
  const bool is_g4ab = (std::memcmp(&hdr[0], "G4AB", 4) == 0);
  const bool is_qfnv = (std::memcmp(&hdr[0], "QFNV", 4) == 0);
  if ((!is_g4lr && !is_g4ab && !is_qfnv) || hdr[1] != 1U ||
      hdr[2] != num_layers || hdr[3] != hidden) {
    if (error != nullptr) {
      *error = std::string("GUFO_GEMMA4_ABLITERATE: invalid header in ") +
               path + " (expected G4LR/G4AB/QFNV v1 L=" +
               std::to_string(num_layers) + " H=" + std::to_string(hidden) +
               ", got v" + std::to_string(hdr[1]) + " L=" +
               std::to_string(hdr[2]) + " H=" + std::to_string(hdr[3]) + ")";
    }
    return false;
  }

  out->layers = num_layers;
  out->hidden = hidden;
  out->scale = scale;
  out->path = path;
  std::error_code ec;
  out->file_size = std::filesystem::file_size(path, ec);
  if (ec)
    out->file_size = 0ULL;

  if (is_g4lr) {
    std::uint32_t num_entries = 0;
    in.read(reinterpret_cast<char*>(&num_entries), sizeof(num_entries));
    if (!in || num_entries > num_layers * 4U) {
      if (error != nullptr)
        *error = std::string("GUFO_GEMMA4_ABLITERATE: invalid G4LR entry count in ") +
                 path;
      return false;
    }
    out->low_rank.resize(num_entries);
    std::uint32_t n_attn = 0, n_mlp = 0, total_rank = 0;
    for (std::uint32_t i = 0; i < num_entries; ++i) {
      std::uint32_t eh[5]{};
      in.read(reinterpret_cast<char*>(eh), sizeof(eh));
      if (!in || eh[0] >= num_layers || eh[1] > 1U || eh[2] == 0U ||
          eh[3] == 0U || eh[4] == 0U || eh[4] > 256U) {
        if (error != nullptr)
          *error = std::string("GUFO_GEMMA4_ABLITERATE: corrupt G4LR entry in ") +
                   path;
        return false;
      }
      Gemma4LowRankEntry& e = out->low_rank[i];
      e.layer = eh[0];
      e.target_kind = eh[1];
      e.rows = eh[2];
      e.cols = eh[3];
      e.rank = eh[4];
      const std::size_t b_cnt = static_cast<std::size_t>(e.rows) * e.rank;
      const std::size_t a_cnt = static_cast<std::size_t>(e.rank) * e.cols;
      e.b.resize(b_cnt);
      e.a.resize(a_cnt);
      in.read(reinterpret_cast<char*>(e.b.data()),
              static_cast<std::streamsize>(b_cnt * sizeof(float)));
      in.read(reinterpret_cast<char*>(e.a.data()),
              static_cast<std::streamsize>(a_cnt * sizeof(float)));
      if (!in) {
        if (error != nullptr)
          *error = std::string("GUFO_GEMMA4_ABLITERATE: truncated G4LR payload in ") +
                   path;
        return false;
      }
      if (e.target_kind == 0U)
        ++n_attn;
      else
        ++n_mlp;
      total_rank += e.rank;
    }
    out->enabled = (num_entries > 0U);
    if (out->enabled) {
      std::fprintf(
          stderr,
          "[GEMMA4-FITQ] Injecting G4LR low-rank delta (scale=%.3f): "
          "attn=%u/%u mlp=%u/%u total_rank=%u from %s\n",
          scale, n_attn, num_layers, n_mlp, num_layers, total_rank, path);
    }
    return true;
  }

  const std::size_t vec_elems = static_cast<std::size_t>(num_layers) * hidden;
  out->lam_attn.resize(num_layers);
  out->lam_mlp.resize(num_layers);
  out->lam_moe.resize(num_layers);
  out->v_attn.resize(vec_elems);
  out->v_mlp.resize(vec_elems);
  out->v_moe.resize(vec_elems);

  if (is_g4ab) {
    in.read(reinterpret_cast<char*>(out->lam_attn.data()),
            static_cast<std::streamsize>(num_layers * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->lam_mlp.data()),
            static_cast<std::streamsize>(num_layers * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->lam_moe.data()),
            static_cast<std::streamsize>(num_layers * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->v_attn.data()),
            static_cast<std::streamsize>(vec_elems * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->v_mlp.data()),
            static_cast<std::streamsize>(vec_elems * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->v_moe.data()),
            static_cast<std::streamsize>(vec_elems * sizeof(float)));
  } else {
    in.read(reinterpret_cast<char*>(out->lam_attn.data()),
            static_cast<std::streamsize>(num_layers * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->lam_moe.data()),
            static_cast<std::streamsize>(num_layers * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->v_attn.data()),
            static_cast<std::streamsize>(vec_elems * sizeof(float)));
    in.read(reinterpret_cast<char*>(out->v_moe.data()),
            static_cast<std::streamsize>(vec_elems * sizeof(float)));
    out->lam_mlp = out->lam_moe;
    out->v_mlp = out->v_moe;
  }
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_GEMMA4_ABLITERATE: truncated file ") + path;
    return false;
  }

  std::uint32_t n_attn = 0, n_mlp = 0, n_moe = 0;
  for (std::uint32_t i = 0; i < num_layers; ++i) {
    out->lam_attn[i] *= scale;
    out->lam_mlp[i] *= scale;
    out->lam_moe[i] *= scale;
    if (out->lam_attn[i] != 0.0F)
      ++n_attn;
    if (out->lam_mlp[i] != 0.0F)
      ++n_mlp;
    if (out->lam_moe[i] != 0.0F)
      ++n_moe;
  }
  out->has_moe = (n_moe > 0U);
  out->enabled = (n_attn > 0U || n_mlp > 0U || n_moe > 0U);
  if (out->enabled) {
    std::fprintf(
        stderr,
        "[GEMMA4-FITQ] Injecting %s abliteration (scale=%.3f): "
        "attn=%u/%u mlp=%u/%u moe=%u/%u layers from %s\n",
        is_g4ab ? "G4AB" : "QFNV", scale, n_attn, num_layers, n_mlp, num_layers,
        n_moe, num_layers, path);
  }
  return true;
}

class Binder {
public:
  Binder(const FitqFile& file, HostStorage& host, std::string* error)
      : file_(file), host_(host), error_(error) {}

  bool ok() const noexcept { return ok_; }

  void Fail(std::string msg) {
    if (ok_ && error_ != nullptr)
      *error_ = std::move(msg);
    ok_ = false;
  }

  bool ReadPart(const FitqPart& part, std::vector<std::uint8_t>* dst,
                const std::string& what) {
    dst->resize(static_cast<std::size_t>(part.nbytes));
    std::string err;
    if (!file_.ReadBytes(part.offset, dst->size(), dst->data(), &err)) {
      Fail("failed reading " + what + ": " + err);
      return false;
    }
    return true;
  }

  bool ReadSignWords(const std::string& sign_name, std::uint64_t expected_len,
                     std::vector<std::uint32_t>* out) {
    const FitqRecord* sr = file_.Find(sign_name);
    const std::size_t expected_bytes = SignWords(expected_len) * 4U;
    if (sr == nullptr || sr->kind != FitqKind::kSigns ||
        sr->bits.nbytes != expected_bytes) {
      Fail("missing or invalid sign vector: " + sign_name);
      return false;
    }
    out->resize(SignWords(expected_len));
    std::string err;
    if (!file_.ReadBytes(sr->bits.offset, expected_bytes, out->data(), &err)) {
      Fail("failed reading sign vector " + sign_name + ": " + err);
      return false;
    }
    return true;
  }

  /// Loads an `exact` tensor (`BF16`, `F16`, or `F32`) into a host `kF32` ref.
  TensorRef ExactF32(const std::string& name, std::uint64_t cols,
                     std::uint64_t rows = 1) {
    TensorRef ref;
    if (!ok_)
      return ref;
    const FitqRecord* rec = file_.Find(name);
    if (rec == nullptr || rec->kind != FitqKind::kExact) {
      Fail("missing exact tensor: " + name);
      return ref;
    }
    const std::uint64_t count = cols * rows;
    if (rec->Elements() != count) {
      Fail("unexpected element count for " + name);
      return ref;
    }
    std::vector<std::uint8_t> raw;
    if (!ReadPart(rec->data, &raw, name))
      return ref;

    auto* dst = reinterpret_cast<float*>(
        host_.Alloc(static_cast<std::size_t>(count) * sizeof(float)));
    if (rec->dtype == FitqExactDType::kF32) {
      if (raw.size() != count * 4ULL) {
        Fail("size mismatch for F32 tensor " + name);
        return ref;
      }
      std::memcpy(dst, raw.data(), raw.size());
    } else if (rec->dtype == FitqExactDType::kBF16) {
      if (raw.size() != count * 2ULL) {
        Fail("size mismatch for BF16 tensor " + name);
        return ref;
      }
      const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
      for (std::uint64_t i = 0; i < count; ++i)
        dst[i] = Bf16ToFloat(src[i]);
    } else if (rec->dtype == FitqExactDType::kF16) {
      if (raw.size() != count * 2ULL) {
        Fail("size mismatch for F16 tensor " + name);
        return ref;
      }
      const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
      for (std::uint64_t i = 0; i < count; ++i)
        dst[i] = HalfToFloat(src[i]);
    } else {
      Fail("unsupported exact dtype for " + name);
      return ref;
    }

    ref.data = dst;
    ref.type = core::GgmlType::kF32;
    ref.cols = cols;
    ref.rows = rows;
    ref.experts = 1;
    ref.shard = TensorRef::kHostShard;
    ref.name = host_.InternName(name);
    return ref;
  }

  /// Loads an optional scalar (e.g. `layer_scalar`) as FP32.
  float ScalarF32(const std::string& name, float default_val = 1.0F) {
    if (!ok_)
      return default_val;
    const FitqRecord* rec = file_.Find(name);
    if (rec == nullptr)
      return default_val;
    if (rec->kind != FitqKind::kExact || rec->Elements() != 1) {
      Fail("invalid scalar tensor: " + name);
      return default_val;
    }
    std::vector<std::uint8_t> raw;
    if (!ReadPart(rec->data, &raw, name))
      return default_val;
    float value = default_val;
    if (rec->dtype == FitqExactDType::kF32 && raw.size() == 4) {
      std::memcpy(&value, raw.data(), 4);
    } else if (rec->dtype == FitqExactDType::kBF16 && raw.size() == 2) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw.data(), 2);
      value = Bf16ToFloat(bits);
    } else if (rec->dtype == FitqExactDType::kF16 && raw.size() == 2) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw.data(), 2);
      value = HalfToFloat(bits);
    } else {
      Fail("unsupported scalar dtype for " + name);
      return default_val;
    }
    if (!std::isfinite(value)) {
      Fail("non-finite scalar tensor: " + name);
      return default_val;
    }
    return value;
  }

  /// Decodes and unrotates a 2D matrix (`plain8`, `packed`, or `int8row`)
  /// directly into a host `Q8_0` TensorRef `[rows][cols]`, with optional
  /// left-side Householder projection `W <- (I - lam * v * v^T) * W` and/or
  /// additive low-rank delta `W <- W + scale * B * A`.
  TensorRef MatrixQ8_0(const std::string& name, std::uint64_t cols,
                       std::uint64_t rows, bool required = true,
                       const float* left_ablate_vec = nullptr,
                       float left_ablate_lam = 0.0F,
                       const FitqAddLowRank* add_low_rank = nullptr) {
    TensorRef ref;
    if (!ok_)
      return ref;
    const FitqRecord* rec = file_.Find(name);
    if (rec == nullptr) {
      if (required)
        Fail("missing matrix tensor: " + name);
      return ref;
    }
    if (rec->shape.size() != 2 || rec->shape[0] != rows ||
        rec->shape[1] != cols || (cols % 32ULL) != 0ULL) {
      Fail("unexpected shape for matrix tensor: " + name);
      return ref;
    }

    const std::size_t q8_bytes =
        static_cast<std::size_t>(rows) * (static_cast<std::size_t>(cols) / 32U) *
        34U;
    std::uint8_t* dst = host_.Alloc(q8_bytes);

    if (rec->kind == FitqKind::kInt8Row) {
      std::vector<std::uint8_t> u8;
      std::vector<std::uint8_t> scale_raw;
      if (!ReadPart(rec->u8, &u8, name + ".u8") ||
          !ReadPart(rec->scale, &scale_raw, name + ".scale"))
        return ref;
      if (u8.size() != rows * cols || scale_raw.size() != rows * 2ULL) {
        Fail("corrupt int8row sizes in " + name);
        return ref;
      }
      Int8RowToQ8_0(u8.data(),
                    reinterpret_cast<const std::uint16_t*>(scale_raw.data()),
                    static_cast<std::uint32_t>(rows),
                    static_cast<std::uint32_t>(cols), dst);
    } else if (rec->kind == FitqKind::kPlain8) {
      std::vector<std::uint8_t> u8;
      std::vector<std::uint8_t> srow_raw;
      std::vector<std::uint32_t> sign_in;
      std::vector<std::uint32_t> sign_out;
      if (!ReadPart(rec->u8, &u8, name + ".u8") ||
          !ReadPart(rec->s_row, &srow_raw, name + ".s_row"))
        return ref;
      if (rec->rot_in > 1U && !ReadSignWords(rec->sign_in, cols, &sign_in))
        return ref;
      if (rec->rot_out > 1U) {
        std::vector<std::uint8_t> os_raw;
        if (!ReadPart(rec->out_signs, &os_raw, name + ".out_signs"))
          return ref;
        sign_out.resize(SignWords(rows));
        if (os_raw.size() != sign_out.size() * 4U) {
          Fail("corrupt out_signs size in " + name);
          return ref;
        }
        std::memcpy(sign_out.data(), os_raw.data(), os_raw.size());
      }
      UnrotatePlain8ToQ8_0(
          u8.data(), reinterpret_cast<const std::uint16_t*>(srow_raw.data()),
          static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols),
          sign_in.empty() ? nullptr : sign_in.data(), rec->rot_in,
          sign_out.empty() ? nullptr : sign_out.data(), rec->rot_out, dst,
          left_ablate_vec, left_ablate_lam, add_low_rank);
    } else if (rec->kind == FitqKind::kPacked) {
      const FitqCodeInfo* ci = CodeInfo(rec->code);
      if (ci == nullptr) {
        Fail("unsupported packed code in " + name);
        return ref;
      }
      std::vector<std::uint8_t> streams_raw;
      std::vector<std::uint8_t> srow_raw;
      std::vector<std::uint32_t> sign_in;
      std::vector<std::uint32_t> sign_out;
      if (!ReadPart(rec->streams, &streams_raw, name + ".streams") ||
          !ReadPart(rec->s_row, &srow_raw, name + ".s_row"))
        return ref;
      if (rec->rot_in > 1U && !ReadSignWords(rec->sign_in, cols, &sign_in))
        return ref;
      if (rec->rot_out > 1U) {
        std::vector<std::uint8_t> os_raw;
        if (!ReadPart(rec->out_signs, &os_raw, name + ".out_signs"))
          return ref;
        sign_out.resize(SignWords(rows));
        if (os_raw.size() != sign_out.size() * 4U) {
          Fail("corrupt out_signs size in " + name);
          return ref;
        }
        std::memcpy(sign_out.data(), os_raw.data(), os_raw.size());
      }
      UnrotatePackedToQ8_0(
          *ci, reinterpret_cast<const std::uint32_t*>(streams_raw.data()),
          rec->unit, reinterpret_cast<const std::uint16_t*>(srow_raw.data()),
          static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols),
          sign_in.empty() ? nullptr : sign_in.data(), rec->rot_in,
          sign_out.empty() ? nullptr : sign_out.data(), rec->rot_out, dst,
          left_ablate_vec, left_ablate_lam, add_low_rank);
    } else {
      Fail("unsupported matrix kind in " + name);
      return ref;
    }

    ref.data = dst;
    ref.type = core::GgmlType::kQ8_0;
    ref.cols = cols;
    ref.rows = rows;
    ref.experts = 1;
    ref.shard = TensorRef::kHostShard;
    ref.name = host_.InternName(name);
    return ref;
  }

private:
  const FitqFile& file_;
  HostStorage& host_;
  std::string* error_;
  bool ok_{true};
};

std::string DeriveLmPrefix(const std::string& layers_prefix) {
  constexpr std::string_view kLayers = "layers.";
  if (layers_prefix.size() >= kLayers.size() &&
      layers_prefix.compare(layers_prefix.size() - kLayers.size(),
                            kLayers.size(), kLayers) == 0) {
    return layers_prefix.substr(0, layers_prefix.size() - kLayers.size());
  }
  return "model.language_model.";
}

std::string DeriveModelName(const FitqFile& file) {
  const auto leaf = file.Directory().filename().string();
  if (!leaf.empty() && leaf != "." && leaf != "..")
    return leaf;
  return "Gemma 4 (FITQ)";
}

}  // namespace

std::optional<ExternalModelSource> LoadGemma4FitqSource(
    const std::string& model_path, const ModelOptions& options,
    std::string* error) {
  const bool prof = [] {
    const char* env = std::getenv("GUFO_FITQ_PROFILE");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }();
  const auto t0 = std::chrono::steady_clock::now();

  auto file = FitqFile::Open(model_path, error);
  if (!file)
    return std::nullopt;

  Config config{};
  RopeFactors rope_factors;
  std::uint32_t vocab_size = 0;
  if (!ParseGemma4Config(*file, &config, &rope_factors, &vocab_size, error))
    return std::nullopt;

  auto tokenizer = LoadGemma4Tokenizer(*file, error);
  if (!tokenizer)
    return std::nullopt;
  if (tokenizer->VocabSize() != vocab_size) {
    if (error != nullptr)
      *error = "tokenizer.json vocab size differs from config.json";
    return std::nullopt;
  }

  Gemma4AbliterateVectors abliterate;
  if (!LoadGemma4AbliterateIfSet(config.num_layers, config.hidden_size,
                                 &abliterate, error)) {
    return std::nullopt;
  }

  auto host_owner = std::make_shared<HostStorage>();
  Binder b(*file, *host_owner, error);

  ModelWeights w;
  w.config = config;
  w.vocab_size = vocab_size;
  w.rope_factors = std::move(rope_factors);

  const auto t_dense0 = std::chrono::steady_clock::now();
  w.token_embd =
      b.MatrixQ8_0(file->Names().embedding, config.hidden_size, vocab_size);
  if (!file->Names().head.empty() &&
      file->Names().head != file->Names().embedding &&
      file->Find(file->Names().head) != nullptr) {
    w.output = b.MatrixQ8_0(file->Names().head, config.hidden_size, vocab_size);
  } else {
    w.output = w.token_embd;
  }

  const std::string lm_prefix = DeriveLmPrefix(file->Names().layers);
  const std::string norm_name =
      file->Find(lm_prefix + "norm.weight") != nullptr
          ? (lm_prefix + "norm.weight")
          : std::string("model.norm.weight");
  w.output_norm = b.ExactF32(norm_name, config.hidden_size);

  const bool force_dense_q8 = [] {
    const char* env = std::getenv("GUFO_GEMMA4_FITQ_DENSE_Q8");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }();
  const bool use_native_dense =
      !force_dense_q8 && FitqGemma4Dense::CanServe(*file, config);

  w.layers.resize(config.num_layers);
  for (std::uint32_t l = 0; l < config.num_layers && b.ok(); ++l) {
    const std::string p = file->Names().layers + std::to_string(l) + ".";
    LayerWeights& lw = w.layers[l];
    const std::uint64_t H = config.hidden_size;
    const std::uint64_t hd = config.HeadDim(l);
    const std::uint64_t qd = config.QDim(l);
    const std::uint64_t kvd = config.KvDim(l);
    const std::uint64_t ffn = config.ffn_size;

    lw.attn_norm = b.ExactF32(p + "input_layernorm.weight", H);
    lw.attn_q_norm = b.ExactF32(p + "self_attn.q_norm.weight", hd);
    lw.attn_k_norm = b.ExactF32(p + "self_attn.k_norm.weight", hd);
    lw.post_attn_norm = b.ExactF32(p + "post_attention_layernorm.weight", H);
    lw.ffn_norm = b.ExactF32(p + "pre_feedforward_layernorm.weight", H);
    lw.post_ffn_norm = b.ExactF32(p + "post_feedforward_layernorm.weight", H);
    lw.output_scale = b.ScalarF32(p + "layer_scalar", 1.0F);

    if (!use_native_dense) {
      lw.attn_q = b.MatrixQ8_0(p + "self_attn.q_proj.weight", H, qd);
      lw.attn_k = b.MatrixQ8_0(p + "self_attn.k_proj.weight", H, kvd);
      lw.attn_v = b.MatrixQ8_0(p + "self_attn.v_proj.weight", H, kvd,
                               /*required=*/config.IsSliding(l));
      FitqAddLowRank attn_lr{};
      const bool has_attn_lr = abliterate.FindLowRank(l, 0U, H, qd, &attn_lr);
      lw.attn_output = b.MatrixQ8_0(p + "self_attn.o_proj.weight", qd, H,
                                    /*required=*/true, abliterate.VecAttn(l),
                                    abliterate.LamAttn(l),
                                    has_attn_lr ? &attn_lr : nullptr);
      lw.ffn_gate = b.MatrixQ8_0(p + "mlp.gate_proj.weight", H, ffn);
      lw.ffn_up = b.MatrixQ8_0(p + "mlp.up_proj.weight", H, ffn);
      FitqAddLowRank mlp_lr{};
      const bool has_mlp_lr = abliterate.FindLowRank(l, 1U, H, ffn, &mlp_lr);
      lw.ffn_down = b.MatrixQ8_0(p + "mlp.down_proj.weight", ffn, H,
                                 /*required=*/true, abliterate.VecMlp(l),
                                 abliterate.LamMlp(l),
                                 has_mlp_lr ? &mlp_lr : nullptr);
    }

    if (config.HasExperts()) {
      lw.router = b.ExactF32(p + "router.proj.weight", H, config.num_experts);
      lw.router_scale = b.ExactF32(p + "router.scale", H);
      lw.pre_ffn_norm_2 =
          b.ExactF32(p + "pre_feedforward_layernorm_2.weight", H);
      lw.post_ffn_norm_1 =
          b.ExactF32(p + "post_feedforward_layernorm_1.weight", H);
      lw.post_ffn_norm_2 =
          b.ExactF32(p + "post_feedforward_layernorm_2.weight", H);
      lw.down_exps_scale =
          b.ExactF32(p + "router.per_expert_scale", config.num_experts);
    }
  }
  if (!b.ok())
    return std::nullopt;

  if (prof) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_dense0)
                          .count();
    std::fprintf(stderr,
                 "[FITQ-LOAD] %s FWHT->Q8_0: %.1f ms\n",
                 use_native_dense ? "Embed + head (native GPU dense)"
                                  : "Dense + embed + head",
                 ms);
  }

  std::shared_ptr<models::gemma4::rocm::ExternalDense> dense;
  if (use_native_dense) {
    const std::uint32_t max_rows =
        options.prefill_chunk + models::gemma4::rocm::kSplitRows;
    DenseAbliterateSpec ab_spec{};
    const DenseAbliterateSpec* ab_ptr = nullptr;
    if (abliterate.enabled) {
      ab_spec.scale = abliterate.scale;
      if (!abliterate.lam_attn.empty()) {
        ab_spec.lam_attn = &abliterate.lam_attn;
        ab_spec.v_attn = &abliterate.v_attn;
      }
      if (!abliterate.lam_mlp.empty()) {
        ab_spec.lam_mlp = &abliterate.lam_mlp;
        ab_spec.v_mlp = &abliterate.v_mlp;
      }
      ab_spec.low_rank.reserve(abliterate.low_rank.size());
      for (const auto& e : abliterate.low_rank) {
        DenseLowRankSpec s{};
        s.layer = e.layer;
        s.target_kind = e.target_kind;
        s.rows = e.rows;
        s.cols = e.cols;
        s.rank = e.rank;
        s.b = e.b.data();
        s.a = e.a.data();
        ab_spec.low_rank.push_back(s);
      }
      ab_ptr = &ab_spec;
    }
    dense = FitqGemma4Dense::Create(*file, config, max_rows, ab_ptr, error);
    if (!dense)
      return std::nullopt;
  }

  std::shared_ptr<models::gemma4::rocm::ExternalExperts> experts;
  if (config.HasExperts()) {
    const std::uint32_t max_rows =
        options.prefill_chunk + models::gemma4::rocm::kSplitRows;
    experts = FitqGemma4Experts::Create(
        *file, config, max_rows, error,
        abliterate.has_moe ? &abliterate.lam_moe : nullptr,
        abliterate.has_moe ? &abliterate.v_moe : nullptr);
    if (!experts)
      return std::nullopt;
  }

  if (prof) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::fprintf(stderr, "[FITQ-LOAD] Total FITQ source bind: %.1f ms\n", ms);
  }

  std::string fingerprint = file->Identity();
  if (abliterate.enabled) {
    const auto leaf = std::filesystem::path(abliterate.path).filename().string();
    char sc_buf[32]{};
    std::snprintf(sc_buf, sizeof(sc_buf), "%.4g", abliterate.scale);
    fingerprint += "+ab:" + leaf + ":" + std::to_string(abliterate.file_size) +
                   ":s" + sc_buf;
  }

  ExternalModelSource source;
  source.model_name = DeriveModelName(*file);
  source.artifact_fingerprint = std::move(fingerprint);
  source.weights = std::move(w);
  source.tokenizer = std::move(tokenizer);
  source.external_experts = std::move(experts);
  source.external_dense = std::move(dense);
  source.host_owner = std::move(host_owner);
  return source;
}

}  // namespace gufo::ext::gemma4_fitq
