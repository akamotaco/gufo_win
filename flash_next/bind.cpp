// Binds a FITQ checkpoint of Qwen3.8-Flash-Next to Gufo's qwen4exp runtime
// weight descriptors:
// - RMSNorm gammas stored as w are uploaded as (1 + w), except linear_attn.norm;
// - Gated DeltaNet value heads are permuted from checkpoint order (v = g*3 + r)
//   to runtime order (v = r*16 + g);
// - A_log -> -exp(A_log);
// - Indexer fused q|k projection is split into indexer_q and indexer_k;
// - Dense `plain8` projections (~3.95 GiB) and `int8row` embed_tokens (~0.59 GiB)
//   are unrotated / dequantized to Q8_0 on host in parallel so they run directly
//   on Gufo's fused Q8_0 decode/prefill kernels, and their host buffers are
//   freed immediately after GPU upload;
// - Routed experts (`packed` t2..t6, ~52.78 GiB) stay in native FITQ format and
//   carry FitqStackRef in TensorRef::format_state.
#include "flash_next/bind.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "fitq/reference.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {
namespace {

using ::gufo::models::qwen4exp::HcMixer;
using ::gufo::models::qwen4exp::kHostShard;
using ::gufo::models::qwen4exp::LayerWeights;

void QuantizeRowQ8_0(const float* x, std::uint8_t* out, std::size_t cols) {
  for (std::size_t b = 0; b < cols / 32; ++b) {
    const float* v = x + b * 32;
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i)
      amax = std::max(amax, std::fabs(v[i]));
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    std::uint8_t* block = out + b * 34;
    const std::uint16_t dh = FloatToHalf(d);
    std::memcpy(block, &dh, sizeof(dh));
    for (int i = 0; i < 32; ++i) {
      const auto q = static_cast<std::int8_t>(std::lround(v[i] * id));
      std::memcpy(block + 2 + i, &q, 1);
    }
  }
}

struct AbliterateVectors {
  bool enabled{false};
  std::uint32_t layers{0};
  std::uint32_t hidden{0};
  std::vector<float> lam_attn;
  std::vector<float> lam_moe;
  std::vector<float> v_attn;  // [layers][hidden]
  std::vector<float> v_moe;   // [layers][hidden]

  const float* VecAttn(std::uint32_t il) const noexcept {
    return (enabled && il < layers && lam_attn[il] != 0.0F)
               ? (v_attn.data() + static_cast<std::size_t>(il) * hidden)
               : nullptr;
  }
  float LamAttn(std::uint32_t il) const noexcept {
    return (enabled && il < layers) ? lam_attn[il] : 0.0F;
  }
};

bool LoadAbliterateIfSet(std::uint32_t num_layers, std::uint32_t hidden,
                         AbliterateVectors* out, std::string* error) {
  const char* path = std::getenv("GUFO_FITQ_ABLITERATE");
  if (path == nullptr || path[0] == '\0')
    return true;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_FITQ_ABLITERATE: failed to open ") + path;
    return false;
  }
  std::uint32_t hdr[4]{};
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!in || std::memcmp(&hdr[0], "QFNV", 4) != 0 || hdr[1] != 1U ||
      hdr[2] != num_layers || hdr[3] != hidden) {
    if (error != nullptr)
      *error = std::string("GUFO_FITQ_ABLITERATE: invalid QFNV header in ") + path;
    return false;
  }
  out->layers = num_layers;
  out->hidden = hidden;
  out->lam_attn.resize(num_layers);
  out->lam_moe.resize(num_layers);
  out->v_attn.resize(static_cast<std::size_t>(num_layers) * hidden);
  out->v_moe.resize(static_cast<std::size_t>(num_layers) * hidden);
  in.read(reinterpret_cast<char*>(out->lam_attn.data()),
          static_cast<std::streamsize>(out->lam_attn.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(out->lam_moe.data()),
          static_cast<std::streamsize>(out->lam_moe.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(out->v_attn.data()),
          static_cast<std::streamsize>(out->v_attn.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(out->v_moe.data()),
          static_cast<std::streamsize>(out->v_moe.size() * sizeof(float)));
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_FITQ_ABLITERATE: truncated file ") + path;
    return false;
  }
  std::uint32_t n_attn = 0, n_moe = 0;
  for (std::uint32_t i = 0; i < num_layers; ++i) {
    if (out->lam_attn[i] != 0.0F) ++n_attn;
    if (out->lam_moe[i] != 0.0F) ++n_moe;
  }
  if (n_moe > 0) {
    std::fprintf(stderr,
                 "[FITQ] WARNING: GUFO_FITQ_ABLITERATE file has %u non-zero "
                 "lam_moe entries; load-time baking applies lam_attn only.\n",
                 n_moe);
  }
  std::fprintf(stderr,
               "[FITQ] Baking QFNV Householder abliteration into %u/%u "
               "attention/SSM out_proj matrices from %s\n",
               n_attn, num_layers, path);
  out->enabled = true;
  return true;
}

struct LmHeadLora {
  bool enabled{false};
  std::uint32_t rank{0};
  std::vector<float> a;  // [rank, hidden] (scaled by strength)
  std::vector<float> b;  // [vocab, rank] (scaled by latin_scale)

  FitqAddLowRank View() const noexcept {
    return FitqAddLowRank{a.data(), b.data(), enabled ? rank : 0U};
  }
};

bool LoadLmHeadLoraIfSet(std::uint32_t hidden, std::uint32_t vocab,
                         LmHeadLora* out, std::string* error) {
  const char* path = std::getenv("GUFO_FITQ_LM_HEAD_LORA");
  if (path == nullptr || path[0] == '\0')
    return true;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_FITQ_LM_HEAD_LORA: failed to open ") + path;
    return false;
  }
  std::uint32_t hdr[5]{};
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!in || std::memcmp(&hdr[0], "QFNL", 4) != 0 || hdr[1] != 1U ||
      hdr[2] == 0U || hdr[2] > 64U || hdr[3] != hidden || hdr[4] != vocab) {
    if (error != nullptr)
      *error = std::string("GUFO_FITQ_LM_HEAD_LORA: invalid QFNL header in ") + path;
    return false;
  }
  const std::uint32_t rank = hdr[2];
  float strength = 1.0F;
  if (const char* s = std::getenv("GUFO_FITQ_LM_HEAD_LORA_STRENGTH");
      s != nullptr && s[0] != '\0')
    strength = std::strtof(s, nullptr);
  float latin_scale = 0.0F;
  if (const char* ls = std::getenv("GUFO_FITQ_LM_HEAD_LORA_LATIN_SCALE");
      ls != nullptr && ls[0] != '\0')
    latin_scale = std::strtof(ls, nullptr);

  if (strength == 0.0F) {
    std::fprintf(stderr,
                 "[FITQ] GUFO_FITQ_LM_HEAD_LORA_STRENGTH=0; skipping %s\n",
                 path);
    return true;
  }

  const std::size_t a_elems = static_cast<std::size_t>(rank) * hidden;
  const std::size_t b_elems = static_cast<std::size_t>(vocab) * rank;
  out->a.resize(a_elems);
  std::vector<std::uint16_t> b_f16(b_elems);
  in.read(reinterpret_cast<char*>(out->a.data()),
          static_cast<std::streamsize>(a_elems * sizeof(float)));
  in.read(reinterpret_cast<char*>(b_f16.data()),
          static_cast<std::streamsize>(b_elems * sizeof(std::uint16_t)));
  if (!in) {
    if (error != nullptr)
      *error = std::string("GUFO_FITQ_LM_HEAD_LORA: truncated file ") + path;
    return false;
  }

  for (float& v : out->a)
    v *= strength;

  out->b.resize(b_elems);
  std::uint32_t active_rows = 0;
  for (std::uint32_t r = 0; r < vocab; ++r) {
    bool row_nz = false;
    const std::size_t base = static_cast<std::size_t>(r) * rank;
    for (std::uint32_t k = 0; k < rank; ++k) {
      float v = HalfToFloat(b_f16[base + k]);
      if (latin_scale != 1.0F) {
        const float av = std::fabs(v);
        if (av > 0.0F && av < 2.5F)
          v *= latin_scale;
      }
      out->b[base + k] = v;
      if (v != 0.0F)
        row_nz = true;
    }
    if (row_nz)
      ++active_rows;
  }

  std::fprintf(stderr,
               "[FITQ] Baking QFNL lm_head LoRA (rank=%u, strength=%.2f, "
               "latin_scale=%.2f, active_rows=%u/%u) from %s\n",
               rank, strength, latin_scale, active_rows, vocab, path);
  out->rank = rank;
  out->enabled = true;
  return true;
}

struct Binder {
  const FitqFile& file;
  HostTensors& host;
  std::string* error;
  const AbliterateVectors* abliterate{nullptr};
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr)
      *error = std::move(message);
    ok = false;
  }

  const FitqRecord* Need(const std::string& name) {
    const FitqRecord* rec = file.Find(name);
    if (rec == nullptr)
      Fail("FITQ checkpoint misses tensor " + name);
    return rec;
  }

  std::string_view Name(std::string name) {
    host.names.push_back(std::move(name));
    return host.names.back();
  }

  std::vector<std::uint8_t> ReadPart(const FitqPart& part,
                                     const std::string& label) {
    if (part.nbytes == 0) {
      Fail("missing FITQ part for " + label);
      return {};
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(part.nbytes));
    std::string rerr;
    if (!file.ReadBytes(part.offset, buf.size(), buf.data(), &rerr)) {
      Fail("failed reading " + label + ": " + rerr);
      return {};
    }
    return buf;
  }

  std::vector<std::uint32_t> ReadSigns(const std::string& sign_name,
                                       std::uint32_t expected_n,
                                       std::uint32_t expected_block) {
    const FitqRecord* sr = Need(sign_name);
    if (sr == nullptr)
      return {};
    if (sr->kind != FitqKind::kSigns || sr->sign_n != expected_n ||
        sr->sign_block != expected_block) {
      Fail("invalid sign vector " + sign_name);
      return {};
    }
    const std::size_t nwords = SignWords(expected_n);
    std::vector<std::uint32_t> words(nwords);
    std::string rerr;
    if (sr->bits.nbytes != nwords * 4 ||
        !file.ReadBytes(sr->bits.offset, nwords * 4, words.data(), &rerr)) {
      Fail("failed reading sign vector " + sign_name + ": " + rerr);
      return {};
    }
    return words;
  }

  std::vector<float> ReadExactFloats(const FitqRecord& rec) {
    if (rec.kind != FitqKind::kExact) {
      Fail("expected exact tensor for " + rec.name);
      return {};
    }
    const auto raw = ReadPart(rec.data, rec.name);
    if (!ok)
      return {};
    const std::size_t count = static_cast<std::size_t>(rec.Elements());
    std::vector<float> v(count);
    switch (rec.dtype) {
      case FitqExactDType::kF16: {
        const auto* p = reinterpret_cast<const std::uint16_t*>(raw.data());
        for (std::size_t i = 0; i < count; ++i)
          v[i] = HalfToFloat(p[i]);
        break;
      }
      case FitqExactDType::kBF16: {
        const auto* p = reinterpret_cast<const std::uint16_t*>(raw.data());
        for (std::size_t i = 0; i < count; ++i)
          v[i] = Bf16ToFloat(p[i]);
        break;
      }
      case FitqExactDType::kF32: {
        std::memcpy(v.data(), raw.data(), count * sizeof(float));
        break;
      }
      default:
        Fail("unsupported float dtype in " + rec.name);
        return {};
    }
    return v;
  }

  TensorRef HostRef(std::string_view name, core::GgmlType type,
                    std::vector<std::uint8_t> bytes, std::uint64_t cols,
                    std::uint64_t rows) {
    host.buffers.push_back(std::move(bytes));
    TensorRef r;
    r.data = host.buffers.back().data();
    r.type = type;
    r.cols = cols;
    r.rows = rows;
    r.shard = kHostShard;
    r.name = name;
    return r;
  }

  TensorRef F32(std::string_view name, const std::vector<float>& v,
                std::uint64_t cols, std::uint64_t rows) {
    std::vector<std::uint8_t> bytes(v.size() * sizeof(float));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    return HostRef(name, core::GgmlType::kF32, std::move(bytes), cols, rows);
  }

  TensorRef ExactFloat(const std::string& name, float bias = 0.0F) {
    const FitqRecord* rec = Need(name);
    if (rec == nullptr)
      return {};
    auto v = ReadExactFloats(*rec);
    if (!ok)
      return {};
    if (bias != 0.0F) {
      for (float& x : v)
        x += bias;
    }
    const std::uint64_t cols = rec->shape.back();
    return F32(rec->name, v, cols, v.size() / cols);
  }

  /// Converts a dense 2D matrix (`plain8`, `exact`, or `packed`) to Q8_0 rows
  /// in original basis, with optional row/col block permutation, optional
  /// left-side Householder projection W <- (I - lam * v * v^T) * W, and
  /// optional additive low-rank delta W <- W + B * A.
  TensorRef DenseAsQ8(const std::string& name,
                      const std::vector<std::uint32_t>& row_blocks = {},
                      std::uint32_t row_block_size = 0,
                      const std::vector<std::uint32_t>& col_blocks = {},
                      std::uint32_t col_block_size = 0,
                      const float* left_ablate_vec = nullptr,
                      float left_ablate_lam = 0.0F,
                      const FitqAddLowRank* add_low_rank = nullptr) {
    const FitqRecord* rec = Need(name);
    if (rec == nullptr)
      return {};
    if (rec->shape.size() != 2) {
      Fail("expected 2D matrix for " + name);
      return {};
    }
    const auto N = static_cast<std::uint32_t>(rec->shape[0]);
    const auto K = static_cast<std::uint32_t>(rec->shape[1]);
    if (K % 32U != 0U) {
      Fail("Q8_0 matrix width must be multiple of 32: " + name);
      return {};
    }
    const std::uint32_t out_rows =
        row_blocks.empty() ? N
                           : static_cast<std::uint32_t>(row_blocks.size()) *
                                 row_block_size;
    const std::size_t q8_row_bytes = (K / 32U) * 34U;
    std::vector<std::uint8_t> q8_bytes(static_cast<std::size_t>(out_rows) *
                                       q8_row_bytes);

    if (rec->kind == FitqKind::kPlain8) {
      const auto u8 = ReadPart(rec->u8, name + ".u8");
      const auto srow_raw = ReadPart(rec->s_row, name + ".s_row");
      std::vector<std::uint32_t> sig_in;
      std::vector<std::uint32_t> sig_out;
      if (rec->rot_in > 1U)
        sig_in = ReadSigns(rec->sign_in, K, rec->rot_in);
      if (rec->rot_out > 1U) {
        const auto os_raw = ReadPart(rec->out_signs, name + ".out_signs");
        if (ok) {
          sig_out.resize(os_raw.size() / 4);
          std::memcpy(sig_out.data(), os_raw.data(), os_raw.size());
        }
      }
      if (!ok)
        return {};
      UnrotatePlain8ToQ8_0(
          u8.data(), reinterpret_cast<const std::uint16_t*>(srow_raw.data()), N,
          K, sig_in.empty() ? nullptr : sig_in.data(), rec->rot_in,
          sig_out.empty() ? nullptr : sig_out.data(), rec->rot_out, row_blocks,
          row_block_size, col_blocks, col_block_size, q8_bytes.data(),
          left_ablate_vec, left_ablate_lam, add_low_rank);
      return HostRef(rec->name, core::GgmlType::kQ8_0, std::move(q8_bytes), K,
                     out_rows);
    }

    if (rec->kind == FitqKind::kExact) {
      const auto v = ReadExactFloats(*rec);
      if (!ok)
        return {};
      std::vector<float> perm_row(K);
      for (std::uint32_t dst_r = 0; dst_r < out_rows; ++dst_r) {
        std::uint32_t src_r = dst_r;
        if (!row_blocks.empty()) {
          const std::uint32_t blk = dst_r / row_block_size;
          const std::uint32_t off = dst_r % row_block_size;
          src_r = row_blocks[blk] * row_block_size + off;
        }
        const float* row_ptr = v.data() + static_cast<std::size_t>(src_r) * K;
        if (!col_blocks.empty()) {
          for (std::size_t b = 0; b < col_blocks.size(); ++b) {
            std::memcpy(perm_row.data() + b * col_block_size,
                        row_ptr + static_cast<std::size_t>(col_blocks[b]) *
                                      col_block_size,
                        static_cast<std::size_t>(col_block_size) * sizeof(float));
          }
          row_ptr = perm_row.data();
        }
        if (add_low_rank != nullptr && add_low_rank->rank > 0U) {
          if (row_ptr != perm_row.data()) {
            std::memcpy(perm_row.data(), row_ptr,
                        static_cast<std::size_t>(K) * sizeof(float));
            row_ptr = perm_row.data();
          }
          const float* b_row = add_low_rank->b +
                               static_cast<std::size_t>(dst_r) * add_low_rank->rank;
          for (std::uint32_t k = 0; k < add_low_rank->rank; ++k) {
            const float bk = b_row[k];
            if (bk == 0.0F)
              continue;
            const float* ak = add_low_rank->a + static_cast<std::size_t>(k) * K;
            for (std::uint32_t c = 0; c < K; ++c)
              perm_row[c] += bk * ak[c];
          }
        }
        QuantizeRowQ8_0(row_ptr,
                        q8_bytes.data() + static_cast<std::size_t>(dst_r) *
                                              q8_row_bytes,
                        K);
      }
      return HostRef(rec->name, core::GgmlType::kQ8_0, std::move(q8_bytes), K,
                     out_rows);
    }

    Fail("unsupported dense projection kind in " + name);
    return {};
  }

  /// Converts a small dense 2D matrix (`plain8` or `exact`) to F16 rows in
  /// original basis (used for sparse-attention `indexer_q`/`indexer_k` so
  /// Gufo's single-launch `IndexerDecodeFused` kernel activates during decode).
  TensorRef DenseAsF16(const std::string& name,
                       const std::vector<std::uint32_t>& row_blocks = {},
                       std::uint32_t row_block_size = 0) {
    const FitqRecord* rec = Need(name);
    if (rec == nullptr)
      return {};
    if (rec->shape.size() != 2) {
      Fail("expected 2D matrix for " + name);
      return {};
    }
    const auto N = static_cast<std::uint32_t>(rec->shape[0]);
    const auto K = static_cast<std::uint32_t>(rec->shape[1]);
    const std::uint32_t out_rows =
        row_blocks.empty() ? N
                           : static_cast<std::uint32_t>(row_blocks.size()) *
                                 row_block_size;
    std::vector<std::uint8_t> f16_bytes(static_cast<std::size_t>(out_rows) * K *
                                        2U);
    auto* f16_ptr = reinterpret_cast<std::uint16_t*>(f16_bytes.data());

    if (rec->kind == FitqKind::kPlain8) {
      const auto u8 = ReadPart(rec->u8, name + ".u8");
      const auto srow_raw = ReadPart(rec->s_row, name + ".s_row");
      std::vector<std::uint32_t> sig_in;
      std::vector<std::uint32_t> sig_out;
      if (rec->rot_in > 1U)
        sig_in = ReadSigns(rec->sign_in, K, rec->rot_in);
      if (rec->rot_out > 1U) {
        const auto os_raw = ReadPart(rec->out_signs, name + ".out_signs");
        if (ok) {
          sig_out.resize(os_raw.size() / 4);
          std::memcpy(sig_out.data(), os_raw.data(), os_raw.size());
        }
      }
      if (!ok)
        return {};
      UnrotatePlain8ToF16(
          u8.data(), reinterpret_cast<const std::uint16_t*>(srow_raw.data()), N,
          K, sig_in.empty() ? nullptr : sig_in.data(), rec->rot_in,
          sig_out.empty() ? nullptr : sig_out.data(), rec->rot_out, row_blocks,
          row_block_size, {}, 0U, f16_ptr);
      return HostRef(rec->name, core::GgmlType::kF16, std::move(f16_bytes), K,
                     out_rows);
    }

    if (rec->kind == FitqKind::kExact) {
      const auto v = ReadExactFloats(*rec);
      if (!ok)
        return {};
      for (std::uint32_t dst_r = 0; dst_r < out_rows; ++dst_r) {
        std::uint32_t src_r = dst_r;
        if (!row_blocks.empty()) {
          const std::uint32_t blk = dst_r / row_block_size;
          const std::uint32_t off = dst_r % row_block_size;
          src_r = row_blocks[blk] * row_block_size + off;
        }
        const float* row_ptr = v.data() + static_cast<std::size_t>(src_r) * K;
        std::uint16_t* dst = f16_ptr + static_cast<std::size_t>(dst_r) * K;
        for (std::uint32_t c = 0; c < K; ++c)
          dst[c] = FloatToHalf(row_ptr[c]);
      }
      return HostRef(rec->name, core::GgmlType::kF16, std::move(f16_bytes), K,
                     out_rows);
    }

    Fail("unsupported F16 dense projection kind in " + name);
    return {};
  }

  /// Converts `int8row` embedding table [R, d] into Q8_0 rows in parallel.
  TensorRef Int8RowAsQ8(const std::string& name) {
    const FitqRecord* rec = Need(name);
    if (rec == nullptr)
      return {};
    if (rec->kind == FitqKind::kExact)
      return DenseAsQ8(name);
    if (rec->kind != FitqKind::kInt8Row || rec->shape.size() != 2 ||
        rec->shape[1] % 32U != 0U) {
      Fail("expected int8row [R, d] with d % 32 == 0 for " + name);
      return {};
    }
    const auto R = static_cast<std::uint32_t>(rec->shape[0]);
    const auto d = static_cast<std::uint32_t>(rec->shape[1]);
    const auto scale_raw = ReadPart(rec->scale, name + ".scale");
    const auto u8_raw = ReadPart(rec->u8, name + ".u8");
    if (!ok)
      return {};
    const auto* scales =
        reinterpret_cast<const std::uint16_t*>(scale_raw.data());
    const std::size_t q8_row_bytes = (d / 32U) * 34U;
    std::vector<std::uint8_t> q8_bytes(static_cast<std::size_t>(R) *
                                       q8_row_bytes);

    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const unsigned workers = std::min<unsigned>(hw, 16U);
    auto worker = [&](unsigned wid) {
      std::vector<float> row_f(d);
      const std::uint32_t per = (R + workers - 1U) / workers;
      const std::uint32_t lo = wid * per;
      const std::uint32_t hi = std::min(R, lo + per);
      for (std::uint32_t r = lo; r < hi; ++r) {
        const float sc = HalfToFloat(scales[r]);
        const std::uint8_t* src = u8_raw.data() + static_cast<std::size_t>(r) * d;
        for (std::uint32_t c = 0; c < d; ++c)
          row_f[c] = sc * static_cast<float>(static_cast<int>(src[c]) - 128);
        QuantizeRowQ8_0(row_f.data(),
                        q8_bytes.data() + static_cast<std::size_t>(r) * q8_row_bytes,
                        d);
      }
    };
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (unsigned w = 0; w < workers; ++w)
      threads.emplace_back(worker, w);
    for (auto& th : threads)
      th.join();

    return HostRef(rec->name, core::GgmlType::kQ8_0, std::move(q8_bytes), d, R);
  }

  /// Binds a 512-expert FITQ packed stack (`gate_up` or `down`).
  TensorRef BindExpertStack(const std::string& layer_prefix,
                            std::uint32_t num_experts, const std::string& suffix,
                            bool fused_gate_up, std::uint32_t logical_rows,
                            std::uint32_t cols) {
    FitqStackRef* ref = &host.refs.emplace_back();
    ref->fused_gate_up = fused_gate_up;
    ref->N = fused_gate_up ? (logical_rows * 2U) : logical_rows;
    ref->K = cols;
    ref->parts.reserve(num_experts);

    std::string shared_sign_name;
    for (std::uint32_t e = 0; e < num_experts; ++e) {
      const std::string tname = layer_prefix + file.Names().experts + "." +
                                std::to_string(e) + "." + suffix;
      const FitqRecord* rec = Need(tname);
      if (rec == nullptr)
        return {};
      if (rec->kind != FitqKind::kPacked || rec->shape.size() != 2 ||
          rec->shape[0] != ref->N || rec->shape[1] != ref->K ||
          CodeInfo(rec->code) == nullptr) {
        Fail("invalid FITQ packed expert record: " + tname);
        return {};
      }
      if (e == 0) {
        ref->rot_in = rec->rot_in;
        ref->rot_out = rec->rot_out;
        shared_sign_name = rec->sign_in;
        ref->shared_sign_in = !shared_sign_name.empty();
      } else {
        if (rec->rot_in != ref->rot_in || rec->rot_out != ref->rot_out) {
          Fail("expert stack mixes rotation block sizes: " + tname);
          return {};
        }
        if (rec->sign_in != shared_sign_name)
          ref->shared_sign_in = false;
      }

      FitqExpertPartRef part;
      part.code = rec->code;
      part.unit = rec->unit;
      part.streams_offset = rec->streams.offset;
      part.streams_bytes = rec->streams.nbytes;
      part.s_row_offset = rec->s_row.offset;
      part.s_row_bytes = rec->s_row.nbytes;
      part.out_signs_offset = rec->out_signs.offset;
      part.out_signs_bytes = rec->out_signs.nbytes;
      if (rec->rot_in > 1U) {
        const FitqRecord* sig = Need(rec->sign_in);
        if (sig == nullptr || sig->kind != FitqKind::kSigns ||
            sig->sign_n != ref->K || sig->sign_block != ref->rot_in) {
          Fail("invalid sign_in for expert " + tname);
          return {};
        }
        part.sign_in_offset = sig->bits.offset;
        part.sign_in_bytes = sig->bits.nbytes;
      }
      ref->parts.push_back(part);
    }

    if (ref->shared_sign_in && !ref->parts.empty()) {
      ref->shared_sign_in_offset = ref->parts[0].sign_in_offset;
      ref->shared_sign_in_bytes = ref->parts[0].sign_in_bytes;
    }

    TensorRef tr;
    tr.type = core::GgmlType::kI32;
    tr.cols = cols;
    tr.rows = logical_rows;
    tr.experts = num_experts;
    tr.name = Name(layer_prefix + file.Names().experts + "." + suffix);
    tr.format_state = ref;
    return tr;
  }

  TensorRef MakeUpAlias(const std::string& layer_prefix,
                        std::uint32_t num_experts, std::uint32_t logical_rows,
                        std::uint32_t cols) {
    FitqStackRef* ref = &host.refs.emplace_back();
    ref->is_up_alias = true;
    ref->N = logical_rows;
    ref->K = cols;
    TensorRef tr;
    tr.type = core::GgmlType::kI32;
    tr.cols = cols;
    tr.rows = logical_rows;
    tr.experts = num_experts;
    tr.name = Name(layer_prefix + file.Names().experts + ".up_alias");
    tr.format_state = ref;
    return tr;
  }

  HcMixer Mixer(const std::string& prefix, bool inject) {
    HcMixer m;
    m.norm = ExactFloat(prefix + ".hc_norm.weight", 1.0F);
    m.down = DenseAsQ8(prefix + ".input_mix_weight_down.weight");
    m.up = DenseAsQ8(prefix + ".input_mix_weight_up.weight");
    if (inject)
      m.inject = ExactFloat(prefix + ".block_inject_weight.weight");
    return m;
  }

  void Attention(const std::string& p, const Config& c, std::uint32_t layer_idx,
                 LayerWeights& l) {
    l.attn_q = DenseAsQ8(p + "q_proj.weight");
    l.attn_k = DenseAsQ8(p + "k_proj.weight");
    l.attn_v = DenseAsQ8(p + "v_proj.weight");
    const float* av = abliterate != nullptr ? abliterate->VecAttn(layer_idx) : nullptr;
    const float al = abliterate != nullptr ? abliterate->LamAttn(layer_idx) : 0.0F;
    l.attn_out = DenseAsQ8(p + "o_proj.weight", {}, 0U, {}, 0U, av, al);
    l.attn_q_norm = ExactFloat(p + "q_norm.weight", 1.0F);
    l.attn_k_norm = ExactFloat(p + "k_norm.weight", 1.0F);

    // Fused indexer [q (heads*dim) | k (dim)]
    const std::uint32_t q_blocks = c.indexer_heads * c.indexer_head_dim / 128U;
    const std::uint32_t k_blocks = c.indexer_head_dim / 128U;
    std::vector<std::uint32_t> q_idx(q_blocks);
    std::iota(q_idx.begin(), q_idx.end(), 0U);
    std::vector<std::uint32_t> k_idx(k_blocks);
    std::iota(k_idx.begin(), k_idx.end(), q_blocks);
    l.indexer_q = DenseAsF16(p + "indexer.index_qk_proj.weight", q_idx, 128U);
    l.indexer_k = DenseAsF16(p + "indexer.index_qk_proj.weight", k_idx, 128U);
    l.indexer_q_norm = ExactFloat(p + "indexer.q_layernorm.weight", 1.0F);
    l.indexer_k_norm = ExactFloat(p + "indexer.k_layernorm.weight", 1.0F);
  }

  static std::vector<std::uint32_t> ValueHeadOrder(const Config& c) {
    const std::uint32_t groups = c.ssm_num_k_heads;
    const std::uint32_t per = c.ssm_num_v_heads / c.ssm_num_k_heads;
    std::vector<std::uint32_t> perm(c.ssm_num_v_heads);
    for (std::uint32_t r = 0; r < per; ++r)
      for (std::uint32_t g = 0; g < groups; ++g)
        perm[r * groups + g] = g * per + r;
    return perm;
  }

  void DeltaNet(const std::string& p, const Config& c, std::uint32_t layer_idx,
                LayerWeights& l) {
    const auto heads = ValueHeadOrder(c);
    if (c.ssm_head_dim != 128U || c.SsmKeyDim() % 128U != 0U) {
      Fail("gated DeltaNet head reorder needs 128-wide heads");
      return;
    }
    const std::uint32_t qk_blocks = 2U * c.SsmKeyDim() / 128U;
    std::vector<std::uint32_t> qkv(qk_blocks + heads.size());
    std::iota(qkv.begin(), qkv.begin() + qk_blocks, 0U);
    for (std::size_t j = 0; j < heads.size(); ++j)
      qkv[qk_blocks + j] = qk_blocks + heads[j];

    l.ssm_qkv = DenseAsQ8(p + "in_proj_qkv.weight", qkv, 128U);
    l.ssm_gate = DenseAsQ8(p + "in_proj_z.weight", heads, 128U);
    const float* av = abliterate != nullptr ? abliterate->VecAttn(layer_idx) : nullptr;
    const float al = abliterate != nullptr ? abliterate->LamAttn(layer_idx) : 0.0F;
    l.ssm_out = DenseAsQ8(p + "out_proj.weight", {}, 0U, heads, 128U, av, al);

    const auto per_head = [&](const std::string& name, bool exp_neg) {
      const FitqRecord* rec = Need(name);
      if (rec == nullptr)
        return TensorRef{};
      const auto v = ReadExactFloats(*rec);
      if (!ok)
        return TensorRef{};
      const std::size_t row = v.size() / heads.size();
      std::vector<float> out(v.size());
      for (std::size_t j = 0; j < heads.size(); ++j) {
        for (std::size_t i = 0; i < row; ++i) {
          const float x = v[heads[j] * row + i];
          out[j * row + i] = exp_neg ? -std::exp(x) : x;
        }
      }
      return F32(rec->name, out, row == 1 ? heads.size() : row,
                 row == 1 ? 1 : heads.size());
    };
    l.ssm_a = per_head(p + "A_log", true);
    l.ssm_dt = per_head(p + "dt_bias", false);
    l.ssm_alpha = per_head(p + "in_proj_a.weight", false);
    l.ssm_beta = per_head(p + "in_proj_b.weight", false);
    l.ssm_norm = ExactFloat(p + "norm.weight");

    if (const FitqRecord* rec = Need(p + "conv1d.weight")) {
      const auto v = ReadExactFloats(*rec);
      if (!ok)
        return;
      const std::uint32_t kernel = c.ssm_conv_kernel;
      const std::uint32_t channels = c.SsmConvChannels();
      if (v.size() != static_cast<std::size_t>(channels) * kernel) {
        Fail("gated DeltaNet conv1d shape mismatch: " + p);
        return;
      }
      std::vector<float> out(v.size());
      const std::uint32_t qk = 2U * c.SsmKeyDim();
      for (std::uint32_t ch = 0; ch < channels; ++ch) {
        std::uint32_t src = ch;
        if (ch >= qk) {
          const std::uint32_t head = (ch - qk) / c.ssm_head_dim;
          src = qk + heads[head] * c.ssm_head_dim + (ch - qk) % c.ssm_head_dim;
        }
        std::copy_n(v.begin() + static_cast<std::size_t>(src) * kernel, kernel,
                    out.begin() + static_cast<std::size_t>(ch) * kernel);
      }
      l.ssm_conv1d = F32(rec->name, out, kernel, channels);
    }
  }

  void Ple(const std::string& p, LayerWeights& l) {
    l.ple_key = DenseAsQ8(p + "key_proj.weight");
    l.ple_value = DenseAsQ8(p + "value_proj.weight");
    l.ple_norm_key = ExactFloat(p + "norm_key.weight", 1.0F);
    l.ple_norm_query = ExactFloat(p + "norm_query.weight", 1.0F);
    l.ple_norm_conv = ExactFloat(p + "norm_conv.weight", 1.0F);
    l.ple_conv1d = ExactFloat(p + "conv1d.weight");
    if (ok) {
      l.ple_conv1d.cols = 4;
      l.ple_conv1d.rows = l.ple_conv1d.ElementCount() / 4;
    }
  }

  void Moe(const std::string& layer_prefix, const Config& c, LayerWeights& l) {
    const std::string mp = layer_prefix + "mlp.";
    l.router = ExactFloat(mp + "gate.weight");
    l.shexp_gate_inp = ExactFloat(mp + "shared_expert_gate.weight");
    l.shexp_gate = DenseAsQ8(mp + "shared_expert.gate_proj.weight");
    l.shexp_up = DenseAsQ8(mp + "shared_expert.up_proj.weight");
    l.shexp_down = DenseAsQ8(mp + "shared_expert.down_proj.weight");
    l.ffn_gate_exps = BindExpertStack(layer_prefix, c.num_experts, "gate_up",
                                      /*fused_gate_up=*/true, c.expert_ff,
                                      c.hidden_size);
    l.ffn_up_exps =
        MakeUpAlias(layer_prefix, c.num_experts, c.expert_ff, c.hidden_size);
    l.ffn_down_exps = BindExpertStack(layer_prefix, c.num_experts, "down",
                                      /*fused_gate_up=*/false, c.hidden_size,
                                      c.expert_ff);
  }
};

std::optional<std::vector<std::uint64_t>> ReadI64Values(
    const FitqFile& file, const FitqRecord* rec) {
  if (rec == nullptr || rec->kind != FitqKind::kExact ||
      rec->dtype != FitqExactDType::kI64)
    return std::nullopt;
  const std::size_t n = static_cast<std::size_t>(rec->Elements());
  std::vector<std::int64_t> raw(n);
  if (rec->data.nbytes != n * 8 ||
      !file.ReadBytes(rec->data.offset, n * 8, raw.data()))
    return std::nullopt;
  std::vector<std::uint64_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (raw[i] < 0)
      return std::nullopt;
    out[i] = static_cast<std::uint64_t>(raw[i]);
  }
  return out;
}

std::int32_t FindPleLayer(const FitqFile& file, std::uint32_t layers) {
  for (std::uint32_t i = 0; i < layers; ++i) {
    if (file.Find(file.Names().layers + std::to_string(i) +
                  ".ple.key_proj.weight") != nullptr)
      return static_cast<std::int32_t>(i);
  }
  return -1;
}

}  // namespace

std::optional<Config> ConfigFromFitq(const FitqFile& file,
                                     std::string* error_msg) {
  const json::Value& t = file.TextConfig();
  const auto u32 = [&](const char* key) {
    return static_cast<std::uint32_t>(t.member_size(key));
  };
  Config c;
  c.num_layers = u32("num_hidden_layers");
  c.nextn_layers = 0;
  c.num_layers_all = c.num_layers;
  c.hidden_size = u32("hidden_size");
  c.vocab_size = u32("vocab_size");
  c.context_length = u32("max_position_embeddings");
  c.rms_eps = static_cast<float>(t.member_double("rms_norm_eps", 1e-6));
  c.hc_count = u32("hc_count");
  c.hc_low_rank = u32("hc_lowrank");
  c.full_attention_interval = u32("full_attention_interval");
  c.num_heads = u32("num_attention_heads");
  c.num_kv_heads = u32("num_key_value_heads");
  c.head_dim = u32("head_dim");
  const json::Value* rope = t.find("rope_parameters");
  const double partial =
      rope != nullptr
          ? rope->member_double("partial_rotary_factor",
                                t.member_double("partial_rotary_factor", 0.0))
          : t.member_double("partial_rotary_factor", 0.0);
  c.rotary_dim = static_cast<std::uint32_t>(std::lround(c.head_dim * partial));
  c.rope_theta = static_cast<float>(
      rope != nullptr ? rope->member_double("rope_theta") : 0.0);
  if (rope != nullptr) {
    if (const json::Value* sections = rope->find("mrope_section");
        sections != nullptr && sections->size() == 3) {
      for (std::size_t i = 0; i < 3; ++i)
        c.rope_sections[i] =
            static_cast<std::uint32_t>(sections->items()[i].as_size());
    }
  }
  c.indexer_heads = u32("indexer_n_heads");
  c.indexer_head_dim = u32("indexer_head_dim");
  c.indexer_top_k = u32("indexer_budget");
  c.compress_ratio = u32("indexer_compress_ratio");
  c.ssm_conv_kernel = u32("linear_conv_kernel_dim");
  c.ssm_head_dim = u32("linear_key_head_dim");
  c.ssm_num_k_heads = u32("linear_num_key_heads");
  c.ssm_num_v_heads = u32("linear_num_value_heads");
  c.ssm_inner_size = c.ssm_num_v_heads * u32("linear_value_head_dim");
  c.num_experts = u32("num_experts");
  c.num_experts_used = u32("num_experts_per_tok");
  c.expert_ff = u32("moe_intermediate_size");
  c.shared_expert_ff = u32("shared_expert_intermediate_size");

  const auto fail = [&](std::string msg) -> std::optional<Config> {
    if (error_msg != nullptr)
      *error_msg = std::move(msg);
    return std::nullopt;
  };

  c.ple_layer = FindPleLayer(file, c.num_layers);
  if (c.ple_layer >= 0) {
    const std::string pe = file.Names().layers + std::to_string(c.ple_layer) +
                           ".ple.ple_embedding.";
    c.ple_ngram_size = u32("ngram_size");
    c.ple_heads_per_ngram = u32("heads_per_ngram");
    c.ple_conv_kernel = u32("ple_conv_kernel_size");
    c.ple_eos_token = u32("eos_token_id");
    c.ple_head_dim = kNgramRowDim;
    c.ple_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;

    const auto mult = ReadI64Values(file, file.Find(pe + "layer_multipliers"));
    const auto offs = ReadI64Values(file, file.Find(pe + "ngram_heads_offsets"));
    const auto voc =
        ReadI64Values(file, file.Find(pe + "ngram_heads_vocab_sizes"));
    if (!mult || !offs || !voc || mult->size() != c.ple_ngram_size ||
        offs->size() != c.ple_heads || voc->size() != c.ple_heads)
      return fail("FITQ PLE hash tables missing or mismatched");
    std::copy_n(mult->begin(), c.ple_ngram_size, c.ple_multipliers.begin());
    for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
      c.ple_head_offsets[h] = static_cast<std::uint32_t>((*offs)[h]);
      c.ple_head_vocab[h] = static_cast<std::uint32_t>((*voc)[h]);
      c.ple_rows = std::max(c.ple_rows, (*offs)[h] + (*voc)[h]);
    }
  }
  return Config::Validated(c, true, error_msg);
}

std::optional<ModelWeights> BindTrunk(const FitqFile& file, HostTensors& host,
                                      FitqNgramRef* ngram_out,
                                      std::string* error_msg) {
  auto config = ConfigFromFitq(file, error_msg);
  if (!config)
    return std::nullopt;
  ModelWeights w;
  w.config = *config;
  const Config& c = w.config;
  AbliterateVectors abliterate;
  if (!LoadAbliterateIfSet(c.num_layers, c.hidden_size, &abliterate, error_msg))
    return std::nullopt;
  LmHeadLora lm_lora;
  if (!LoadLmHeadLoraIfSet(c.hidden_size, c.vocab_size, &lm_lora, error_msg))
    return std::nullopt;
  Binder b{file, host, error_msg, abliterate.enabled ? &abliterate : nullptr};

  // Derive language-model trunk prefix from meta.names.layers (strip "layers.").
  std::string trunk = file.Names().layers;
  if (trunk.size() >= 7 && trunk.substr(trunk.size() - 7) == "layers.")
    trunk.resize(trunk.size() - 7);

  w.token_embd = b.Int8RowAsQ8(file.Names().embedding);
  const FitqAddLowRank lora_view = lm_lora.View();
  w.output = b.DenseAsQ8(file.Names().head, {}, 0U, {}, 0U, nullptr, 0.0F,
                         lm_lora.enabled ? &lora_view : nullptr);
  w.hc_head = b.Mixer(trunk + "hyper_connection_mixer", false);

  w.layers.resize(c.num_layers);
  for (std::uint32_t i = 0; i < c.num_layers && b.ok; ++i) {
    LayerWeights& l = w.layers[i];
    const std::string p = file.Names().layers + std::to_string(i) + ".";
    l.linear = c.IsLinearLayer(i);
    l.hc_attn = b.Mixer(p + "attn_hyper_connection", true);
    l.hc_ffn = b.Mixer(p + "mlp_hyper_connection", true);
    if (l.linear)
      b.DeltaNet(p + "linear_attn.", c, i, l);
    else
      b.Attention(p + "self_attn.", c, i, l);
    if (c.IsPleLayer(i))
      b.Ple(p + "ple.", l);
    b.Moe(p, c, l);
  }

  if (c.ple_layer >= 0 && b.ok && ngram_out != nullptr) {
    FitqNgramRef ng;
    ng.row_dim = c.ple_head_dim;
    const std::string base = file.Names().layers + std::to_string(c.ple_layer) +
                             ".ple.ple_embedding.ngram_embedding.";
    ng.shard_starts.push_back(0);
    for (std::uint32_t s = 0;; ++s) {
      const FitqRecord* rec =
          file.Find(base + "shard_" + std::to_string(s) + ".weight");
      if (rec == nullptr)
        break;
      if (rec->kind != FitqKind::kInt8Row || rec->shape.size() != 2 ||
          rec->shape[1] != c.ple_head_dim) {
        b.Fail("unsupported FITQ n-gram shard format: " + rec->name);
        break;
      }
      FitqNgramShard sh;
      sh.scale_offset = rec->scale.offset;
      sh.u8_offset = rec->u8.offset;
      sh.rows = static_cast<std::uint32_t>(rec->shape[0]);
      ng.total_rows += sh.rows;
      ng.shards.push_back(sh);
      ng.shard_starts.push_back(ng.total_rows);
    }
    if (b.ok && ng.total_rows < c.ple_rows) {
      b.Fail("FITQ n-gram shards have fewer rows than PLE head range");
    } else if (b.ok) {
      *ngram_out = std::move(ng);
    }
  }

  if (!b.ok)
    return std::nullopt;
  return w;
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
