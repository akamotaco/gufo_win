#include "gemma4/experts.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "fitq/format.hpp"
#include "hip/half_gemm.hpp"

namespace gufo::ext::gemma4_fitq {
namespace {

constexpr std::size_t kTailMargin = 4096;
constexpr std::size_t kScratchAlign = 4096;

std::size_t AlignUp(std::size_t v) noexcept {
  return (v + kScratchAlign - 1) / kScratchAlign * kScratchAlign;
}

bool Fail(std::string* error, std::string msg) {
  if (error != nullptr)
    *error = std::move(msg);
  return false;
}

struct ExpertPartRef {
  FitqCode code{FitqCode::kUnknown};
  double unit{0.0};
  std::uint64_t streams_offset{0};
  std::uint64_t streams_bytes{0};
  std::uint64_t s_row_offset{0};
  std::uint64_t out_signs_offset{0};
  std::uint64_t sign_in_offset{0};
};

struct StackSpec {
  std::string label;
  std::uint32_t N{0};
  std::uint32_t K{0};
  std::uint32_t rot_in{1};
  std::uint32_t rot_out{1};
  bool shared_sign_in{false};
  bool fused_gate_up{false};
  std::uint64_t shared_sign_in_offset{0};
  std::vector<ExpertPartRef> parts;
};

bool CollectStackSpec(const FitqFile& file, std::uint32_t layer,
                      const std::string& suffix, std::uint32_t num_experts,
                      std::uint32_t expected_N, std::uint32_t expected_K,
                      bool fused_gate_up, StackSpec* out, std::string* error) {
  const std::string base = file.Names().layers + std::to_string(layer) + "." +
                           file.Names().experts + ".";
  out->label = "layer " + std::to_string(layer) + " " + suffix;
  out->N = expected_N;
  out->K = expected_K;
  out->fused_gate_up = fused_gate_up;
  out->parts.resize(num_experts);

  std::string first_sign_name;
  bool all_same_sign = true;

  for (std::uint32_t e = 0; e < num_experts; ++e) {
    const std::string name = base + std::to_string(e) + "." + suffix;
    const FitqRecord* rec = file.Find(name);
    if (rec == nullptr || rec->kind != FitqKind::kPacked)
      return Fail(error, "missing or non-packed FITQ expert tensor: " + name);
    if (rec->shape.size() != 2 || rec->shape[0] != expected_N ||
        rec->shape[1] != expected_K) {
      return Fail(error, "unexpected shape for FITQ expert tensor: " + name);
    }
    const FitqCodeInfo* ci = CodeInfo(rec->code);
    if (ci == nullptr)
      return Fail(error, "unsupported FITQ code in " + name);
    if (e == 0) {
      out->rot_in = rec->rot_in;
      out->rot_out = rec->rot_out;
      first_sign_name = rec->sign_in;
    } else {
      if (rec->rot_in != out->rot_in || rec->rot_out != out->rot_out)
        return Fail(error, "mismatched rotation block in " + name);
      if (rec->sign_in != first_sign_name)
        all_same_sign = false;
    }
    const std::uint64_t expected_streams =
        static_cast<std::uint64_t>(expected_N / 16U) * (expected_K / 16U) *
        static_cast<std::uint64_t>(ci->W) * 4ULL;
    if (rec->streams.nbytes != expected_streams ||
        rec->s_row.nbytes != static_cast<std::uint64_t>(expected_N) * 2ULL) {
      return Fail(error, "corrupt part byte lengths in " + name);
    }
    ExpertPartRef& p = out->parts[e];
    p.code = rec->code;
    p.unit = rec->unit;
    p.streams_offset = rec->streams.offset;
    p.streams_bytes = rec->streams.nbytes;
    p.s_row_offset = rec->s_row.offset;
    if (out->rot_out > 1U) {
      if (rec->out_signs.nbytes != SignWords(expected_N) * 4ULL)
        return Fail(error, "missing out_signs in " + name);
      p.out_signs_offset = rec->out_signs.offset;
    }
    if (out->rot_in > 1U) {
      const FitqRecord* sr = file.Find(rec->sign_in);
      if (sr == nullptr || sr->kind != FitqKind::kSigns ||
          sr->bits.nbytes != SignWords(expected_K) * 4ULL) {
        return Fail(error, "missing sign_in record '" + rec->sign_in +
                               "' for " + name);
      }
      p.sign_in_offset = sr->bits.offset;
    }
  }

  out->shared_sign_in = (out->rot_in > 1U) && all_same_sign;
  if (out->shared_sign_in)
    out->shared_sign_in_offset = out->parts[0].sign_in_offset;
  return true;
}

}  // namespace

FitqGemma4Experts::~FitqGemma4Experts() {
  if (prof_enabled_) {
    PrintProfile();
    for (auto& ev : ev_) {
      if (ev != nullptr)
        (void)hipEventDestroy(ev);
    }
  }
  if (pinned_tiles_ != nullptr)
    (void)hipHostFree(pinned_tiles_);
  if (pinned_counts_ != nullptr)
    (void)hipHostFree(pinned_counts_);
  if (scratch_dev_ != nullptr)
    (void)hipFree(scratch_dev_);
  for (void* p : allocations_) {
    if (p != nullptr)
      (void)hipFree(p);
  }
}

std::shared_ptr<FitqGemma4Experts> FitqGemma4Experts::Create(
    const FitqFile& file, const models::gemma4::Config& config,
    std::uint32_t max_rows, std::string* error,
    const std::vector<float>* moe_ablate_lam,
    const std::vector<float>* moe_ablate_vec) {
  auto out = std::shared_ptr<FitqGemma4Experts>(new FitqGemma4Experts());
  out->num_experts_ = config.num_experts;
  out->experts_used_ = config.experts_used;
  out->hidden_size_ = config.hidden_size;
  if (const char* env = std::getenv("GUFO_FITQ_PROFILE");
      env != nullptr && env[0] != '\0' && env[0] != '0') {
    out->prof_enabled_ = true;
    for (auto& ev : out->ev_)
      (void)hipEventCreate(&ev);
  }

  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t L = config.num_layers;
  const std::uint32_t E = config.num_experts;
  const std::uint32_t H = config.hidden_size;
  const std::uint32_t I = config.expert_ffn_size;

  std::vector<StackSpec> gate_specs(L);
  std::vector<StackSpec> down_specs(L);
  std::uint64_t est_bytes = 0;

  for (std::uint32_t l = 0; l < L; ++l) {
    if (!CollectStackSpec(file, l, "gate_up", E, 2U * I, H, true,
                          &gate_specs[l], error) ||
        !CollectStackSpec(file, l, "down", E, H, I, false, &down_specs[l],
                          error)) {
      return nullptr;
    }
    for (const auto& p : gate_specs[l].parts)
      est_bytes += p.streams_bytes;
    for (const auto& p : down_specs[l].parts)
      est_bytes += p.streams_bytes;
    est_bytes += std::uint64_t{E} * (2U * I + H) * 2ULL + 1024ULL * 1024ULL;
  }

  const hip::WeightAllocator allocator(est_bytes);
  auto stager = hip::WeightUpload::Create(file.Regions(), error);
  if (!stager)
    return nullptr;

  auto alloc_dev = [&](void** ptr, std::size_t bytes,
                       const std::string& what) -> bool {
    if (allocator.Allocate(ptr, bytes) != hipSuccess) {
      Fail(error, "device allocation failed for FITQ " + what + " (" +
                      std::to_string(bytes) + " bytes)");
      return false;
    }
    out->allocations_.push_back(*ptr);
    out->resident_bytes_ += bytes;
    return true;
  };

  auto upload_stack = [&](const StackSpec& spec, StackEntry* dst) -> bool {
    std::size_t total_stream_bytes = 0;
    std::vector<rocm::FitqExpertDesc> descs(E);
    dst->host_codes.resize(E);
    for (std::uint32_t e = 0; e < E; ++e) {
      const auto& p = spec.parts[e];
      const FitqCodeInfo* ci = CodeInfo(p.code);
      descs[e].stream_word_offset = total_stream_bytes / 4ULL;
      descs[e].unit = static_cast<float>(p.unit);
      descs[e].c_shift = ci->CentreS8();
      descs[e].code = static_cast<std::uint8_t>(p.code);
      descs[e].xor80 = ci->xor80 ? 1U : 0U;
      descs[e].W = static_cast<std::uint16_t>(ci->W);
      dst->host_codes[e] = descs[e].code;
      total_stream_bytes += static_cast<std::size_t>(p.streams_bytes);
    }

    const std::size_t s_row_each = static_cast<std::size_t>(spec.N) * 2U;
    const std::size_t s_row_bytes = E * s_row_each;
    const std::size_t out_signs_each =
        spec.rot_out > 1U ? SignWords(spec.N) * 4U : 0U;
    const std::size_t out_signs_bytes = E * out_signs_each;
    const std::size_t sign_in_each =
        spec.rot_in > 1U ? SignWords(spec.K) * 4U : 0U;
    const std::size_t sign_in_bytes =
        (spec.shared_sign_in ? 1U : E) * sign_in_each;
    const std::size_t desc_bytes = E * sizeof(rocm::FitqExpertDesc);

    void* d_streams = nullptr;
    void* d_srow = nullptr;
    void* d_out_signs = nullptr;
    void* d_sign_in = nullptr;
    void* d_descs = nullptr;

    if (!alloc_dev(&d_streams, total_stream_bytes + kTailMargin,
                   spec.label + " streams") ||
        !alloc_dev(&d_srow, s_row_bytes + kTailMargin, spec.label + " s_row") ||
        (out_signs_bytes > 0 &&
         !alloc_dev(&d_out_signs, out_signs_bytes + kTailMargin,
                    spec.label + " out_signs")) ||
        (sign_in_bytes > 0 &&
         !alloc_dev(&d_sign_in, sign_in_bytes + kTailMargin,
                    spec.label + " sign_in")) ||
        !alloc_dev(&d_descs, desc_bytes + 64, spec.label + " descs")) {
      return false;
    }

    // Read in ascending file offset order for sequential I/O.
    std::vector<std::uint32_t> order(E);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      return spec.parts[a].streams_offset < spec.parts[b].streams_offset;
    });

    auto* streams_dst = static_cast<std::uint8_t*>(d_streams);
    for (std::uint32_t e : order) {
      const auto& p = spec.parts[e];
      const std::size_t dst_off =
          static_cast<std::size_t>(descs[e].stream_word_offset) * 4U;
      if (!stager->Copy(0, p.streams_offset,
                        static_cast<std::size_t>(p.streams_bytes),
                        streams_dst + dst_off, error)) {
        return false;
      }
    }

    std::vector<std::uint8_t> srow_host(s_row_bytes);
    std::vector<std::uint8_t> os_host(out_signs_bytes);
    std::vector<std::uint8_t> si_host(sign_in_bytes);
    if (sign_in_bytes > 0 && spec.shared_sign_in) {
      if (!file.ReadBytes(spec.shared_sign_in_offset, sign_in_each,
                          si_host.data(), error))
        return false;
    }
    for (std::uint32_t e : order) {
      const auto& p = spec.parts[e];
      if (!file.ReadBytes(p.s_row_offset, s_row_each,
                          srow_host.data() + static_cast<std::size_t>(e) * s_row_each,
                          error))
        return false;
      if (out_signs_each > 0 &&
          !file.ReadBytes(
              p.out_signs_offset, out_signs_each,
              os_host.data() + static_cast<std::size_t>(e) * out_signs_each,
              error))
        return false;
      if (sign_in_each > 0 && !spec.shared_sign_in &&
          !file.ReadBytes(
              p.sign_in_offset, sign_in_each,
              si_host.data() + static_cast<std::size_t>(e) * sign_in_each,
              error))
        return false;
    }

    if (hipMemcpy(d_srow, srow_host.data(), s_row_bytes,
                  hipMemcpyHostToDevice) != hipSuccess ||
        (out_signs_bytes > 0 &&
         hipMemcpy(d_out_signs, os_host.data(), out_signs_bytes,
                   hipMemcpyHostToDevice) != hipSuccess) ||
        (sign_in_bytes > 0 &&
         hipMemcpy(d_sign_in, si_host.data(), sign_in_bytes,
                   hipMemcpyHostToDevice) != hipSuccess) ||
        hipMemcpy(d_descs, descs.data(), desc_bytes, hipMemcpyHostToDevice) !=
            hipSuccess) {
      return Fail(error, "hipMemcpy failed for FITQ metadata of " + spec.label);
    }

    auto& st = dst->stack;
    st.streams = static_cast<const std::uint32_t*>(d_streams);
    st.s_row = static_cast<const __half*>(d_srow);
    st.out_signs = static_cast<const std::uint32_t*>(d_out_signs);
    st.sign_in = static_cast<const std::uint32_t*>(d_sign_in);
    st.descs = static_cast<const rocm::FitqExpertDesc*>(d_descs);
    st.N = spec.N;
    st.K = spec.K;
    st.experts = E;
    st.rot_in = spec.rot_in;
    st.rot_out = spec.rot_out;
    st.shared_sign_in = spec.shared_sign_in;
    st.fused_gate_up = spec.fused_gate_up;
    return true;
  };

  out->layers_.resize(L);
  for (std::uint32_t l = 0; l < L; ++l) {
    if (!upload_stack(gate_specs[l], &out->layers_[l].gate_up) ||
        !upload_stack(down_specs[l], &out->layers_[l].down)) {
      return nullptr;
    }
  }
  if (!stager->Finish(error))
    return nullptr;

  // Allocate reusable scratch sized for `max_rows`.
  const std::uint32_t max_slots = max_rows * config.experts_used;
  const std::size_t act_i8_bytes = std::max<std::size_t>(
      static_cast<std::size_t>(max_rows) * H,
      static_cast<std::size_t>(max_slots) * I);
  const std::uint32_t max_tiles =
      2U * ((max_slots + rocm::kFitqPrefillTileRows - 1U) /
                rocm::kFitqPrefillTileRows +
            E + 16U);

  std::size_t at = 0;
  const auto take = [&](std::size_t bytes) {
    const std::size_t start = at;
    at = AlignUp(at + bytes);
    return start;
  };
  const std::size_t off_act_i8 = take(act_i8_bytes + 4096);
  const std::size_t off_act_scale =
      take(static_cast<std::size_t>(max_slots) * sizeof(float));
  const std::size_t off_act_sum =
      take(static_cast<std::size_t>(max_slots) * sizeof(std::int32_t));
  const std::size_t off_tiles =
      take(static_cast<std::size_t>(max_tiles) * sizeof(std::int32_t));
  const std::size_t off_dec_groups =
      take(static_cast<std::size_t>(max_slots) * sizeof(std::uint64_t));
  const std::size_t off_dec_num = take(64);
  const std::size_t scratch_total = at;

  if (hip::AllocateDevice(&out->scratch_dev_, scratch_total) != hipSuccess) {
    Fail(error, "device allocation failed for FITQ expert scratch");
    return nullptr;
  }
  out->resident_bytes_ += scratch_total;
  auto* base = static_cast<std::uint8_t*>(out->scratch_dev_);
  out->scratch_.act_i8 = reinterpret_cast<std::int8_t*>(base + off_act_i8);
  out->scratch_.act_scale = reinterpret_cast<float*>(base + off_act_scale);
  out->scratch_.act_sum = reinterpret_cast<std::int32_t*>(base + off_act_sum);
  out->scratch_.decode_groups =
      reinterpret_cast<std::uint64_t*>(base + off_dec_groups);
  out->scratch_.decode_num_groups =
      reinterpret_cast<std::uint32_t*>(base + off_dec_num);
  out->scratch_.act_i8_bytes = act_i8_bytes;
  out->scratch_.max_act_rows = max_slots;
  out->dev_tiles_ = reinterpret_cast<std::int32_t*>(base + off_tiles);
  out->max_tiles_ = max_tiles;

  if (hipHostMalloc(&out->pinned_tiles_, max_tiles * sizeof(std::int32_t)) !=
          hipSuccess ||
      hipHostMalloc(&out->pinned_counts_, E * sizeof(std::uint32_t)) !=
          hipSuccess) {
    Fail(error, "pinned host staging allocation failed for FITQ experts");
    return nullptr;
  }

  if (moe_ablate_lam != nullptr && moe_ablate_vec != nullptr &&
      moe_ablate_lam->size() == L &&
      moe_ablate_vec->size() == static_cast<std::size_t>(L) * H) {
    bool any_nonzero = false;
    for (float lam : *moe_ablate_lam) {
      if (lam != 0.0F) {
        any_nonzero = true;
        break;
      }
    }
    if (any_nonzero) {
      const std::size_t vec_bytes =
          static_cast<std::size_t>(L) * H * sizeof(float);
      void* dev_vec = nullptr;
      if (hipMalloc(&dev_vec, vec_bytes) != hipSuccess ||
          hipMemcpy(dev_vec, moe_ablate_vec->data(), vec_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
        if (dev_vec != nullptr)
          (void)hipFree(dev_vec);
        Fail(error, "failed uploading MoE abliteration vectors to GPU");
        return nullptr;
      }
      out->allocations_.push_back(dev_vec);
      out->moe_ablate_vec_dev_ = static_cast<float*>(dev_vec);
      out->moe_ablate_lam_ = *moe_ablate_lam;
      out->resident_bytes_ += vec_bytes;
    }
  }

  if (out->prof_enabled_) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::fprintf(stderr,
                 "[FITQ-LOAD] Uploaded %u layers x %u experts (%.2f GiB) in %.1f ms\n",
                 L, E, static_cast<double>(out->resident_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 ms);
  }
  return out;
}

void FitqGemma4Experts::Decode(std::uint32_t layer, const float* x_f32,
                               const std::int32_t* ids,
                               std::int32_t* rows_token,
                               std::int32_t* rows_slot, float* act_f32,
                               float* out_f32, std::uint32_t n_tokens,
                               std::uint32_t used, hipStream_t stream) {
  const LayerEntry& L = layers_[layer];
  if (prof_enabled_)
    (void)hipEventRecord(ev_[0], stream);

  const bool use_grouped =
      n_tokens >= 3U && num_experts_ <= 512U && rows_token != nullptr &&
      rows_slot != nullptr;
  const std::uint32_t max_group =
      (L.gate_up.stack.K <= 2816U && L.down.stack.K <= 2816U) ? 8U : 4U;

  if (use_grouped) {
    if (!rocm::FitqBuildDecodeGroupsDirect(ids, n_tokens * used, used,
                                           num_experts_, max_group, rows_token,
                                           rows_slot, scratch_, stream)) {
      throw std::runtime_error("FITQ direct decode group build failed");
    }
  }
  if (prof_enabled_)
    (void)hipEventRecord(ev_[1], stream);

  if (use_grouped) {
    if (!rocm::FitqMoeGateUpGeGluDecodeGrouped(
            L.gate_up.stack, x_f32, rows_token, rows_slot, act_f32, n_tokens,
            used, scratch_, stream, prof_enabled_ ? ev_[2] : nullptr,
            max_group)) {
      throw std::runtime_error("FITQ grouped decode gate_up failed");
    }
  } else {
    if (!rocm::FitqMoeGateUpGeGluDecode(L.gate_up.stack, x_f32, ids, act_f32,
                                        n_tokens, used, scratch_, stream,
                                        nullptr,
                                        prof_enabled_ ? ev_[2] : nullptr)) {
      throw std::runtime_error("FITQ decode gate_up failed");
    }
  }
  if (prof_enabled_)
    (void)hipEventRecord(ev_[3], stream);

  if (use_grouped) {
    if (!rocm::FitqMoeDownDecodeGrouped(L.down.stack, act_f32, ids, rows_slot,
                                        out_f32, n_tokens, used, scratch_,
                                        stream, prof_enabled_ ? ev_[4] : nullptr,
                                        max_group)) {
      throw std::runtime_error("FITQ grouped decode down failed");
    }
  } else {
    if (!rocm::FitqMoeDownDecode(L.down.stack, act_f32, ids, out_f32, n_tokens,
                                 used, scratch_, stream,
                                 prof_enabled_ ? ev_[4] : nullptr)) {
      throw std::runtime_error("FITQ decode down failed");
    }
  }
  if (moe_ablate_vec_dev_ != nullptr && layer < moe_ablate_lam_.size() &&
      moe_ablate_lam_[layer] != 0.0F) {
    if (!rocm::FitqHouseholderRowsF32(
            out_f32, n_tokens * used, hidden_size_,
            moe_ablate_vec_dev_ + static_cast<std::size_t>(layer) * hidden_size_,
            moe_ablate_lam_[layer], stream)) {
      throw std::runtime_error("FITQ decode MoE abliteration kernel failed");
    }
  }
  if (prof_enabled_) {
    (void)hipEventRecord(ev_[5], stream);
    (void)hipEventSynchronize(ev_[5]);
    AccumulateProfile(dec_prof_, n_tokens, 0U);
  }
}

void FitqGemma4Experts::Prefill(
    std::uint32_t layer, const void* x_half, const std::int32_t* ids,
    const std::uint32_t* counts, std::int32_t* bounds, std::int32_t* cursors,
    std::int32_t* rows_token, std::int32_t* rows_slot, void* act_half,
    float* out_f32, std::uint32_t n_tokens, std::uint32_t used,
    hipStream_t stream) {
  const LayerEntry& L = layers_[layer];
  if (prof_enabled_)
    (void)hipEventRecord(ev_[0], stream);

  if (hipMemcpyAsync(pinned_counts_, counts,
                     num_experts_ * sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    throw std::runtime_error("FITQ prefill counts D2H sync failed");
  }

  auto build_buckets = [&](const std::vector<std::uint8_t>& codes,
                           std::uint32_t base_off,
                           rocm::FitqCodeBuckets* buckets,
                           std::uint32_t* out_total) -> bool {
    std::uint32_t cnt_per_code[7]{};
    std::uint32_t total = 0;
    for (std::uint32_t e = 0; e < num_experts_; ++e) {
      const std::uint32_t cnt = pinned_counts_[e];
      if (cnt == 0U)
        continue;
      const std::uint32_t nt =
          (cnt + rocm::kFitqPrefillTileRows - 1U) / rocm::kFitqPrefillTileRows;
      const std::uint8_t c = (e < codes.size() && codes[e] < 7U) ? codes[e] : 4U;
      cnt_per_code[c] += nt;
      total += nt;
    }
    if (base_off + total > max_tiles_)
      return false;
    std::uint32_t cursor[7]{};
    std::uint32_t acc = 0;
    for (int c = 0; c < 7; ++c) {
      buckets->offset[c] = acc;
      buckets->count[c] = cnt_per_code[c];
      cursor[c] = base_off + acc;
      acc += cnt_per_code[c];
    }
    for (std::uint32_t e = 0; e < num_experts_; ++e) {
      const std::uint32_t cnt = pinned_counts_[e];
      if (cnt == 0U)
        continue;
      const std::uint8_t c = (e < codes.size() && codes[e] < 7U) ? codes[e] : 4U;
      for (std::uint32_t j = 0; j * rocm::kFitqPrefillTileRows < cnt; ++j)
        pinned_tiles_[cursor[c]++] = static_cast<std::int32_t>(e | (j << 16));
    }
    *out_total = total;
    return true;
  };

  rocm::FitqCodeBuckets gate_buckets{};
  rocm::FitqCodeBuckets down_buckets{};
  std::uint32_t n_tiles = 0;
  std::uint32_t upload_tiles = 0;
  std::uint32_t down_tile_off = 0;
  if (!build_buckets(L.gate_up.host_codes, 0U, &gate_buckets, &n_tiles))
    throw std::runtime_error("FITQ prefill gate tile map overflow");
  upload_tiles = n_tiles;
  if (L.down.host_codes == L.gate_up.host_codes) {
    down_buckets = gate_buckets;
    down_tile_off = 0U;
  } else {
    std::uint32_t n_down = 0;
    if (!build_buckets(L.down.host_codes, n_tiles, &down_buckets, &n_down))
      throw std::runtime_error("FITQ prefill down tile map overflow");
    down_tile_off = n_tiles;
    upload_tiles = n_tiles + n_down;
  }

  if (upload_tiles > 0 &&
      hipMemcpyAsync(dev_tiles_, pinned_tiles_,
                     static_cast<std::size_t>(upload_tiles) * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    throw std::runtime_error("FITQ prefill tile map upload failed");
  }

  models::gemma4::rocm::RoutedCompact(ids, counts, bounds, cursors, rows_token,
                                      rows_slot, n_tokens, used, num_experts_,
                                      stream);
  if (prof_enabled_)
    (void)hipEventRecord(ev_[1], stream);

  auto* gate_f16 = static_cast<__half*>(act_half);
  if (!rocm::FitqMoeGateUpGeGluPrefill(
          L.gate_up.stack, static_cast<const __half*>(x_half), dev_tiles_,
          n_tiles, bounds, rows_token, rows_slot, nullptr, n_tokens, scratch_,
          stream, prof_enabled_ ? ev_[2] : nullptr, gate_f16, &gate_buckets)) {
    throw std::runtime_error("FITQ prefill gate_up failed");
  }
  if (prof_enabled_)
    (void)hipEventRecord(ev_[3], stream);

  const std::uint32_t slots = n_tokens * used;
  if (!rocm::FitqMoeDownPrefillHalf(
          L.down.stack, gate_f16, ids, dev_tiles_ + down_tile_off, n_tiles,
          bounds, rows_slot, out_f32, nullptr, slots, scratch_, stream,
          prof_enabled_ ? ev_[4] : nullptr, &down_buckets)) {
    throw std::runtime_error("FITQ prefill down failed");
  }
  if (moe_ablate_vec_dev_ != nullptr && layer < moe_ablate_lam_.size() &&
      moe_ablate_lam_[layer] != 0.0F) {
    if (!rocm::FitqHouseholderRowsF32(
            out_f32, slots, hidden_size_,
            moe_ablate_vec_dev_ + static_cast<std::size_t>(layer) * hidden_size_,
            moe_ablate_lam_[layer], stream)) {
      throw std::runtime_error("FITQ prefill MoE abliteration kernel failed");
    }
  }
  if (prof_enabled_) {
    (void)hipEventRecord(ev_[5], stream);
    (void)hipEventSynchronize(ev_[5]);
    AccumulateProfile(pre_prof_, n_tokens, n_tiles);
  }
}

void FitqGemma4Experts::AccumulateProfile(ProfBucket& b, std::uint32_t n_tokens,
                                          std::uint32_t n_tiles) {
  auto dt = [](hipEvent_t a, hipEvent_t c) {
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, a, c);
    return static_cast<double>(ms);
  };
  b.calls += 1;
  b.tokens += n_tokens;
  b.tiles += n_tiles;
  b.prep_ms += dt(ev_[0], ev_[1]);
  b.rot_g_ms += dt(ev_[1], ev_[2]);
  b.gate_up_ms += dt(ev_[2], ev_[3]);
  b.rot_d_ms += dt(ev_[3], ev_[4]);
  b.down_ms += dt(ev_[4], ev_[5]);
}

void FitqGemma4Experts::PrintProfile() const {
  const double n_layers = static_cast<double>(layers_.size());
  auto dump = [&](const char* label, const ProfBucket& b) {
    if (b.calls == 0)
      return;
    const double s = n_layers / static_cast<double>(b.calls);
    const double tot =
        b.prep_ms + b.rot_g_ms + b.gate_up_ms + b.rot_d_ms + b.down_ms;
    std::fprintf(
        stderr,
        "\n[GEMMA4-FITQ-PROF %s] calls=%llu avg_tok=%.1f avg_tiles=%.1f (%.0f layers):\n"
        "  prep (groups / counts+compact) : %7.2f ms (%5.1f%%)\n"
        "  rot_quant gate_up              : %7.2f ms (%5.1f%%)\n"
        "  FITQ gate_up+GeGLU             : %7.2f ms (%5.1f%%)\n"
        "  rot_quant down                 : %7.2f ms (%5.1f%%)\n"
        "  FITQ down                      : %7.2f ms (%5.1f%%)\n"
        "  --- MoE subtotal               : %7.2f ms\n",
        label, static_cast<unsigned long long>(b.calls),
        static_cast<double>(b.tokens) / b.calls,
        static_cast<double>(b.tiles) / b.calls, n_layers, b.prep_ms * s,
        100.0 * b.prep_ms / tot, b.rot_g_ms * s, 100.0 * b.rot_g_ms / tot,
        b.gate_up_ms * s, 100.0 * b.gate_up_ms / tot, b.rot_d_ms * s,
        100.0 * b.rot_d_ms / tot, b.down_ms * s, 100.0 * b.down_ms / tot,
        tot * s);
  };
  dump("PREFILL", pre_prof_);
  dump("DECODE", dec_prof_);
}

}  // namespace gufo::ext::gemma4_fitq
