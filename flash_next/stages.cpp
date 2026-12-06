#include "flash_next/stages.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>

#include "exl3/rocm/exl3.hpp"
#include "flash_next/device_format.hpp"

namespace gufo::ext::qwen38_flash_next_exl3 {
namespace {

namespace fn = ::gufo::ext::qwen::flash_next;
using fn::LinearInput;
using fn::LinearJob;
using fn::MoeRouting;
using fn::Phase;
using fn::StageContext;
using fn::Tensor;
using fn::TensorId;
using rocm::Exl3Weights;

constexpr std::size_t kAlign = 4096;

std::size_t AlignUp(std::size_t v) {
  return (v + kAlign - 1) / kAlign * kAlign;
}

bool Fail(const StageContext& ctx, const char* message) {
  if (ctx.error != nullptr)
    *ctx.error = message;
  return false;
}

/// Bytes of a layer's Q8_0 prompt expansion, as Exl3Stages::Expand lays it
/// out; 0 when the layer has no EXL3 dense projection, SIZE_MAX when its
/// projections cannot be stacked.
class Expansion {
public:
  Expansion(std::uint8_t* base, hipStream_t stream)
      : base_(base), stream_(stream) {}

  /// The parts stacked by rows into one Q8_0 matrix; each matrix starts
  /// aligned past the previous one's read tail.
  Tensor Stack(std::initializer_list<Tensor> parts) {
    if (!ok_)
      return {};
    std::uint32_t cols = parts.begin()->cols();
    std::uint32_t rows = 0;
    std::uint8_t* start = base_ != nullptr ? base_ + offset_ : nullptr;
    for (const Tensor& t : parts) {
      if (!IsExl3(t) || t.cols() != cols || t.experts() != 1) {
        ok_ = false;
        return {};
      }
      const Exl3Weights w = WeightsOf(t);
      if (base_ != nullptr &&
          !rocm::Exl3DequantizeQ8(w, 0, base_ + offset_, stream_)) {
        ok_ = false;
        return {};
      }
      offset_ += rocm::Exl3Q8Bytes(w);
      rows += t.rows();
    }
    offset_ = (offset_ + 4096 + 255) / 256 * 256;
    return Tensor(start, core::GgmlType::kQ8_0, cols, rows);
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return ok_ ? offset_ : SIZE_MAX;
  }

private:
  std::uint8_t* base_;
  hipStream_t stream_;
  std::size_t offset_{0};
  bool ok_{true};
};

/// The layer in the official GGUF layout: stacked Q8_0 projections of one
/// input and Q8_0 outputs, so prompt passes take its fused projections.
/// With `edit`, the expansion is written (on `stream`) and set on it.
std::size_t ExpandLayer(const fn::Layer& l, std::uint8_t* base,
                        hipStream_t stream, fn::LayerEdit* edit) {
  if (!(IsExl3(l.tensor(TensorId::kSsmQkv)) ||
        IsExl3(l.tensor(TensorId::kAttnQ))))
    return 0;
  Expansion x(base, stream);
  const auto set = [&](TensorId id, const Tensor& t) {
    if (edit != nullptr)
      edit->Set(id, t);
  };
  const auto one = [&](TensorId id) { set(id, x.Stack({l.tensor(id)})); };
  if (l.linear()) {
    set(TensorId::kSsmIn,
        x.Stack({l.tensor(TensorId::kSsmQkv), l.tensor(TensorId::kSsmGate)}));
    set(TensorId::kSsmQkv, {});
    set(TensorId::kSsmGate, {});
    one(TensorId::kSsmOut);
  } else {
    set(TensorId::kAttnQkv,
        x.Stack({l.tensor(TensorId::kAttnQ), l.tensor(TensorId::kAttnK),
                 l.tensor(TensorId::kAttnV)}));
    set(TensorId::kAttnQ, {});
    set(TensorId::kAttnK, {});
    set(TensorId::kAttnV, {});
    one(TensorId::kAttnOut);
    one(TensorId::kIndexerQ);
    one(TensorId::kIndexerK);
  }
  one(TensorId::kShexpGate);
  one(TensorId::kShexpUp);
  one(TensorId::kShexpDown);
  return x.bytes();
}

std::size_t MaxIn(const fn::Limits& limits) {
  std::size_t max_in = 0;
  const auto see = [&](const Tensor& t) {
    if (IsExl3(t))
      max_in = std::max<std::size_t>(max_in, t.cols());
  };
  const auto layer = [&](const fn::Layer& l) {
    if (!l.valid())
      return;
    for (auto id = static_cast<std::uint8_t>(TensorId::kSsmIn);
         id <= static_cast<std::uint8_t>(TensorId::kNextnFcHidden); ++id)
      see(l.tensor(static_cast<TensorId>(id)));
  };
  for (const fn::Layer& l : limits.layers)
    layer(l);
  layer(limits.mtp);
  see(limits.output);
  return max_in;
}

class Exl3Stages final : public fn::Stages {
public:
  [[nodiscard]] std::uint32_t Hooks() const override {
    return fn::kPromptLayers;
  }

  [[nodiscard]] std::size_t ScratchBytes(
      const fn::Limits& limits) const override {
    Layout layout;
    return Plan(limits, &layout) ? layout.total : 0;
  }

  bool Attach(const fn::Attachment& a, std::string* error) override {
    Layout layout;
    if (!Plan(a.limits, &layout)) {
      if (layout.total == SIZE_MAX && error != nullptr)
        *error = "EXL3 prompt layer expansion size";
      return layout.total != SIZE_MAX;
    }
    if (a.scratch == nullptr || a.scratch_bytes < layout.total) {
      if (error != nullptr)
        *error = "EXL3 stage scratch is missing";
      return false;
    }
    auto* base = static_cast<std::uint8_t*>(a.scratch);
    // The Q8_0 buffers' read tails and the split counters start zeroed.
    if (hipMemset(base, 0, layout.total) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
      if (error != nullptr)
        *error = "EXL3 stage scratch initialization failed";
      return false;
    }
    scratch_ = {
        reinterpret_cast<__half*>(base + layout.xh),     layout.xh_elems,
        reinterpret_cast<float*>(base + layout.partial), kPartialElems,
        reinterpret_cast<unsigned*>(base + layout.done), kDoneElems};
    q8_ = base + layout.q8;
    layers_q8_ = base + layout.layers;
    layer_offset_ = std::move(layout.layer_offset);
    layer_ready_.assign(a.limits.layers.size(), 0);
    layers_ = a.limits.layers;
    hidden_ = a.limits.output.cols();
    vocab_ = a.limits.output.rows();
    abliterate_layers_ = static_cast<std::uint32_t>(a.limits.layers.size());
    if (layout.abliterate_bytes != 0) {
      abliterate_dev_ = reinterpret_cast<float*>(base + layout.abliterate);
      if (const char* path = std::getenv("GUFO_EXL3_ABLITERATE");
          path != nullptr && path[0] != '\0') {
        abliterate_path_ = path;
        if (!LoadAbliterateFile(a.stream, error))
          return false;
        abliterate_enabled_ = true;
      }
    }
    if (layout.lm_lora_a_bytes != 0) {
      lm_lora_a_ = reinterpret_cast<float*>(base + layout.lm_lora_a);
      lm_lora_b_ = reinterpret_cast<__half*>(base + layout.lm_lora_b);
      lm_lora_tmp_ = reinterpret_cast<float*>(base + layout.lm_lora_tmp);
      lm_lora_tmp_rows_ = layout.lm_lora_tmp_rows;
      if (const char* lp = std::getenv("GUFO_EXL3_LM_HEAD_LORA");
          lp != nullptr && lp[0] != '\0') {
        lm_lora_path_ = lp;
        if (!LoadLmHeadLoraFile(a.stream, error))
          return false;
        lm_lora_enabled_ = (lm_lora_strength_ != 0.0f);
      }
    }
    if (const char* probe = std::getenv("GUFO_EXL3_PROBE_OUT");
        probe != nullptr && probe[0] != '\0') {
      probe_path_ = probe;
      probe_enabled_ = true;
      if (const char* mn = std::getenv("GUFO_EXL3_PROBE_MIN_TOKENS");
          mn != nullptr && mn[0] != '\0') {
        const long v = std::strtol(mn, nullptr, 10);
        if (v > 0)
          probe_min_tokens_ = static_cast<std::uint32_t>(v);
      }
      probe_host_.resize(hidden_);
    }
    return true;
  }

  bool Attention(const StageContext& ctx, const fn::AttentionArgs& args,
                 const float* x, float* out) override {
    const std::uint32_t il = ctx.layer.index();
    if (il == 0)
      MaybeReloadAbliterate(ctx);
    if (!ctx.defaults.Attention(ctx, args, x, out))
      return false;
    if (probe_enabled_)
      MaybeProbeVec(ctx, 0, out);
    if (abliterate_enabled_ && il < abliterate_layers_) {
      if (!rocm::Exl3HouseholderF32(out, VecAttn(il), LamAttn(il), ctx.n_tokens,
                                    hidden_, ctx.stream))
        return Fail(ctx, "EXL3 attention ablation failed");
    }
    return true;
  }

  bool LinearAttention(const StageContext& ctx,
                       const fn::LinearAttentionArgs& args, const float* x,
                       float* out) override {
    const std::uint32_t il = ctx.layer.index();
    if (il == 0)
      MaybeReloadAbliterate(ctx);
    if (!ctx.defaults.LinearAttention(ctx, args, x, out))
      return false;
    if (probe_enabled_)
      MaybeProbeVec(ctx, 0, out);
    if (abliterate_enabled_ && il < abliterate_layers_) {
      if (!rocm::Exl3HouseholderF32(out, VecAttn(il), LamAttn(il), ctx.n_tokens,
                                    hidden_, ctx.stream))
        return Fail(ctx, "EXL3 linear-attention ablation failed");
    }
    return true;
  }

  bool Linear(const StageContext& ctx, const Tensor& w, const LinearInput& in,
              float* out) override {
    if (!IsExl3(w))
      return ctx.defaults.Linear(ctx, w, in, out);
    const Exl3Weights weights = WeightsOf(w);
    // Prompt passes take the matrix cores at every width, so their
    // arithmetic does not depend on how a prompt is chunked; decode and
    // verification keep the vector route. A dense matrix that fits the Q8_0
    // scratch is expanded per pass to its equivalent Q8_0 matrix and takes
    // the int8 route of Q8_0 weights; the output head and routed experts run
    // the trellis GEMM.
    const bool prompt = ctx.phase == Phase::kPrompt;
    const bool dense = in.ids == nullptr && in.slots == 1;
    if (prompt && dense && w.experts() == 1 &&
        rocm::Exl3Q8Bytes(weights) <= kQ8Bytes) {
      if (!rocm::Exl3DequantizeQ8(weights, 0, q8_, ctx.stream))
        return Fail(ctx, "EXL3 Q8_0 expansion failed");
      return ctx.defaults.Linear(
          ctx, Tensor(q8_, core::GgmlType::kQ8_0, w.cols(), w.rows()), in, out);
    }
    const bool ok =
        prompt && dense
            ? rocm::Exl3LinearGemm(weights, in.x, w.cols(), 1, nullptr, in.rows,
                                   out, w.rows(), in.rows, {}, scratch_,
                                   ctx.stream)
            : rocm::Exl3Linear(weights, in.x, w.cols(), in.slots, in.ids, out,
                               w.rows(), in.rows * in.slots, scratch_,
                               ctx.stream);
    if (!ok)
      return Fail(ctx, "EXL3 projection failed");
    if (lm_lora_enabled_ && dense && w.rows() == vocab_ &&
        w.cols() == hidden_) {
      if (!rocm::Exl3LmHeadLoraAdd(in.x, lm_lora_a_, lm_lora_b_, lm_lora_tmp_,
                                   out, in.rows, lm_lora_rank_, hidden_, vocab_,
                                   lm_lora_tmp_rows_, ctx.stream))
        return Fail(ctx, "EXL3 lm_head LoRA add failed");
    }
    return true;
  }

  bool LinearGroup(const StageContext& ctx, std::span<const LinearJob> jobs,
                   const LinearInput& in) override {
    if (in.ids != nullptr && jobs.size() == 2 && IsExl3(jobs[0].w) &&
        IsExl3(jobs[1].w)) {
      // Routed gate and up of every (token, slot) row in one launch.
      const Tensor& a = jobs[0].w;
      if (!rocm::Exl3LinearPair(WeightsOf(a), WeightsOf(jobs[1].w), in.x,
                                a.cols(), in.slots, in.ids, jobs[0].out,
                                jobs[1].out, a.rows(), in.rows * in.slots,
                                scratch_, ctx.stream))
        return Fail(ctx, "EXL3 expert pair projection failed");
      return true;
    }
    // Decode and verification (up to kExl3GemvRows rows): the linears of
    // one input in one launch.
    if (ctx.phase == Phase::kDecode && in.ids == nullptr && in.slots == 1 &&
        in.rows != 0 && in.rows <= rocm::kExl3GemvRows &&
        jobs.size() <= static_cast<std::size_t>(rocm::kExl3GroupJobs)) {
      rocm::Exl3Job group[rocm::kExl3GroupJobs];
      int n = 0;
      bool all = true;
      for (const LinearJob& job : jobs) {
        if (!IsExl3(job.w) || job.w.experts() != 1) {
          all = false;
          break;
        }
        group[n++] = {WeightsOf(job.w), in.x,    job.w.cols(), 1,
                      nullptr,          job.out, job.w.rows(), in.rows,
                      nullptr};
      }
      if (all && rocm::Exl3LinearGroup(group, n, scratch_, ctx.stream))
        return true;
    }
    for (const LinearJob& job : jobs) {
      if (!Linear(ctx, job.w, in, job.out))
        return false;
    }
    return true;
  }

  [[nodiscard]] bool MoeDefersEpilogue(const StageContext& ctx) override {
    // Prompt passes leave the routed experts' F16 rows to the combine.
    if (ctx.phase == Phase::kPrompt &&
        IsExl3(ctx.layer.tensor(TensorId::kFfnGateExps)))
      return true;
    return ctx.defaults.MoeDefersEpilogue(ctx);
  }

  bool MoeFfn(const StageContext& ctx, const MoeRouting& routing,
              const float* x, float* out) override {
    const fn::Layer& l = ctx.layer;
    if (!IsExl3(l.tensor(TensorId::kFfnGateExps)))
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    if (ctx.phase == Phase::kPrompt)
      return PromptMoe(ctx, routing, x, out);
    if ((!routing.last_only || abliterate_enabled_) &&
        DecodeMoe(ctx, routing, x, out))
      return true;
    return ctx.defaults.MoeFfn(ctx, routing, x, out);
  }

  bool PromptLayer(const StageContext& ctx, fn::LayerEdit& edit,
                   bool* use) override {
    *use = false;
    const std::uint32_t il = ctx.layer.index();
    if (ctx.phase != Phase::kPrompt || layers_q8_ == nullptr ||
        il >= layer_ready_.size() || layer_offset_[il + 1] == layer_offset_[il])
      return true;
    if (layer_ready_[il] == 0) {
      // A layer is expanded on its first prompt pass and kept: the weights
      // never change. The edit reads the uploaded layer.
      const std::size_t bytes = ExpandLayer(
          layers_[il], layers_q8_ + layer_offset_[il], ctx.stream, &edit);
      if (bytes != layer_offset_[il + 1] - layer_offset_[il])
        return Fail(ctx, "EXL3 prompt layer expansion failed");
      layer_ready_[il] = 1;
    }
    *use = true;
    return true;
  }

private:
  /// Transformed inputs and split-K partials of the EXL3 linears; larger
  /// calls run in row chunks that fit. Routed prompt experts transform
  /// their rows inside the GEMM and need none.
  static constexpr std::size_t kMinXhElems = std::size_t{16} << 20;
  static constexpr std::size_t kPartialElems = std::size_t{32} << 20;
  static constexpr std::size_t kDoneElems = std::size_t{1} << 16;
  /// The largest dense trunk projection (q|gate) in Q8_0; the quantized
  /// tier over-reads 4096 bytes past it.
  static constexpr std::size_t kQ8Bytes = std::size_t{48} << 20;

  struct Layout {
    std::size_t xh{0};
    std::size_t xh_elems{0};
    std::size_t partial{0};
    std::size_t done{0};
    std::size_t q8{0};
    std::size_t layers{0};
    std::vector<std::size_t> layer_offset;  ///< [layers + 1], from `layers`
    std::size_t abliterate{0};
    std::size_t abliterate_bytes{0};
    std::size_t lm_lora_a{0};
    std::size_t lm_lora_a_bytes{0};
    std::size_t lm_lora_b{0};
    std::size_t lm_lora_b_bytes{0};
    std::size_t lm_lora_tmp{0};
    std::uint32_t lm_lora_tmp_rows{0};
    std::size_t total{0};
  };

  /// False with total 0 when no tensor is EXL3, SIZE_MAX on failure.
  static bool Plan(const fn::Limits& limits, Layout* out) {
    const std::size_t max_in = MaxIn(limits);
    if (max_in == 0)
      return false;
    Layout& p = *out;
    p.xh_elems = std::max(kMinXhElems, std::size_t{limits.max_batch} * max_in);
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) {
      const std::size_t start = at;
      at = AlignUp(at + bytes);
      return start;
    };
    p.xh = take(p.xh_elems * sizeof(__half));
    p.partial = take(kPartialElems * sizeof(float));
    p.done = take(kDoneElems * sizeof(unsigned));
    p.q8 = take(kQ8Bytes + 4096);
    // Every layer's dense projections in Q8_0, each with its read tail,
    // filled by the layer's first prompt pass.
    p.layer_offset.assign(limits.layers.size() + 1, 0);
    for (std::size_t il = 0; il < limits.layers.size(); ++il) {
      const std::size_t bytes =
          ExpandLayer(limits.layers[il], nullptr, nullptr, nullptr);
      if (bytes == SIZE_MAX) {
        p.total = SIZE_MAX;
        return false;
      }
      p.layer_offset[il + 1] = p.layer_offset[il] + bytes;
    }
    p.layers = take(p.layer_offset.back());
    if (const char* ab = std::getenv("GUFO_EXL3_ABLITERATE");
        ab != nullptr && ab[0] != '\0') {
      const std::size_t n_layers = limits.layers.size();
      const std::size_t hidden = limits.output.cols();
      p.abliterate_bytes =
          (2 * n_layers + 2 * n_layers * hidden) * sizeof(float);
      p.abliterate = take(p.abliterate_bytes);
    }
    if (const char* lp = std::getenv("GUFO_EXL3_LM_HEAD_LORA");
        lp != nullptr && lp[0] != '\0') {
      std::ifstream in(lp, std::ios::binary);
      std::uint32_t hdr[5]{};
      if (in && in.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) &&
          std::memcmp(&hdr[0], "QFNL", 4) == 0 && hdr[1] == 1 &&
          hdr[2] > 0 && hdr[2] <= 64 && hdr[3] == limits.output.cols() &&
          hdr[4] == limits.output.rows()) {
        const std::size_t rank = hdr[2];
        const std::size_t hidden = hdr[3];
        const std::size_t vocab = hdr[4];
        p.lm_lora_a_bytes = rank * hidden * sizeof(float);
        p.lm_lora_b_bytes = vocab * rank * sizeof(__half);
        p.lm_lora_tmp_rows = std::max<std::uint32_t>(64U, limits.max_batch);
        p.lm_lora_a = take(p.lm_lora_a_bytes);
        p.lm_lora_b = take(p.lm_lora_b_bytes);
        p.lm_lora_tmp =
            take(static_cast<std::size_t>(p.lm_lora_tmp_rows) * rank *
                 sizeof(float));
      }
    }
    p.total = at;
    return true;
  }

  /// Decode and verification of an all-EXL3 MoE after routing: two grouped
  /// launches and the epilogue. False when the pass does not take that
  /// route.
  bool DecodeMoe(const StageContext& ctx, const MoeRouting& routing,
                 const float* x, float* out) {
    const fn::Layer& l = ctx.layer;
    const std::uint32_t n_tokens = ctx.n_tokens;
    const Tensor gate = l.tensor(TensorId::kFfnGateExps);
    const Tensor up = l.tensor(TensorId::kFfnUpExps);
    const Tensor down = l.tensor(TensorId::kFfnDownExps);
    const Tensor sh_gate = l.tensor(TensorId::kShexpGate);
    const Tensor sh_up = l.tensor(TensorId::kShexpUp);
    const Tensor sh_down = l.tensor(TensorId::kShexpDown);
    if (n_tokens == 0 || n_tokens > rocm::kExl3GemvRows || !IsExl3(up) ||
        !IsExl3(down) || !IsExl3(sh_gate) || !IsExl3(sh_up) || !IsExl3(sh_down))
      return false;
    const std::uint32_t hidden = gate.cols();
    const std::uint32_t ff = gate.rows();
    const std::uint32_t shared_ff = sh_gate.rows();
    const std::uint32_t used = routing.used;
    const std::uint32_t slots = n_tokens * used;
    const auto& s = routing.scratch;
    // Gate and up of the routed (token, slot) rows and of the shared expert,
    // then both down projections with Swiglu formed while their inputs are
    // staged: the arithmetic of GatedExperts, GatedDense, Experts and Dense.
    const rocm::Exl3Job jobs[6] = {
        {WeightsOf(gate), x, hidden, used, routing.ids, s.gate, ff, slots,
         nullptr},
        {WeightsOf(up), x, hidden, used, routing.ids, s.up, ff, slots, nullptr},
        {WeightsOf(sh_gate), x, hidden, 1, nullptr, s.shared_up, shared_ff,
         n_tokens, nullptr},
        {WeightsOf(sh_up), x, hidden, 1, nullptr, s.shared_gate, shared_ff,
         n_tokens, nullptr},
        {WeightsOf(down), s.up, ff, 1, routing.ids, s.down, hidden, slots,
         s.gate},
        {WeightsOf(sh_down), s.shared_gate, shared_ff, 1, nullptr, s.shared_out,
         hidden, n_tokens, s.shared_up}};
    if (!rocm::Exl3LinearGroup(jobs, 4, scratch_, ctx.stream) ||
        !rocm::Exl3LinearGroup(jobs + 4, 2, scratch_, ctx.stream))
      return false;
    if (probe_enabled_)
      MaybeProbeMoe(ctx, routing, s.down, nullptr, s.shared_out);
    if (abliterate_enabled_ && l.index() < abliterate_layers_) {
      const std::uint32_t il = l.index();
      if (!rocm::Exl3HouseholderF32(s.down, VecMoe(il), LamMoe(il), slots,
                                    hidden, ctx.stream) ||
          !rocm::Exl3HouseholderF32(s.shared_out, VecMoe(il), LamMoe(il),
                                    n_tokens, hidden, ctx.stream))
        return false;
    }
    ctx.defaults.MoeEpilogue(ctx, routing, out, false);
    return true;
  }

  /// Prompt passes: assignments compacted by expert into 16-row padded
  /// buckets, then matrix-core products per (expert, 128-row tile): gate
  /// and up transform their F16 token rows, down reads up's. The shared
  /// expert (Q8_0 after PromptLayer) is forked after gate and up when it
  /// overlaps: their 640-column blocks each take a whole WGP and share it
  /// poorly, while down's small blocks interleave with the shared expert.
  bool PromptMoe(const StageContext& ctx, const MoeRouting& routing,
                 const float* x, float* out) {
    const fn::Layer& l = ctx.layer;
    const std::uint32_t n_tokens = ctx.n_tokens;
    const Tensor gate = l.tensor(TensorId::kFfnGateExps);
    const Tensor up = l.tensor(TensorId::kFfnUpExps);
    const Tensor down = l.tensor(TensorId::kFfnDownExps);
    if (!IsExl3(up) || !IsExl3(down))
      return Fail(ctx, "EXL3 routed experts must share one format");
    const bool fork = routing.overlap && !routing.last_only;
    if (!fork && !ctx.defaults.SharedExpert(ctx, routing, x, false))
      return false;
    if (!ctx.defaults.WaitCounts(ctx))
      return false;
    const std::uint32_t hidden = gate.cols();
    const std::uint32_t ff = gate.rows();
    const std::uint32_t used = routing.used;
    const std::uint32_t slots = n_tokens * used;
    const auto& s = routing.scratch;
    // Both tile maps are one upload.
    std::int32_t* tiles = routing.host_tiles;
    std::size_t n_tiles = 0;
    std::size_t n_down_tiles = 0;
    for (std::uint32_t pass = 0; pass < 2; ++pass) {
      const std::uint32_t rows =
          pass == 0 ? rocm::kExl3GemmRows : rocm::kExl3TransformedGemmRows;
      std::size_t& count = pass == 0 ? n_tiles : n_down_tiles;
      for (std::uint32_t e = 0; e < routing.num_experts; ++e) {
        for (std::uint32_t j = 0; j * rows < routing.host_counts[e]; ++j) {
          if (n_tiles + n_down_tiles >= routing.host_tiles_capacity)
            return Fail(ctx, "EXL3 routed tile map exceeds its staging");
          tiles[n_tiles + n_down_tiles] =
              static_cast<std::int32_t>(e | (j << 16));
          ++count;
        }
      }
    }
    if (n_tiles != 0 &&
        hipMemcpyAsync(s.routed_tiles, tiles,
                       (n_tiles + n_down_tiles) * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, ctx.stream) != hipSuccess)
      return Fail(ctx, "routed tile map upload failed");
    ctx.defaults.CompactRoutes(ctx, routing);
    const auto* x_half =
        static_cast<const __half*>(ctx.defaults.HalfRows(ctx, x, hidden));
    const rocm::Exl3GemmRoute from_tokens{
        s.routed_tiles, static_cast<std::uint32_t>(n_tiles), s.routed_bounds,
        s.rows_token, s.rows_slot};
    const rocm::Exl3GemmRoute from_slots{
        s.routed_tiles + n_tiles, static_cast<std::uint32_t>(n_down_tiles),
        s.routed_bounds, s.rows_slot, s.rows_slot};
    // Gate and up read the F16 token rows and transform them in the GEMM
    // with the tile's expert suh; compacted positions write slots. Up
    // applies SwiGLU and down's input transform into F16 down inputs, and
    // down leaves F16 rows for the combine's MoE epilogue.
    auto* act = reinterpret_cast<__half*>(s.up);
    auto* down_half = reinterpret_cast<__half*>(s.down);
    rocm::Exl3GemmOut gate_out{};
    gate_out.x_half = x_half;
    gate_out.fused_input = true;
    rocm::Exl3GemmOut up_out{};
    up_out.x_half = x_half;
    up_out.y_half = act;
    up_out.gate = s.gate;
    up_out.fused_input = true;
    up_out.next_suh = WeightsOf(down).suh;
    rocm::Exl3GemmOut down_out{};
    down_out.x_half = act;
    down_out.y_half = down_half;
    down_out.x_transformed = true;
    if (!rocm::Exl3LinearGemm(WeightsOf(gate), x, hidden, used, routing.ids,
                              slots, s.gate, ff, 0, from_tokens, scratch_,
                              ctx.stream, gate_out) ||
        !rocm::Exl3LinearGemm(WeightsOf(up), x, hidden, used, routing.ids,
                              slots, nullptr, ff, 0, from_tokens, scratch_,
                              ctx.stream, up_out))
      return Fail(ctx, "routed EXL3 expert GEMM failed");
    if (fork && !ctx.defaults.SharedExpert(ctx, routing, x, true))
      return false;
    if (!rocm::Exl3LinearGemm(WeightsOf(down), nullptr, ff, 1, routing.ids,
                              slots, nullptr, hidden, 0, from_slots, scratch_,
                              ctx.stream, down_out))
      return Fail(ctx, "routed EXL3 expert GEMM failed");
    // The epilogue reads the shared expert's output.
    if (!ctx.defaults.JoinSide(ctx))
      return false;
    if (probe_enabled_)
      MaybeProbeMoe(ctx, routing, nullptr, down_half, s.shared_out);
    if (abliterate_enabled_ && l.index() < abliterate_layers_) {
      const std::uint32_t il = l.index();
      if (!rocm::Exl3HouseholderF16(down_half, VecMoe(il), LamMoe(il), slots,
                                    hidden, ctx.stream) ||
          !rocm::Exl3HouseholderF32(s.shared_out, VecMoe(il), LamMoe(il),
                                    n_tokens, hidden, ctx.stream))
        return Fail(ctx, "EXL3 prompt MoE ablation failed");
    }
    ctx.defaults.MoeEpilogue(ctx, routing, out, true);
    return true;
  }

  const float* LamAttn(std::uint32_t il) const noexcept {
    return abliterate_dev_ + il;
  }
  const float* LamMoe(std::uint32_t il) const noexcept {
    return abliterate_dev_ + abliterate_layers_ + il;
  }
  const float* VecAttn(std::uint32_t il) const noexcept {
    return abliterate_dev_ + 2 * abliterate_layers_ +
           static_cast<std::size_t>(il) * hidden_;
  }
  const float* VecMoe(std::uint32_t il) const noexcept {
    return abliterate_dev_ + 2 * abliterate_layers_ +
           static_cast<std::size_t>(abliterate_layers_ + il) * hidden_;
  }

  bool LoadAbliterateFile(hipStream_t stream, std::string* error) {
    std::ifstream in(abliterate_path_, std::ios::binary);
    if (!in) {
      if (error != nullptr)
        *error = "GUFO_EXL3_ABLITERATE: failed to open " + abliterate_path_;
      return false;
    }
    std::uint32_t hdr[4]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!in || std::memcmp(&hdr[0], "QFNV", 4) != 0 || hdr[1] != 1 ||
        hdr[2] != abliterate_layers_ || hdr[3] != hidden_) {
      if (error != nullptr)
        *error = "GUFO_EXL3_ABLITERATE: invalid header in " + abliterate_path_;
      return false;
    }
    const std::size_t floats =
        2 * static_cast<std::size_t>(abliterate_layers_) +
        2 * static_cast<std::size_t>(abliterate_layers_) * hidden_;
    std::vector<float> buf(floats);
    in.read(reinterpret_cast<char*>(buf.data()),
            static_cast<std::streamsize>(floats * sizeof(float)));
    if (!in) {
      if (error != nullptr)
        *error = "GUFO_EXL3_ABLITERATE: truncated file " + abliterate_path_;
      return false;
    }
    if (hipMemcpyAsync(abliterate_dev_, buf.data(), floats * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      if (error != nullptr)
        *error = "GUFO_EXL3_ABLITERATE: H2D upload failed";
      return false;
    }
    std::error_code ec;
    abliterate_mtime_ = std::filesystem::last_write_time(abliterate_path_, ec);
    return true;
  }

  void MaybeReloadAbliterate(const StageContext& ctx) {
    if (!abliterate_enabled_ || ctx.n_tokens < 2)
      return;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(ctx.stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone)
      return;
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(abliterate_path_, ec);
    if (ec || mt == abliterate_mtime_)
      return;
    std::string ignored;
    (void)LoadAbliterateFile(ctx.stream, &ignored);
  }

  void WriteProbeRecord(std::uint32_t layer_idx, std::uint32_t tag,
                        std::uint32_t n_tokens, const float* vec) {
    std::lock_guard<std::mutex> lock(probe_mu_);
    std::ofstream out(probe_path_, std::ios::binary | std::ios::app);
    if (!out)
      return;
    const std::uint32_t rec[3]{layer_idx, tag, n_tokens};
    out.write(reinterpret_cast<const char*>(rec), sizeof(rec));
    out.write(reinterpret_cast<const char*>(vec),
              static_cast<std::streamsize>(hidden_ * sizeof(float)));
  }

  void MaybeProbeVec(const StageContext& ctx, std::uint32_t tag,
                     const float* buf) {
    if (ctx.n_tokens < probe_min_tokens_ || buf == nullptr)
      return;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(ctx.stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone)
      return;
    const float* last =
        buf + static_cast<std::size_t>(ctx.n_tokens - 1) * hidden_;
    if (hipMemcpyAsync(probe_host_.data(), last, hidden_ * sizeof(float),
                       hipMemcpyDeviceToHost, ctx.stream) != hipSuccess ||
        hipStreamSynchronize(ctx.stream) != hipSuccess)
      return;
    WriteProbeRecord(ctx.layer.index(), tag, ctx.n_tokens, probe_host_.data());
  }

  void MaybeProbeMoe(const StageContext& ctx, const MoeRouting& routing,
                     const float* down_f32, const __half* down_f16,
                     const float* shared_out) {
    if (ctx.n_tokens < probe_min_tokens_ || shared_out == nullptr)
      return;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(ctx.stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone)
      return;
    const std::uint32_t last = ctx.n_tokens - 1;
    const std::uint32_t used = routing.used;
    std::vector<float> weights(used);
    float gate = 0.0f;
    std::vector<float> sh(hidden_);
    const std::size_t slot_off = static_cast<std::size_t>(last) * used;
    if (hipMemcpyAsync(weights.data(), routing.weights + slot_off,
                       used * sizeof(float), hipMemcpyDeviceToHost,
                       ctx.stream) != hipSuccess ||
        hipMemcpyAsync(&gate,
                       routing.router +
                           static_cast<std::size_t>(last) *
                               routing.router_stride +
                           routing.num_experts,
                       sizeof(float), hipMemcpyDeviceToHost, ctx.stream) !=
            hipSuccess ||
        hipMemcpyAsync(sh.data(),
                       shared_out + static_cast<std::size_t>(last) * hidden_,
                       hidden_ * sizeof(float), hipMemcpyDeviceToHost,
                       ctx.stream) != hipSuccess)
      return;
    std::vector<float> down_rows(static_cast<std::size_t>(used) * hidden_);
    if (down_f32 != nullptr) {
      if (hipMemcpyAsync(down_rows.data(), down_f32 + slot_off * hidden_,
                         down_rows.size() * sizeof(float),
                         hipMemcpyDeviceToHost, ctx.stream) != hipSuccess)
        return;
    } else if (down_f16 != nullptr) {
      std::vector<__half> tmp(down_rows.size());
      if (hipMemcpyAsync(tmp.data(), down_f16 + slot_off * hidden_,
                         tmp.size() * sizeof(__half), hipMemcpyDeviceToHost,
                         ctx.stream) != hipSuccess ||
          hipStreamSynchronize(ctx.stream) != hipSuccess)
        return;
      for (std::size_t i = 0; i < tmp.size(); ++i)
        down_rows[i] = __half2float(tmp[i]);
    } else {
      return;
    }
    if (down_f32 != nullptr && hipStreamSynchronize(ctx.stream) != hipSuccess)
      return;
    const float g = 1.0f / (1.0f + std::exp(-gate));
    for (std::uint32_t j = 0; j < hidden_; ++j) {
      float acc = g * sh[j];
      for (std::uint32_t s = 0; s < used; ++s)
        acc += weights[s] * down_rows[static_cast<std::size_t>(s) * hidden_ + j];
      probe_host_[j] = acc;
    }
    WriteProbeRecord(ctx.layer.index(), 1, ctx.n_tokens, probe_host_.data());
  }

  bool LoadLmHeadLoraFile(hipStream_t stream, std::string* error) {
    std::ifstream in(lm_lora_path_, std::ios::binary);
    if (!in) {
      if (error != nullptr)
        *error = "GUFO_EXL3_LM_HEAD_LORA: failed to open " + lm_lora_path_;
      return false;
    }
    std::uint32_t hdr[5]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!in || std::memcmp(&hdr[0], "QFNL", 4) != 0 || hdr[1] != 1 ||
        hdr[2] == 0 || hdr[2] > 64 || hdr[3] != hidden_ || hdr[4] != vocab_) {
      if (error != nullptr)
        *error = "GUFO_EXL3_LM_HEAD_LORA: invalid header in " + lm_lora_path_;
      return false;
    }
    lm_lora_rank_ = hdr[2];
    lm_lora_strength_ = 1.0f;
    if (const char* s = std::getenv("GUFO_EXL3_LM_HEAD_LORA_STRENGTH");
        s != nullptr && s[0] != '\0') {
      lm_lora_strength_ = std::strtof(s, nullptr);
    }
    float latin_scale = 0.0f;
    if (const char* ls = std::getenv("GUFO_EXL3_LM_HEAD_LORA_LATIN_SCALE");
        ls != nullptr && ls[0] != '\0') {
      latin_scale = std::strtof(ls, nullptr);
    }
    const std::size_t a_elems = static_cast<std::size_t>(lm_lora_rank_) * hidden_;
    const std::size_t b_elems = static_cast<std::size_t>(vocab_) * lm_lora_rank_;
    std::vector<float> a_host(a_elems);
    std::vector<__half> b_host(b_elems);
    in.read(reinterpret_cast<char*>(a_host.data()),
            static_cast<std::streamsize>(a_elems * sizeof(float)));
    in.read(reinterpret_cast<char*>(b_host.data()),
            static_cast<std::streamsize>(b_elems * sizeof(__half)));
    if (!in) {
      if (error != nullptr)
        *error = "GUFO_EXL3_LM_HEAD_LORA: truncated file " + lm_lora_path_;
      return false;
    }
    for (float& v : a_host)
      v *= lm_lora_strength_;
    if (latin_scale != 1.0f) {
      for (__half& h : b_host) {
        const float v = __half2float(h);
        const float av = std::fabs(v);
        if (av > 0.0f && av < 2.5f)
          h = __float2half(v * latin_scale);
      }
    }
    if (hipMemcpyAsync(lm_lora_a_, a_host.data(), a_elems * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(lm_lora_b_, b_host.data(), b_elems * sizeof(__half),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      if (error != nullptr)
        *error = "GUFO_EXL3_LM_HEAD_LORA: H2D upload failed";
      return false;
    }
    return true;
  }

  rocm::Exl3Scratch scratch_{};
  std::uint8_t* q8_{nullptr};
  std::uint8_t* layers_q8_{nullptr};
  std::vector<std::size_t> layer_offset_;
  std::vector<std::uint8_t> layer_ready_;
  std::span<const fn::Layer> layers_;
  std::uint32_t hidden_{0};
  std::uint32_t vocab_{0};
  bool abliterate_enabled_{false};
  std::uint32_t abliterate_layers_{0};
  float* abliterate_dev_{nullptr};
  std::string abliterate_path_;
  std::filesystem::file_time_type abliterate_mtime_{};
  bool lm_lora_enabled_{false};
  std::uint32_t lm_lora_rank_{0};
  float lm_lora_strength_{1.0f};
  float* lm_lora_a_{nullptr};
  __half* lm_lora_b_{nullptr};
  float* lm_lora_tmp_{nullptr};
  std::uint32_t lm_lora_tmp_rows_{0};
  std::string lm_lora_path_;
  bool probe_enabled_{false};
  std::uint32_t probe_min_tokens_{4};
  std::string probe_path_;
  std::vector<float> probe_host_;
  std::mutex probe_mu_;
};

}  // namespace

std::unique_ptr<::gufo::ext::qwen::flash_next::Stages> CreateExl3Stages() {
  return std::make_unique<Exl3Stages>();
}

}  // namespace gufo::ext::qwen38_flash_next_exl3
