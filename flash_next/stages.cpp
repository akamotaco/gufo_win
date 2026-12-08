#include "flash_next/stages.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

#include "fitq/rocm/fitq.hpp"
#include "flash_next/device_format.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {
namespace {

namespace qx = ::gufo::ext::qwen::qwen4exp;
using qx::Layer;
using qx::Limits;
using qx::MoeRouting;
using qx::Phase;
using qx::StageContext;
using qx::Tensor;
using qx::TensorId;

constexpr std::size_t kAlign = 4096;

std::size_t AlignUp(std::size_t v) noexcept {
  return (v + kAlign - 1) / kAlign * kAlign;
}

bool Fail(const StageContext& ctx, const char* msg) {
  if (ctx.error != nullptr)
    *ctx.error = msg;
  return false;
}

class FitqStages final : public qx::Stages {
public:
  FitqStages() {
    if (const char* env = std::getenv("GUFO_FITQ_PROFILE");
        env != nullptr && env[0] != '\0' && env[0] != '0')
      prof_enabled_ = true;
  }

  ~FitqStages() override {
    if (prof_enabled_) {
      PrintProfile();
      for (auto& ev : ev_) {
        if (ev != nullptr)
          (void)hipEventDestroy(ev);
      }
      if (ev_prev_end_ != nullptr)
        (void)hipEventDestroy(ev_prev_end_);
    }
    if (pinned_tiles_ != nullptr)
      (void)hipHostFree(pinned_tiles_);
  }

  [[nodiscard]] std::uint32_t Hooks() const override {
    return prof_enabled_ ? qx::kNoDecodeGraphs : qx::kNoStageHooks;
  }

  [[nodiscard]] std::size_t ScratchBytes(const Limits& limits) const override {
    Layout lay;
    return Plan(limits, &lay) ? lay.total : 0;
  }

  bool Attach(const qx::Attachment& a, std::string* error) override {
    Layout lay;
    if (!Plan(a.limits, &lay))
      return true;
    if (a.scratch == nullptr || a.scratch_bytes < lay.total) {
      if (error != nullptr)
        *error = "FITQ stage scratch is missing";
      return false;
    }
    auto* base = static_cast<std::uint8_t*>(a.scratch);
    scratch_.act_i8 = reinterpret_cast<std::int8_t*>(base + lay.act_i8);
    scratch_.act_scale = reinterpret_cast<float*>(base + lay.act_scale);
    scratch_.act_sum = reinterpret_cast<std::int32_t*>(base + lay.act_sum);
    scratch_.decode_groups =
        reinterpret_cast<std::uint64_t*>(base + lay.decode_groups);
    scratch_.decode_num_groups =
        reinterpret_cast<std::uint32_t*>(base + lay.decode_num_groups);
    scratch_.act_i8_bytes = lay.act_i8_bytes;
    scratch_.max_act_rows = lay.max_act_rows;
    dev_tiles_ = reinterpret_cast<std::int32_t*>(base + lay.tiles);
    max_tiles_ = lay.max_tiles;
    if (hipHostMalloc(&pinned_tiles_, max_tiles_ * sizeof(std::int32_t)) !=
        hipSuccess) {
      pinned_tiles_ = nullptr;
      if (error != nullptr)
        *error = "FITQ pinned tile staging allocation failed";
      return false;
    }
    if (prof_enabled_) {
      for (auto& ev : ev_)
        (void)hipEventCreate(&ev);
      (void)hipEventCreate(&ev_prev_end_);
    }
    return true;
  }

  [[nodiscard]] bool MoeDefersEpilogue(const StageContext& ctx) override {
    if (ctx.phase == Phase::kPrompt &&
        IsFitq(ctx.layer.tensor(TensorId::kFfnGateExps)))
      return true;
    return ctx.defaults.MoeDefersEpilogue(ctx);
  }

  bool Linear(const StageContext& ctx, const Tensor& w,
              const qx::LinearInput& in, float* out) override {
    if (!IsFitq(w))
      return ctx.defaults.Linear(ctx, w, in, out);
    const DeviceFormat* fmt = DeviceFormatOf(w);
    if (fmt == nullptr || fmt->stack.fused_gate_up)
      return Fail(ctx, "FITQ Linear only handles non-fused expert stacks");
    if (!rocm::FitqMoeDownDecode(fmt->stack, in.x, in.ids, out, in.rows,
                                 in.slots, scratch_, ctx.stream))
      return Fail(ctx, "FITQ Linear down launch failed");
    return true;
  }

  bool LinearGroup(const StageContext& ctx,
                   std::span<const qx::LinearJob> jobs,
                   const qx::LinearInput& in) override {
    if (jobs.size() == 2 && IsFitq(jobs[0].w)) {
      const DeviceFormat* fmt = DeviceFormatOf(jobs[0].w);
      if (fmt != nullptr && fmt->stack.fused_gate_up) {
        if (!rocm::FitqMoeGateUpSwiGluDecode(
                fmt->stack, in.x, in.ids, jobs[0].out, in.rows, in.slots,
                scratch_, ctx.stream, jobs[1].out))
          return Fail(ctx, "FITQ LinearGroup gate_up launch failed");
        return true;
      }
    }
    for (const qx::LinearJob& job : jobs) {
      if (!Linear(ctx, job.w, in, job.out))
        return false;
    }
    return true;
  }

  bool MoeFfn(const StageContext& ctx, const MoeRouting& routing,
              const float* x, float* out) override {
    const Layer& l = ctx.layer;
    if (!IsFitq(l.tensor(TensorId::kFfnGateExps)))
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    if (ctx.phase == Phase::kPrompt)
      return PromptMoe(ctx, routing, x, out);
    return DecodeMoe(ctx, routing, x, out);
  }

private:
  struct Layout {
    std::size_t act_i8{0};
    std::size_t act_i8_bytes{0};
    std::size_t act_scale{0};
    std::size_t act_sum{0};
    std::size_t tiles{0};
    std::size_t decode_groups{0};
    std::size_t decode_num_groups{0};
    std::uint32_t max_act_rows{0};
    std::uint32_t max_tiles{0};
    std::size_t total{0};
  };

  static bool Plan(const Limits& limits, Layout* out) {
    bool any_fitq = false;
    std::uint32_t max_gate_k = 0;
    std::uint32_t max_down_k = 0;
    std::uint32_t max_experts = 0;
    for (const Layer& l : limits.layers) {
      const Tensor g = l.tensor(TensorId::kFfnGateExps);
      const Tensor d = l.tensor(TensorId::kFfnDownExps);
      if (IsFitq(g) && IsFitq(d)) {
        any_fitq = true;
        max_gate_k = std::max(max_gate_k, g.cols());
        max_down_k = std::max(max_down_k, d.cols());
        max_experts = std::max(max_experts, g.experts());
      }
    }
    if (!any_fitq)
      return false;
    constexpr std::uint32_t kMaxUsed = 16U;
    const std::uint32_t max_batch = std::max(limits.max_batch, limits.narrow_batch);
    const std::uint32_t max_slots = max_batch * kMaxUsed;
    Layout& p = *out;
    p.max_act_rows = max_slots;
    p.act_i8_bytes = std::max<std::size_t>(
        static_cast<std::size_t>(max_batch) * max_gate_k,
        static_cast<std::size_t>(max_slots) * max_down_k);
    // Allocate 2x tile slots so gate_up and down can carry independent per-code
    // bucket orderings in one contiguous H2D upload when their codes differ.
    p.max_tiles =
        2U * ((max_slots + rocm::kFitqPrefillTileRows - 1U) /
                  rocm::kFitqPrefillTileRows +
              max_experts + 16U);
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) {
      const std::size_t start = at;
      at = AlignUp(at + bytes);
      return start;
    };
    p.act_i8 = take(p.act_i8_bytes + 4096);
    p.act_scale = take(static_cast<std::size_t>(p.max_act_rows) * sizeof(float));
    p.act_sum = take(static_cast<std::size_t>(p.max_act_rows) * sizeof(std::int32_t));
    p.tiles = take(static_cast<std::size_t>(p.max_tiles) * sizeof(std::int32_t));
    p.decode_groups =
        take(static_cast<std::size_t>(p.max_act_rows) * sizeof(std::uint64_t));
    p.decode_num_groups = take(64);
    p.total = at;
    return true;
  }

  bool DecodeMoe(const StageContext& ctx, const MoeRouting& routing,
                 const float* x, float* out) {
    const Layer& l = ctx.layer;
    const DeviceFormat* gate_fmt =
        DeviceFormatOf(l.tensor(TensorId::kFfnGateExps));
    const DeviceFormat* down_fmt =
        DeviceFormatOf(l.tensor(TensorId::kFfnDownExps));
    if (gate_fmt == nullptr || down_fmt == nullptr)
      return Fail(ctx, "FITQ decode MoE missing device format");
    const auto& s = routing.scratch;
    if (prof_enabled_) {
      (void)hipEventRecord(ev_[0], ctx.stream);
    }
    const bool side = routing.overlap && !routing.last_only;
    if (!ctx.defaults.SharedExpert(ctx, routing, x, side))
      return false;
    const bool use_grouped =
        ctx.n_tokens >= 3U && routing.num_experts <= 512U &&
        s.rows_token != nullptr && s.rows_slot != nullptr;
    const std::uint32_t max_group =
        (gate_fmt->stack.K <= 2560U && down_fmt->stack.K <= 2560U) ? 8U : 4U;
    if (use_grouped) {
      const std::uint32_t slots = ctx.n_tokens * routing.used;
      if (!rocm::FitqBuildDecodeGroupsDirect(
              routing.ids, slots, routing.used, routing.num_experts, max_group,
              s.rows_token, s.rows_slot, scratch_, ctx.stream))
        return Fail(ctx, "FITQ direct decode group build failed");
    }
    if (prof_enabled_)
      (void)hipEventRecord(ev_[1], ctx.stream);
    if (use_grouped) {
      if (!rocm::FitqMoeGateUpSwiGluDecodeGrouped(
              gate_fmt->stack, x, s.rows_token, s.rows_slot, s.gate,
              ctx.n_tokens, routing.used, scratch_, ctx.stream,
              prof_enabled_ ? ev_[2] : nullptr, max_group))
        return Fail(ctx, "FITQ grouped decode gate_up failed");
    } else {
      if (!rocm::FitqMoeGateUpSwiGluDecode(
              gate_fmt->stack, x, routing.ids, s.gate, ctx.n_tokens,
              routing.used, scratch_, ctx.stream, nullptr,
              prof_enabled_ ? ev_[2] : nullptr))
        return Fail(ctx, "FITQ decode MoE launch failed");
    }
    if (prof_enabled_)
      (void)hipEventRecord(ev_[3], ctx.stream);
    if (use_grouped) {
      if (!rocm::FitqMoeDownDecodeGrouped(
              down_fmt->stack, s.gate, routing.ids, s.rows_slot, s.down,
              ctx.n_tokens, routing.used, scratch_, ctx.stream,
              prof_enabled_ ? ev_[4] : nullptr, max_group))
        return Fail(ctx, "FITQ grouped decode down failed");
    } else {
      if (!rocm::FitqMoeDownDecode(
              down_fmt->stack, s.gate, routing.ids, s.down, ctx.n_tokens,
              routing.used, scratch_, ctx.stream,
              prof_enabled_ ? ev_[4] : nullptr))
        return Fail(ctx, "FITQ decode MoE launch failed");
    }
    if (prof_enabled_)
      (void)hipEventRecord(ev_[5], ctx.stream);
    if (side && !ctx.defaults.JoinSide(ctx))
      return false;
    ctx.defaults.MoeEpilogue(ctx, routing, out, /*half_down=*/false);
    if (prof_enabled_) {
      (void)hipEventRecord(ev_[6], ctx.stream);
      (void)hipEventSynchronize(ev_[6]);
      AccumulateProfile(dec_prof_, /*is_prompt=*/false, ctx.n_tokens, 0U);
    }
    return true;
  }

  bool PromptMoe(const StageContext& ctx, const MoeRouting& routing,
                 const float* x, float* out) {
    const Layer& l = ctx.layer;
    const DeviceFormat* gate_fmt =
        DeviceFormatOf(l.tensor(TensorId::kFfnGateExps));
    const DeviceFormat* down_fmt =
        DeviceFormatOf(l.tensor(TensorId::kFfnDownExps));
    if (gate_fmt == nullptr || down_fmt == nullptr)
      return Fail(ctx, "FITQ prompt MoE missing device format");

    if (prof_enabled_)
      (void)hipEventRecord(ev_[0], ctx.stream);

    const bool fork = routing.overlap && !routing.last_only;
    // Queue the shared expert on the side stream BEFORE WaitCounts (matching
    // DefaultMoeFfn) so it overlaps with WaitCounts, CompactRoutes, gate_up,
    // and down instead of stalling JoinSide after down finishes.
    if (!ctx.defaults.SharedExpert(ctx, routing, x, fork))
      return false;
    if (!ctx.defaults.WaitCounts(ctx))
      return false;

    auto build_buckets = [&](const std::vector<std::uint8_t>& codes,
                             std::uint32_t base_off,
                             rocm::FitqCodeBuckets* buckets,
                             std::uint32_t* out_total) -> bool {
      std::uint32_t cnt_per_code[7]{};
      std::uint32_t total = 0;
      for (std::uint32_t e = 0; e < routing.num_experts; ++e) {
        const std::uint32_t cnt = routing.host_counts[e];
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
      for (std::uint32_t e = 0; e < routing.num_experts; ++e) {
        const std::uint32_t cnt = routing.host_counts[e];
        if (cnt == 0U)
          continue;
        const std::uint8_t c = (e < codes.size() && codes[e] < 7U) ? codes[e] : 4U;
        for (std::uint32_t j = 0; j * rocm::kFitqPrefillTileRows < cnt; ++j)
          pinned_tiles_[cursor[c]++] = static_cast<std::int32_t>(e | (j << 16));
      }
      *out_total = total;
      return true;
    };

    const bool have_codes =
        gate_fmt->host_codes.size() >= routing.num_experts &&
        down_fmt->host_codes.size() >= routing.num_experts;
    rocm::FitqCodeBuckets gate_buckets{};
    rocm::FitqCodeBuckets down_buckets{};
    std::uint32_t n_tiles = 0;
    std::uint32_t upload_tiles = 0;
    std::uint32_t down_tile_off = 0;

    if (have_codes) {
      if (!build_buckets(gate_fmt->host_codes, 0U, &gate_buckets, &n_tiles))
        return Fail(ctx, "FITQ prefill gate tile map overflow");
      upload_tiles = n_tiles;
      if (down_fmt->host_codes == gate_fmt->host_codes) {
        down_buckets = gate_buckets;
        down_tile_off = 0U;
      } else {
        std::uint32_t n_down = 0;
        if (!build_buckets(down_fmt->host_codes, n_tiles, &down_buckets, &n_down))
          return Fail(ctx, "FITQ prefill down tile map overflow");
        down_tile_off = n_tiles;
        upload_tiles = n_tiles + n_down;
      }
    } else {
      for (std::uint32_t e = 0; e < routing.num_experts; ++e) {
        const std::uint32_t cnt = routing.host_counts[e];
        for (std::uint32_t j = 0; j * rocm::kFitqPrefillTileRows < cnt; ++j) {
          if (n_tiles >= max_tiles_)
            return Fail(ctx, "FITQ prefill tile map overflow");
          pinned_tiles_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
      upload_tiles = n_tiles;
    }
    if (upload_tiles > 0 &&
        hipMemcpyAsync(dev_tiles_, pinned_tiles_,
                       static_cast<std::size_t>(upload_tiles) * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, ctx.stream) != hipSuccess)
      return Fail(ctx, "FITQ tile map upload failed");

    ctx.defaults.CompactRoutes(ctx, routing);
    if (prof_enabled_)
      (void)hipEventRecord(ev_[1], ctx.stream);

    const auto& s = routing.scratch;
    const std::uint32_t slots = ctx.n_tokens * routing.used;
    const auto* x_half = static_cast<const __half*>(
        ctx.defaults.HalfRows(ctx, x, gate_fmt->stack.K));
    auto* gate_half = reinterpret_cast<__half*>(s.gate);
    if (!rocm::FitqMoeGateUpSwiGluPrefill(
            gate_fmt->stack, x_half, dev_tiles_, n_tiles, s.routed_bounds,
            s.rows_token, s.rows_slot, nullptr, ctx.n_tokens, scratch_,
            ctx.stream, prof_enabled_ ? ev_[2] : nullptr, gate_half,
            have_codes ? &gate_buckets : nullptr))
      return Fail(ctx, "FITQ prefill gate_up failed");
    if (prof_enabled_)
      (void)hipEventRecord(ev_[3], ctx.stream);

    auto* down_half = reinterpret_cast<__half*>(s.down);
    if (!rocm::FitqMoeDownPrefillHalf(down_fmt->stack, gate_half, routing.ids,
                                      dev_tiles_ + down_tile_off, n_tiles,
                                      s.routed_bounds, s.rows_slot, nullptr,
                                      down_half, slots, scratch_, ctx.stream,
                                      prof_enabled_ ? ev_[4] : nullptr,
                                      have_codes ? &down_buckets : nullptr))
      return Fail(ctx, "FITQ prefill down failed");
    if (prof_enabled_)
      (void)hipEventRecord(ev_[5], ctx.stream);

    if (fork && !ctx.defaults.JoinSide(ctx))
      return false;
    ctx.defaults.MoeEpilogue(ctx, routing, out, /*half_down=*/true);
    if (prof_enabled_) {
      (void)hipEventRecord(ev_[6], ctx.stream);
      (void)hipEventSynchronize(ev_[6]);
      AccumulateProfile(pre_prof_, /*is_prompt=*/true, ctx.n_tokens, n_tiles);
    }
    return true;
  }

  struct ProfBucket {
    std::uint64_t calls{0};
    std::uint64_t tokens{0};
    std::uint64_t tiles{0};
    double wait_compact_ms{0.0};
    double rot_g_ms{0.0};
    double gate_up_ms{0.0};
    double rot_d_ms{0.0};
    double down_ms{0.0};
    double join_epi_ms{0.0};
    double non_moe_ms{0.0};
  };

  void AccumulateProfile(ProfBucket& b, bool is_prompt, std::uint32_t n_tokens,
                         std::uint32_t n_tiles) {
    auto dt = [](hipEvent_t a, hipEvent_t c) {
      float ms = 0.0F;
      (void)hipEventElapsedTime(&ms, a, c);
      return static_cast<double>(ms);
    };
    b.calls += 1;
    b.tokens += n_tokens;
    b.tiles += n_tiles;
    b.wait_compact_ms += dt(ev_[0], ev_[1]);
    b.rot_g_ms += dt(ev_[1], ev_[2]);
    b.gate_up_ms += dt(ev_[2], ev_[3]);
    b.rot_d_ms += dt(ev_[3], ev_[4]);
    b.down_ms += dt(ev_[4], ev_[5]);
    b.join_epi_ms += dt(ev_[5], ev_[6]);
    if (has_prev_end_ && prev_was_prompt_ == is_prompt) {
      const double gap = dt(ev_prev_end_, ev_[0]);
      if (gap >= 0.0 && gap < 250.0)
        b.non_moe_ms += gap;
    }
    std::swap(ev_prev_end_, ev_[6]);
    has_prev_end_ = true;
    prev_was_prompt_ = is_prompt;
  }

  void PrintProfile() const {
    auto dump = [](const char* label, const ProfBucket& b) {
      if (b.calls == 0)
        return;
      const double moe = b.wait_compact_ms + b.rot_g_ms + b.gate_up_ms +
                         b.rot_d_ms + b.down_ms + b.join_epi_ms;
      const double tot = moe + b.non_moe_ms;
      const double s = 48.0 / static_cast<double>(b.calls);
      std::fprintf(
          stderr,
          "\n[FITQ-PROF %s] calls=%llu avg_tok=%.1f avg_tiles=%.1f (scaled to 48 layers):\n"
          "  non-MoE (attn/GDN/router/HcMix): %7.2f ms (%5.1f%%)\n"
          "  wait+compact+tileH2D           : %7.2f ms (%5.1f%%)\n"
          "  rot_quant gate_up              : %7.2f ms (%5.1f%%)\n"
          "  FITQ gate_up+SwiGLU kernel     : %7.2f ms (%5.1f%%)\n"
          "  rot_quant down (slots)         : %7.2f ms (%5.1f%%)\n"
          "  FITQ down kernel               : %7.2f ms (%5.1f%%)\n"
          "  join_side + MoeEpilogue        : %7.2f ms (%5.1f%%)\n"
          "  --- MoE subtotal               : %7.2f ms (%5.1f%%)\n"
          "  --- 48-layer TOTAL             : %7.2f ms\n",
          label, static_cast<unsigned long long>(b.calls),
          static_cast<double>(b.tokens) / b.calls,
          static_cast<double>(b.tiles) / b.calls,
          b.non_moe_ms * s, 100.0 * b.non_moe_ms / tot,
          b.wait_compact_ms * s, 100.0 * b.wait_compact_ms / tot,
          b.rot_g_ms * s, 100.0 * b.rot_g_ms / tot,
          b.gate_up_ms * s, 100.0 * b.gate_up_ms / tot,
          b.rot_d_ms * s, 100.0 * b.rot_d_ms / tot,
          b.down_ms * s, 100.0 * b.down_ms / tot,
          b.join_epi_ms * s, 100.0 * b.join_epi_ms / tot,
          moe * s, 100.0 * moe / tot,
          tot * s);
    };
    dump("PREFILL", pre_prof_);
    dump("DECODE", dec_prof_);
  }

  rocm::FitqScratch scratch_{};
  std::int32_t* dev_tiles_{nullptr};
  std::int32_t* pinned_tiles_{nullptr};
  std::uint32_t max_tiles_{0};
  bool prof_enabled_{false};
  bool has_prev_end_{false};
  bool prev_was_prompt_{false};
  hipEvent_t ev_[7]{};
  hipEvent_t ev_prev_end_{nullptr};
  ProfBucket pre_prof_{};
  ProfBucket dec_prof_{};
};

}  // namespace

std::unique_ptr<::gufo::ext::qwen::qwen4exp::Stages> CreateFitqStages() {
  return std::make_unique<FitqStages>();
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
