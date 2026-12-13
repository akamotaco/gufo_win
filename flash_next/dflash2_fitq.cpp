#include "flash_next/dflash2_fitq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "fitq/container.hpp"
#include "fitq/format.hpp"
#include "fitq/rocm/dflash2_fitq_ops.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {
namespace {

using ::gufo::models::qwen4exp::Dflash2;
using rocm::FitqDflashMatDesc;
using rocm::FitqDflashScratch;

struct FitqDflashContext {
  std::vector<void*> gpu_allocs;
  std::vector<std::unique_ptr<FitqDflashMatDesc>> mats;
  FitqDflashScratch scratch{};

  void* Alloc(std::size_t bytes) {
    void* p = nullptr;
    const hipError_t e = hipMalloc(&p, std::max<std::size_t>(1, bytes));
    if (e != hipSuccess)
      throw std::runtime_error(std::string("dflash2-fitq hipMalloc: ") +
                               hipGetErrorString(e));
    gpu_allocs.push_back(p);
    return p;
  }

  ~FitqDflashContext() {
    for (void* p : gpu_allocs)
      (void)hipFree(p);
  }
};

void DestroyFitqDflash2(void* ctx) {
  delete static_cast<FitqDflashContext*>(ctx);
}

void GemvFitqDflash2(void* ctx_raw, hipStream_t s, int n,
                     const Dflash2::ExternalMat* w, const int* m, int k,
                     const _Float16* x, float* const* y, int rows) {
  auto* ctx = static_cast<FitqDflashContext*>(ctx_raw);
  const FitqDflashMatDesc* mats[rocm::kFitqDflashMaxMats] = {};
  for (int i = 0; i < n; ++i) {
    mats[i] = static_cast<const FitqDflashMatDesc*>(w[i].handle);
    if (mats[i] == nullptr || static_cast<int>(mats[i]->M) != m[i])
      throw std::runtime_error("dflash2-fitq: matrix descriptor mismatch");
  }
  if (!rocm::LaunchFitqDflashGemm(
          s, n, mats, static_cast<std::uint32_t>(k),
          reinterpret_cast<const __half*>(x), y,
          static_cast<std::uint32_t>(rows), ctx->scratch)) {
    throw std::runtime_error("dflash2-fitq: LaunchFitqDflashGemm failed");
  }
}

bool LooksLikeFitqPath(const std::filesystem::path& p) {
  std::filesystem::path dir, file;
  return ResolveFitqPath(p, &dir, &file, nullptr);
}

int JsonInt(const ::gufo::json::Value& obj, const std::string& key,
            int fallback = 0) {
  const auto* v = obj.find(key);
  if (v == nullptr || !v->is_number())
    return fallback;
  return static_cast<int>(std::llround(v->as_double()));
}

float JsonFloat(const ::gufo::json::Value& obj, const std::string& key,
                float fallback = 0.0F) {
  const auto* v = obj.find(key);
  if (v == nullptr || !v->is_number())
    return fallback;
  return static_cast<float>(v->as_double());
}

bool JsonBool(const ::gufo::json::Value& obj, const std::string& key,
              bool fallback = false) {
  const auto* v = obj.find(key);
  if (v == nullptr || !v->is_bool())
    return fallback;
  return v->as_bool();
}

void UploadBytes(const void* src, std::size_t nbytes, void* dst) {
  const hipError_t e = hipMemcpy(dst, src, nbytes, hipMemcpyHostToDevice);
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2-fitq hipMemcpy: ") +
                             hipGetErrorString(e));
}

}  // namespace

bool LoadFitqDflash2(const std::string& path, Dflash2::ExternalModel* out,
                     std::string* error) {
  const std::filesystem::path fs_path(path);
  if (!LooksLikeFitqPath(fs_path))
    return false;

  try {
    std::string open_err;
    auto file = FitqFile::Open(fs_path, &open_err);
    if (!file)
      throw std::runtime_error(open_err.empty() ? "failed to open FITQ file"
                                                : open_err);

    const auto& cfg = file->ConfigJson();
    if (!cfg.is_object())
      throw std::runtime_error("missing config.json / embedded drafter config");
    const auto* dc = cfg.find("dflash_config");
    if (dc == nullptr || !dc->is_object())
      throw std::runtime_error("config.json missing dflash_config");

    auto ctx = std::make_unique<FitqDflashContext>();
    std::size_t total_bytes = 0;
    const std::uint8_t* base = file->MappedBase();

    auto upload_raw = [&](std::uint64_t offset, std::size_t nbytes) -> void* {
      if (offset > file->FileSize() || nbytes > file->FileSize() - offset)
        throw std::runtime_error("FITQ part out of file bounds");
      void* d = ctx->Alloc(nbytes);
      UploadBytes(base + offset, nbytes, d);
      total_bytes += nbytes;
      return d;
    };

    auto upload_f32 = [&](std::string_view name,
                          std::uint64_t expected_elems) -> const float* {
      const FitqRecord* r = file->Find(name);
      if (r == nullptr || r->kind != FitqKind::kExact ||
          r->Elements() != expected_elems)
        throw std::runtime_error("missing or bad exact tensor: " +
                                 std::string(name));
      std::vector<float> tmp(static_cast<std::size_t>(expected_elems));
      const std::uint8_t* src = base + r->data.offset;
      if (r->dtype == FitqExactDType::kF32) {
        std::memcpy(tmp.data(), src, tmp.size() * sizeof(float));
      } else if (r->dtype == FitqExactDType::kBF16) {
        const auto* u16 = reinterpret_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < tmp.size(); ++i)
          tmp[i] = ::gufo::fitq::Bf16ToFloat(u16[i]);
      } else if (r->dtype == FitqExactDType::kF16) {
        const auto* u16 = reinterpret_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < tmp.size(); ++i)
          tmp[i] = ::gufo::fitq::HalfToFloat(u16[i]);
      } else {
        throw std::runtime_error("unsupported exact dtype for " +
                                 std::string(name));
      }
      const std::size_t nbytes = tmp.size() * sizeof(float);
      void* d = ctx->Alloc(nbytes);
      UploadBytes(tmp.data(), nbytes, d);
      total_bytes += nbytes;
      return static_cast<const float*>(d);
    };

    auto upload_bf16_codebook = [&](std::string_view name,
                                    std::uint64_t expected_cols) -> const void* {
      const FitqRecord* r = file->Find(name);
      if (r == nullptr || r->kind != FitqKind::kExact ||
          r->shape.size() != 2 || r->shape[1] != expected_cols)
        throw std::runtime_error("missing or bad codebook tensor: " +
                                 std::string(name));
      if (r->dtype == FitqExactDType::kBF16)
        return upload_raw(r->data.offset,
                          static_cast<std::size_t>(r->data.nbytes));
      // Convert F32/F16 exact codebook to BF16 if ever encountered.
      const std::size_t elems = static_cast<std::size_t>(r->Elements());
      std::vector<std::uint16_t> bf(elems);
      const std::uint8_t* src = base + r->data.offset;
      for (std::size_t i = 0; i < elems; ++i) {
        float v = 0.0F;
        if (r->dtype == FitqExactDType::kF32)
          std::memcpy(&v, src + i * 4, 4);
        else if (r->dtype == FitqExactDType::kF16)
          v = ::gufo::fitq::HalfToFloat(
              reinterpret_cast<const std::uint16_t*>(src)[i]);
        else
          throw std::runtime_error("unsupported codebook dtype for " +
                                   std::string(name));
        std::uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u += 0x7FFFU + ((u >> 16) & 1U);
        bf[i] = static_cast<std::uint16_t>(u >> 16);
      }
      const std::size_t nbytes = bf.size() * sizeof(std::uint16_t);
      void* d = ctx->Alloc(nbytes);
      UploadBytes(bf.data(), nbytes, d);
      total_bytes += nbytes;
      return d;
    };

    auto upload_packed = [&](std::string_view name, std::uint64_t rows,
                             std::uint64_t cols) -> Dflash2::ExternalMat {
      const FitqRecord* r = file->Find(name);
      if (r == nullptr || r->kind != FitqKind::kPacked)
        throw std::runtime_error("missing or non-packed FITQ tensor: " +
                                 std::string(name));
      if (r->shape.size() != 2 || r->shape[0] != rows || r->shape[1] != cols)
        throw std::runtime_error("shape mismatch for FITQ tensor: " +
                                 std::string(name));
      if (r->rot_out != 1U)
        throw std::runtime_error("unsupported rot_out != 1 for DFlash2 tensor: " +
                                 std::string(name));
      const FitqCodeInfo* ci = ::gufo::fitq::CodeInfo(r->code);
      if (ci == nullptr)
        throw std::runtime_error("unknown FITQ code for " + std::string(name));

      const std::uint32_t* d_sign = nullptr;
      if (r->rot_in > 1U) {
        const FitqRecord* sr = file->Find(r->sign_in);
        if (sr == nullptr || sr->kind != FitqKind::kSigns)
          throw std::runtime_error("missing sign_in tensor: " + r->sign_in);
        d_sign = static_cast<const std::uint32_t*>(
            upload_raw(sr->bits.offset, static_cast<std::size_t>(sr->bits.nbytes)));
      }
      auto desc = std::make_unique<FitqDflashMatDesc>();
      desc->streams = static_cast<const std::uint32_t*>(upload_raw(
          r->streams.offset, static_cast<std::size_t>(r->streams.nbytes)));
      desc->s_row = static_cast<const __half*>(
          upload_raw(r->s_row.offset, static_cast<std::size_t>(r->s_row.nbytes)));
      desc->sign_in = d_sign;
      desc->M = static_cast<std::uint32_t>(rows);
      desc->K = static_cast<std::uint32_t>(cols);
      desc->rot_in = r->rot_in;
      desc->W = static_cast<std::uint16_t>(ci->W);
      desc->code = static_cast<std::uint8_t>(r->code);
      desc->unit = static_cast<float>(r->unit);
      desc->c_shift = ci->CentreS8();
      void* handle = desc.get();
      ctx->mats.push_back(std::move(desc));
      return Dflash2::ExternalMat{handle};
    };

    Dflash2::ExternalModel model{};
    model.embd = JsonInt(cfg, "hidden_size");
    model.heads = JsonInt(cfg, "num_attention_heads");
    model.kv_heads = JsonInt(cfg, "num_key_value_heads");
    model.ff = JsonInt(cfg, "intermediate_size");
    model.layers = JsonInt(cfg, "num_hidden_layers");
    model.window = JsonInt(cfg, "sliding_window", 2048);
    model.eps = JsonFloat(cfg, "rms_norm_eps", 1e-6F);
    model.causal = JsonBool(cfg, "is_causal", false);
    model.softcap = JsonFloat(cfg, "final_logit_softcapping", 0.0F);
    if (const auto* rp = cfg.find("rope_parameters"); rp && rp->is_object())
      model.theta = JsonFloat(*rp, "rope_theta", 10000.0F);
    else
      model.theta = JsonFloat(cfg, "rope_theta", 10000.0F);

    model.block = JsonInt(*dc, "block_size", 8);
    model.conv_kernel = JsonInt(*dc, "conv_kernel_size", 2);
    model.conv_group = JsonInt(*dc, "conv_group_size", 16);
    model.rank = JsonInt(*dc, "selector_rank", 256);
    model.top_k = JsonInt(*dc, "selector_top_k", 16);
    model.mask = JsonInt(*dc, "mask_token_id", -1);
    if (const auto* tf = dc->find("target_feature"); tf && tf->is_string()) {
      if (tf->str() == "hc_mixed")
        model.feature = Dflash2::Feature::kMixedRead;
    }
    if (const auto* tl = dc->find("target_layer_ids"); tl && tl->is_array()) {
      for (const auto& item : tl->items()) {
        if (item.is_number())
          model.target_layers.push_back(
              static_cast<int>(std::llround(item.as_double())) + 1);
      }
    }

    const int head_dim = JsonInt(cfg, "head_dim", 128);
    const std::uint64_t E = static_cast<std::uint64_t>(model.embd);
    const std::uint64_t Q =
        static_cast<std::uint64_t>(model.heads) * static_cast<std::uint64_t>(head_dim);
    const std::uint64_t KV =
        static_cast<std::uint64_t>(model.kv_heads) * static_cast<std::uint64_t>(head_dim);
    const std::uint64_t FF = static_cast<std::uint64_t>(model.ff);
    const std::uint64_t conv_coef =
        4ULL * (E / static_cast<std::uint64_t>(model.conv_group));
    const std::uint64_t feat = 5ULL * E;

    model.fc = upload_packed("fc.weight", E, feat);
    model.enc_norm = upload_f32("hidden_norm.weight", E);
    model.out_norm = upload_f32("norm.weight", E);
    model.sel_hidden = upload_packed("candidate_selector.hidden_projection.weight",
                                     static_cast<std::uint64_t>(model.rank), E);
    model.pcb = upload_bf16_codebook("candidate_selector.predecessor_codebook",
                                     static_cast<std::uint64_t>(model.rank));
    model.scb = upload_bf16_codebook("candidate_selector.successor_codebook",
                                     static_cast<std::uint64_t>(model.rank));
    model.codebook_type = 30;  // GGML_TYPE_BF16

    if (model.layers != Dflash2::kLayers)
      throw std::runtime_error("unsupported FITQ DFlash2 layer count");
    for (int l = 0; l < Dflash2::kLayers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      auto& Y = model.layer[l];
      Y.attn_norm = upload_f32(p + "input_layernorm.weight", E);
      Y.ffn_norm = upload_f32(p + "post_attention_layernorm.weight", E);
      Y.q_norm = upload_f32(p + "self_attn.q_norm.weight",
                            static_cast<std::uint64_t>(head_dim));
      Y.k_norm = upload_f32(p + "self_attn.k_norm.weight",
                            static_cast<std::uint64_t>(head_dim));
      Y.wq = upload_packed(p + "self_attn.q_proj.weight", Q, E);
      Y.wk = upload_packed(p + "self_attn.k_proj.weight", KV, E);
      Y.wv = upload_packed(p + "self_attn.v_proj.weight", KV, E);
      Y.wo = upload_packed(p + "self_attn.o_proj.weight", E, Q);
      Y.wg = upload_packed(p + "mlp.gate_proj.weight", FF, E);
      Y.wu = upload_packed(p + "mlp.up_proj.weight", FF, E);
      Y.wd = upload_packed(p + "mlp.down_proj.weight", E, FF);
      Y.aconv_base = upload_f32(p + "attention_conv.base_kernel", 4ULL * E);
      Y.fconv_base = upload_f32(p + "mlp_conv.base_kernel", 4ULL * E);
      Y.aconv = upload_packed(p + "attention_conv.kernel_projection.weight",
                              conv_coef, E);
      Y.fconv = upload_packed(p + "mlp_conv.kernel_projection.weight",
                              conv_coef, E);
    }

    // Allocate compact activation rotation/A8 scratch (< 5 MiB total).
    const std::size_t max_k = static_cast<std::size_t>(std::max({feat, FF, Q, E}));
    const std::size_t act_i8_bytes = std::max<std::size_t>(
        static_cast<std::size_t>(rocm::kFitqDflashMaxMats) *
            rocm::kFitqDflashBatchRows * static_cast<std::size_t>(E),
        static_cast<std::size_t>(rocm::kFitqDflashBatchRows) * max_k);
    const std::size_t meta_elems =
        static_cast<std::size_t>(rocm::kFitqDflashMaxMats) *
        rocm::kFitqDflashBatchRows;
    const std::size_t rot_f32_elems =
        static_cast<std::size_t>(rocm::kFitqDflashBatchRows) * max_k;

    ctx->scratch.act_i8 = static_cast<std::int8_t*>(ctx->Alloc(act_i8_bytes));
    ctx->scratch.act_scale =
        static_cast<float*>(ctx->Alloc(meta_elems * sizeof(float)));
    ctx->scratch.act_sum =
        static_cast<std::int32_t*>(ctx->Alloc(meta_elems * sizeof(std::int32_t)));
    ctx->scratch.rot_f32 =
        static_cast<float*>(ctx->Alloc(rot_f32_elems * sizeof(float)));
    ctx->scratch.act_i8_bytes = act_i8_bytes;
    ctx->scratch.rot_f32_elems = rot_f32_elems;

    model.fingerprint_hex = file->Identity();
    model.scheme = "fitq-sha256-v1";
    model.weight_bytes = total_bytes;
    model.ctx = ctx.release();
    model.destroy = &DestroyFitqDflash2;
    model.gemv = &GemvFitqDflash2;
    *out = std::move(model);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = std::string("FITQ DFlash2 load failed: ") + e.what();
    out->ctx = nullptr;
    out->gemv = nullptr;
    return true;  // path was FITQ, propagate error
  }
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
