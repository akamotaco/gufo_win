#include "gemma4/dense.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "fitq/format.hpp"

namespace gufo::ext::gemma4_fitq {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t kTailMargin = 4096;

std::size_t AlignUp(std::size_t v) noexcept {
  return (v + kAlign - 1U) / kAlign * kAlign;
}

bool Fail(std::string* error, std::string msg) {
  if (error != nullptr)
    *error = std::move(msg);
  return false;
}

bool SupportedRotIn(std::uint32_t rot_in, std::uint32_t K) noexcept {
  switch (rot_in) {
    case 1U:
    case 64U:
    case 128U:
    case 256U:
      return (K & 255U) == 0U;
    case 512U:
    case 1024U:
    case 2048U:
    case 4096U:
      return (K & 255U) == 0U && (K % rot_in) == 0U;
    default:
      return false;
  }
}

bool SupportedRotOut(std::uint32_t rot_out) noexcept {
  return rot_out == 1U || rot_out == 64U || rot_out == 128U;
}

bool CheckMatrixRecord(const FitqFile& file, const std::string& name,
                       std::uint32_t expected_N, std::uint32_t expected_K,
                       bool required, bool* present_out = nullptr) {
  const FitqRecord* rec = file.Find(name);
  if (rec == nullptr) {
    if (present_out != nullptr)
      *present_out = false;
    return !required;
  }
  if (present_out != nullptr)
    *present_out = true;
  if (rec->kind != FitqKind::kPacked && rec->kind != FitqKind::kPlain8)
    return false;
  if (rec->shape.size() != 2 || rec->shape[0] != expected_N ||
      rec->shape[1] != expected_K) {
    return false;
  }
  if ((expected_N & 127U) != 0U || (expected_K & 255U) != 0U)
    return false;
  if (!SupportedRotIn(rec->rot_in, expected_K) ||
      !SupportedRotOut(rec->rot_out)) {
    return false;
  }
  if (rec->kind == FitqKind::kPacked) {
    const FitqCodeInfo* ci = CodeInfo(rec->code);
    if (ci == nullptr)
      return false;
    const std::uint64_t expected_streams =
        static_cast<std::uint64_t>(expected_N / 16U) * (expected_K / 16U) *
        static_cast<std::uint64_t>(ci->W) * 4ULL;
    if (rec->streams.nbytes != expected_streams)
      return false;
  } else {
    if (rec->u8.nbytes !=
        static_cast<std::uint64_t>(expected_N) * expected_K) {
      return false;
    }
  }
  if (rec->s_row.nbytes != static_cast<std::uint64_t>(expected_N) * 2ULL)
    return false;
  if (rec->rot_out > 1U &&
      rec->out_signs.nbytes != SignWords(expected_N) * 4ULL) {
    return false;
  }
  if (rec->rot_in > 1U) {
    const FitqRecord* sr = file.Find(rec->sign_in);
    if (sr == nullptr || sr->kind != FitqKind::kSigns ||
        sr->bits.nbytes != SignWords(expected_K) * 4ULL) {
      return false;
    }
  }
  return true;
}

struct SlabAllocator {
  const hip::WeightAllocator& placement;
  std::vector<void*>& allocations;
  std::size_t& resident_bytes;
  std::string* error;

  void* Alloc(std::size_t bytes, const std::string& what) {
    void* ptr = nullptr;
    const std::size_t alloc_bytes = bytes + kTailMargin;
    if (placement.Allocate(&ptr, alloc_bytes) != hipSuccess) {
      Fail(error, "FITQ dense device allocation failed for " + what + " (" +
                      std::to_string(bytes) + " bytes)");
      return nullptr;
    }
    allocations.push_back(ptr);
    resident_bytes += alloc_bytes;
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + bytes, 0,
                         kTailMargin, nullptr);
    return ptr;
  }
};

std::size_t MatrixPayloadBytes(const FitqRecord& rec) {
  std::size_t bytes = 0;
  if (rec.kind == FitqKind::kPacked) {
    bytes += AlignUp(static_cast<std::size_t>(rec.streams.nbytes));
  } else {
    bytes += AlignUp(static_cast<std::size_t>(rec.u8.nbytes));
  }
  bytes += AlignUp(static_cast<std::size_t>(rec.s_row.nbytes));
  if (rec.rot_out > 1U)
    bytes += AlignUp(static_cast<std::size_t>(rec.out_signs.nbytes));
  return bytes;
}

struct Plain8Fixup {
  void* dst{nullptr};
  std::uint32_t N{0};
  std::uint32_t K{0};
  std::size_t nbytes{0};
};

bool UploadMatrixIntoSlab(
    const FitqFile& file, hip::WeightUpload& stager, const std::string& name,
    std::uint32_t N, std::uint32_t K, std::uint8_t* slab_dev,
    std::size_t& slab_off,
    const std::unordered_map<std::string, const std::uint32_t*>& sign_map,
    std::vector<Plain8Fixup>& plain8_fixups, rocm::FitqDenseMatrix* out,
    std::string* error) {
  const FitqRecord* rec = file.Find(name);
  if (rec == nullptr)
    return Fail(error, "missing FITQ dense tensor: " + name);

  rocm::FitqDenseMatrix m{};
  m.N = N;
  m.K = K;
  m.rot_in = rec->rot_in;
  m.rot_out = rec->rot_out;

  if (rec->kind == FitqKind::kPacked) {
    const FitqCodeInfo* ci = CodeInfo(rec->code);
    if (ci == nullptr)
      return Fail(error, "unsupported FITQ code in " + name);
    m.is_plain8 = 0U;
    m.code = static_cast<std::uint8_t>(rec->code);
    m.W = static_cast<std::uint16_t>(ci->W);
    m.unit = static_cast<float>(rec->unit);
    m.c_shift = ci->CentreS8();

    const auto nbytes = static_cast<std::size_t>(rec->streams.nbytes);
    void* dst = slab_dev + slab_off;
    if (!stager.Copy(0, rec->streams.offset, nbytes, dst, error))
      return false;
    m.streams = static_cast<const std::uint32_t*>(dst);
    slab_off += AlignUp(nbytes);
  } else {
    m.is_plain8 = 1U;
    m.code = 0U;
    m.W = 0U;
    m.unit = 1.0F;
    m.c_shift = 0.0F;

    const auto nbytes = static_cast<std::size_t>(rec->u8.nbytes);
    void* dst = slab_dev + slab_off;
    if (!stager.Copy(0, rec->u8.offset, nbytes, dst, error))
      return false;
    plain8_fixups.push_back({dst, N, K, nbytes});
    m.plain8_s8 = static_cast<const std::int8_t*>(dst);
    slab_off += AlignUp(nbytes);
  }

  // s_row (FP16 [N])
  {
    const auto nbytes = static_cast<std::size_t>(rec->s_row.nbytes);
    void* dst = slab_dev + slab_off;
    if (!stager.Copy(0, rec->s_row.offset, nbytes, dst, error))
      return false;
    m.s_row = static_cast<const __half*>(dst);
    slab_off += AlignUp(nbytes);
  }

  // out_signs (optional)
  if (rec->rot_out > 1U) {
    const auto nbytes = static_cast<std::size_t>(rec->out_signs.nbytes);
    void* dst = slab_dev + slab_off;
    if (!stager.Copy(0, rec->out_signs.offset, nbytes, dst, error))
      return false;
    m.out_signs = static_cast<const std::uint32_t*>(dst);
    slab_off += AlignUp(nbytes);
  }

  // sign_in (optional, deduplicated across projections)
  if (rec->rot_in > 1U) {
    const auto it = sign_map.find(rec->sign_in);
    if (it == sign_map.end())
      return Fail(error, "missing uploaded sign_in vector: " + rec->sign_in);
    m.sign_in = it->second;
  }

  *out = m;
  return true;
}

}  // namespace

FitqGemma4Dense::~FitqGemma4Dense() {
  if (scratch_dev_ != nullptr)
    (void)hipFree(scratch_dev_);
  for (void* p : allocations_) {
    if (p != nullptr)
      (void)hipFree(p);
  }
}

bool FitqGemma4Dense::CanServe(const FitqFile& file,
                               const models::gemma4::Config& config) {
  if (config.HasExperts() || config.num_layers == 0U)
    return false;
  const std::uint32_t H = config.hidden_size;
  const std::uint32_t ffn = config.ffn_size;
  if ((H & 255U) != 0U || (ffn & 255U) != 0U)
    return false;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const std::string p = file.Names().layers + std::to_string(l) + ".";
    const std::uint32_t qd = config.QDim(l);
    const std::uint32_t kvd = config.KvDim(l);
    if (!CheckMatrixRecord(file, p + "self_attn.q_proj.weight", qd, H, true) ||
        !CheckMatrixRecord(file, p + "self_attn.k_proj.weight", kvd, H, true) ||
        !CheckMatrixRecord(file, p + "self_attn.v_proj.weight", kvd, H,
                           config.IsSliding(l)) ||
        !CheckMatrixRecord(file, p + "self_attn.o_proj.weight", H, qd, true) ||
        !CheckMatrixRecord(file, p + "mlp.gate_proj.weight", ffn, H, true) ||
        !CheckMatrixRecord(file, p + "mlp.up_proj.weight", ffn, H, true) ||
        !CheckMatrixRecord(file, p + "mlp.down_proj.weight", H, ffn, true)) {
      return false;
    }
  }
  return true;
}

std::shared_ptr<FitqGemma4Dense> FitqGemma4Dense::Create(
    const FitqFile& file, const models::gemma4::Config& config,
    std::uint32_t max_rows, const DenseAbliterateSpec* abliterate,
    std::string* error) {
  const bool prof = [] {
    const char* env = std::getenv("GUFO_FITQ_PROFILE");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }();
  const auto t0 = std::chrono::steady_clock::now();

  auto out = std::shared_ptr<FitqGemma4Dense>(new FitqGemma4Dense());
  out->layers_.resize(config.num_layers);

  const std::uint32_t H = config.hidden_size;
  const std::uint32_t ffn = config.ffn_size;

  // 1. Collect unique sign_in records and per-layer slab byte sizes.
  std::vector<std::string> sign_names;
  std::unordered_map<std::string, std::size_t> sign_offsets;
  std::size_t total_sign_bytes = 0;
  auto register_sign = [&](const FitqRecord* rec) {
    if (rec != nullptr && rec->rot_in > 1U &&
        sign_offsets.find(rec->sign_in) == sign_offsets.end()) {
      const FitqRecord* sr = file.Find(rec->sign_in);
      if (sr != nullptr) {
        sign_offsets[rec->sign_in] = total_sign_bytes;
        sign_names.push_back(rec->sign_in);
        total_sign_bytes += AlignUp(static_cast<std::size_t>(sr->bits.nbytes));
      }
    }
  };

  std::vector<std::size_t> layer_bytes(config.num_layers, 0);
  std::size_t total_weight_bytes = total_sign_bytes;
  std::uint32_t max_K = std::max(H, ffn);
  std::uint32_t max_N = std::max(H, ffn);

  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const std::string p = file.Names().layers + std::to_string(l) + ".";
    max_K = std::max(max_K, config.QDim(l));
    max_N = std::max(max_N, config.QDim(l));
    const char* names[7] = {
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",    "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    };
    for (int i = 0; i < 7; ++i) {
      const FitqRecord* rec = file.Find(p + names[i]);
      if (rec == nullptr) {
        if (i == 2 && !config.IsSliding(l))
          continue;
        Fail(error, "missing FITQ dense tensor: " + p + names[i]);
        return nullptr;
      }
      layer_bytes[l] += MatrixPayloadBytes(*rec);
      register_sign(rec);
    }
    total_weight_bytes += layer_bytes[l] + kTailMargin;
  }

  // Scratch sizing (per-256-block rotated A8 + G4LR tmp).
  std::uint32_t max_rank = 0;
  std::size_t ablate_bytes = 0;
  if (abliterate != nullptr) {
    out->lr_scale_ = abliterate->scale;
    for (const auto& e : abliterate->low_rank) {
      max_rank = std::max(max_rank, e.rank);
      ablate_bytes +=
          AlignUp(static_cast<std::size_t>(e.rows) * e.rank * sizeof(float)) +
          AlignUp(static_cast<std::size_t>(e.rank) * e.cols * sizeof(float));
    }
    if (abliterate->lam_attn != nullptr && abliterate->v_attn != nullptr) {
      for (std::uint32_t l = 0; l < config.num_layers; ++l) {
        if (l < abliterate->lam_attn->size() &&
            (*abliterate->lam_attn)[l] != 0.0F) {
          ablate_bytes += AlignUp(static_cast<std::size_t>(H) * sizeof(float));
        }
      }
    }
    if (abliterate->lam_mlp != nullptr && abliterate->v_mlp != nullptr) {
      for (std::uint32_t l = 0; l < config.num_layers; ++l) {
        if (l < abliterate->lam_mlp->size() &&
            (*abliterate->lam_mlp)[l] != 0.0F) {
          ablate_bytes += AlignUp(static_cast<std::size_t>(H) * sizeof(float));
        }
      }
    }
  }

  const std::uint32_t n_blocks_max = max_K >> 8;
  const std::size_t scratch_i8 =
      AlignUp(static_cast<std::size_t>(max_rows) * max_K);
  const std::size_t scratch_scale =
      AlignUp(static_cast<std::size_t>(max_rows) * n_blocks_max * sizeof(float));
  const std::size_t scratch_sum = AlignUp(
      static_cast<std::size_t>(max_rows) * n_blocks_max * sizeof(std::int32_t));
  const std::size_t scratch_lr =
      max_rank > 0U
          ? AlignUp(static_cast<std::size_t>(max_rows) * max_rank * sizeof(float))
          : 0U;
  // Enough for 2x split_k<=4 x 16 tokens x max_N (gate+up) or split_k<=8 for
  // any single projection (10.5 MiB on Gemma 4 31B).
  const std::size_t decode_part_floats =
      static_cast<std::size_t>(2U * 4U * 16U) * max_N;
  const std::size_t scratch_decode_part =
      AlignUp(decode_part_floats * sizeof(float));
  const std::size_t total_scratch = scratch_i8 + scratch_scale + scratch_sum +
                                    scratch_lr + scratch_decode_part;

  const hip::WeightAllocator placement(total_weight_bytes + ablate_bytes +
                                       total_scratch + kTailMargin * 4U);
  SlabAllocator alloc{placement, out->allocations_, out->resident_bytes_, error};
  auto stager = hip::WeightUpload::Create(file.Regions(), error);
  if (!stager)
    return nullptr;

  // 2. Upload all unique sign_in vectors in one small slab via async DMA.
  std::unordered_map<std::string, const std::uint32_t*> sign_dev;
  if (total_sign_bytes > 0U) {
    auto* sign_slab =
        static_cast<std::uint8_t*>(alloc.Alloc(total_sign_bytes, "sign_in"));
    if (sign_slab == nullptr)
      return nullptr;
    for (const std::string& sname : sign_names) {
      const FitqRecord* sr = file.Find(sname);
      const auto nbytes = static_cast<std::size_t>(sr->bits.nbytes);
      void* dst = sign_slab + sign_offsets[sname];
      if (!stager->Copy(0, sr->bits.offset, nbytes, dst, error))
        return nullptr;
      sign_dev[sname] = static_cast<const std::uint32_t*>(dst);
    }
  }

  // 3. Upload each layer's 6 or 7 dense projections directly into a per-layer
  //    device slab via pinned async DMA (native FITQ layout, zero CPU unrotate).
  std::vector<Plain8Fixup> plain8_fixups;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    auto* slab = static_cast<std::uint8_t*>(
        alloc.Alloc(layer_bytes[l], "FITQ dense layer " + std::to_string(l)));
    if (slab == nullptr)
      return nullptr;

    std::size_t off = 0;
    LayerData& ld = out->layers_[l];
    const std::string p = file.Names().layers + std::to_string(l) + ".";
    const std::uint32_t qd = config.QDim(l);
    const std::uint32_t kvd = config.KvDim(l);

    if (!UploadMatrixIntoSlab(file, *stager, p + "self_attn.q_proj.weight", qd,
                              H, slab, off, sign_dev, plain8_fixups, &ld.q,
                              error) ||
        !UploadMatrixIntoSlab(file, *stager, p + "self_attn.k_proj.weight", kvd,
                              H, slab, off, sign_dev, plain8_fixups, &ld.k,
                              error)) {
      return nullptr;
    }
    if (file.Find(p + "self_attn.v_proj.weight") != nullptr) {
      ld.has_v = true;
      if (!UploadMatrixIntoSlab(file, *stager, p + "self_attn.v_proj.weight",
                                kvd, H, slab, off, sign_dev, plain8_fixups,
                                &ld.v, error)) {
        return nullptr;
      }
    }
    if (!UploadMatrixIntoSlab(file, *stager, p + "self_attn.o_proj.weight", H,
                              qd, slab, off, sign_dev, plain8_fixups, &ld.o,
                              error) ||
        !UploadMatrixIntoSlab(file, *stager, p + "mlp.gate_proj.weight", ffn, H,
                              slab, off, sign_dev, plain8_fixups, &ld.gate,
                              error) ||
        !UploadMatrixIntoSlab(file, *stager, p + "mlp.up_proj.weight", ffn, H,
                              slab, off, sign_dev, plain8_fixups, &ld.up,
                              error) ||
        !UploadMatrixIntoSlab(file, *stager, p + "mlp.down_proj.weight", H, ffn,
                              slab, off, sign_dev, plain8_fixups, &ld.down,
                              error)) {
      return nullptr;
    }
    ld.qkv_shared_sign =
        (ld.q.rot_in == ld.k.rot_in && ld.q.sign_in == ld.k.sign_in &&
         (!ld.has_v ||
          (ld.v.rot_in == ld.q.rot_in && ld.v.sign_in == ld.q.sign_in)));
    ld.gate_up_shared_sign =
        (ld.gate.rot_in == ld.up.rot_in && ld.gate.sign_in == ld.up.sign_in);
  }
  if (!stager->Finish(error))
    return nullptr;

  // Repack raw row-major plain8 uint8 payloads to signed int8 16x16 tiles on
  // GPU (~35 ms total for 48 tensors, zero extra resident VRAM).
  if (!plain8_fixups.empty()) {
    std::size_t max_p8_bytes = 0;
    for (const Plain8Fixup& fx : plain8_fixups)
      max_p8_bytes = std::max(max_p8_bytes, fx.nbytes);
    void* tmp_p8 = nullptr;
    if (hip::AllocateDevice(&tmp_p8, max_p8_bytes) != hipSuccess) {
      Fail(error, "temp device allocation failed for plain8 16x16 tile repack");
      return nullptr;
    }
    bool ok = true;
    for (const Plain8Fixup& fx : plain8_fixups) {
      if (!rocm::FitqRepackPlain8Tiles16x16(fx.dst, tmp_p8, fx.N, fx.K,
                                            nullptr) ||
          hipMemcpyAsync(fx.dst, tmp_p8, fx.nbytes, hipMemcpyDeviceToDevice,
                         nullptr) != hipSuccess) {
        ok = false;
        break;
      }
    }
    if (ok && hipDeviceSynchronize() != hipSuccess)
      ok = false;
    (void)hipFree(tmp_p8);
    if (!ok) {
      Fail(error, "FitqRepackPlain8Tiles16x16 failed for plain8 dense tensor");
      return nullptr;
    }
  }

  // 4. Upload optional abliteration data (G4LR low-rank and/or G4AB vectors).
  if (ablate_bytes > 0U && abliterate != nullptr) {
    auto* ab_slab =
        static_cast<std::uint8_t*>(alloc.Alloc(ablate_bytes, "abliterate"));
    if (ab_slab == nullptr)
      return nullptr;
    std::size_t off = 0;
    for (const auto& e : abliterate->low_rank) {
      if (e.layer >= config.num_layers)
        continue;
      const std::size_t b_bytes =
          static_cast<std::size_t>(e.rows) * e.rank * sizeof(float);
      const std::size_t a_bytes =
          static_cast<std::size_t>(e.rank) * e.cols * sizeof(float);
      auto* b_dst = reinterpret_cast<float*>(ab_slab + off);
      if (hipMemcpy(b_dst, e.b, b_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        Fail(error, "hipMemcpy failed for G4LR B");
        return nullptr;
      }
      off += AlignUp(b_bytes);
      auto* a_dst = reinterpret_cast<float*>(ab_slab + off);
      if (hipMemcpy(a_dst, e.a, a_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        Fail(error, "hipMemcpy failed for G4LR A");
        return nullptr;
      }
      off += AlignUp(a_bytes);
      LayerData& ld = out->layers_[e.layer];
      LowRankDev& target = (e.target_kind == 0U) ? ld.attn_lr : ld.mlp_lr;
      target.a = a_dst;
      target.b = b_dst;
      target.rank = e.rank;
    }
    if (abliterate->lam_attn != nullptr && abliterate->v_attn != nullptr) {
      const std::size_t v_bytes = static_cast<std::size_t>(H) * sizeof(float);
      for (std::uint32_t l = 0; l < config.num_layers; ++l) {
        if (l < abliterate->lam_attn->size() &&
            (*abliterate->lam_attn)[l] != 0.0F) {
          auto* v_dst = reinterpret_cast<float*>(ab_slab + off);
          const float* src =
              abliterate->v_attn->data() + static_cast<std::size_t>(l) * H;
          if (hipMemcpy(v_dst, src, v_bytes, hipMemcpyHostToDevice) !=
              hipSuccess) {
            Fail(error, "hipMemcpy failed for G4AB attn vector");
            return nullptr;
          }
          off += AlignUp(v_bytes);
          out->layers_[l].attn_lam = (*abliterate->lam_attn)[l];
          out->layers_[l].attn_v = v_dst;
        }
      }
    }
    if (abliterate->lam_mlp != nullptr && abliterate->v_mlp != nullptr) {
      const std::size_t v_bytes = static_cast<std::size_t>(H) * sizeof(float);
      for (std::uint32_t l = 0; l < config.num_layers; ++l) {
        if (l < abliterate->lam_mlp->size() &&
            (*abliterate->lam_mlp)[l] != 0.0F) {
          auto* v_dst = reinterpret_cast<float*>(ab_slab + off);
          const float* src =
              abliterate->v_mlp->data() + static_cast<std::size_t>(l) * H;
          if (hipMemcpy(v_dst, src, v_bytes, hipMemcpyHostToDevice) !=
              hipSuccess) {
            Fail(error, "hipMemcpy failed for G4AB mlp vector");
            return nullptr;
          }
          off += AlignUp(v_bytes);
          out->layers_[l].mlp_lam = (*abliterate->lam_mlp)[l];
          out->layers_[l].mlp_v = v_dst;
        }
      }
    }
  }

  // 5. Allocate reusable per-256-block rotated activation scratch.
  if (hip::AllocateDevice(&out->scratch_dev_, total_scratch) != hipSuccess) {
    Fail(error, "FITQ dense scratch allocation failed (" +
                    std::to_string(total_scratch) + " bytes)");
    return nullptr;
  }
  out->resident_bytes_ += total_scratch;
  auto* sb = static_cast<std::uint8_t*>(out->scratch_dev_);
  out->scratch_.act_i8 = reinterpret_cast<std::int8_t*>(sb);
  out->scratch_.act_scale = reinterpret_cast<float*>(sb + scratch_i8);
  out->scratch_.act_sum =
      reinterpret_cast<std::int32_t*>(sb + scratch_i8 + scratch_scale);
  out->scratch_.lr_tmp =
      max_rank > 0U
          ? reinterpret_cast<float*>(sb + scratch_i8 + scratch_scale +
                                     scratch_sum)
          : nullptr;
  out->scratch_.decode_part = reinterpret_cast<float*>(
      sb + scratch_i8 + scratch_scale + scratch_sum + scratch_lr);
  out->scratch_.decode_part_floats = decode_part_floats;
  out->scratch_.max_rows = max_rows;
  out->scratch_.max_K = max_K;
  out->scratch_.max_rank = max_rank;

  if (prof) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::fprintf(stderr,
                 "[FITQ-LOAD] Native GPU dense (%u layers, %.2f GiB): %.1f ms\n",
                 config.num_layers,
                 static_cast<double>(out->resident_bytes_) /
                     (1024.0 * 1024.0 * 1024.0),
                 ms);
  }
  return out;
}

void FitqGemma4Dense::ProjectQkv(std::uint32_t layer, const float* x_f32,
                                 const void* x_half, bool use_half,
                                 std::uint32_t n, float* q_out, float* k_out,
                                 float* v_out, hipStream_t stream) {
  const LayerData& ld = layers_[layer];
  const auto* xh = static_cast<const __half*>(x_half);
  if (!rocm::FitqDenseRotateQuantizeBlock256(x_f32, xh, use_half, ld.q.sign_in,
                                             n, ld.q.K, ld.q.rot_in, scratch_,
                                             stream)) {
    throw std::runtime_error("FITQ dense QKV input rotation failed");
  }
  if (!rocm::FitqDenseProject(ld.q, scratch_, n, q_out, stream))
    throw std::runtime_error("FITQ dense Q projection failed");

  if (!ld.qkv_shared_sign) {
    if (!rocm::FitqDenseRotateQuantizeBlock256(x_f32, xh, use_half,
                                               ld.k.sign_in, n, ld.k.K,
                                               ld.k.rot_in, scratch_, stream)) {
      throw std::runtime_error("FITQ dense K input rotation failed");
    }
  }
  if (!rocm::FitqDenseProject(ld.k, scratch_, n, k_out, stream))
    throw std::runtime_error("FITQ dense K projection failed");

  if (ld.has_v) {
    if (!ld.qkv_shared_sign) {
      if (!rocm::FitqDenseRotateQuantizeBlock256(
              x_f32, xh, use_half, ld.v.sign_in, n, ld.v.K, ld.v.rot_in,
              scratch_, stream)) {
        throw std::runtime_error("FITQ dense V input rotation failed");
      }
    }
    if (!rocm::FitqDenseProject(ld.v, scratch_, n, v_out, stream))
      throw std::runtime_error("FITQ dense V projection failed");
  }
}

void FitqGemma4Dense::ProjectAttnOut(std::uint32_t layer, const float* x_f32,
                                     const void* x_half, bool use_half,
                                     std::uint32_t n, float* y_out,
                                     hipStream_t stream) {
  const LayerData& ld = layers_[layer];
  const auto* xh = static_cast<const __half*>(x_half);
  if (!rocm::FitqDenseRotateQuantizeBlock256(x_f32, xh, use_half, ld.o.sign_in,
                                             n, ld.o.K, ld.o.rot_in, scratch_,
                                             stream)) {
    throw std::runtime_error("FITQ dense O input rotation failed");
  }
  if (!rocm::FitqDenseProject(ld.o, scratch_, n, y_out, stream))
    throw std::runtime_error("FITQ dense O projection failed");
  if (ld.attn_v != nullptr && ld.attn_lam != 0.0F) {
    if (!rocm::FitqHouseholderRowsF32(y_out, n, ld.o.N, ld.attn_v, ld.attn_lam,
                                      stream)) {
      throw std::runtime_error("FITQ dense O abliteration failed");
    }
  }
  if (ld.attn_lr.rank > 0U) {
    if (!rocm::FitqAddLowRank(x_f32, xh, use_half, ld.attn_lr.a, ld.attn_lr.b,
                              lr_scale_, n, ld.o.K, ld.o.N, ld.attn_lr.rank,
                              scratch_.lr_tmp, y_out, stream)) {
      throw std::runtime_error("FITQ dense O low-rank delta failed");
    }
  }
}

void FitqGemma4Dense::ProjectFfnGateUpGeGlu(std::uint32_t layer,
                                            const float* x_f32,
                                            const void* x_half, bool use_half,
                                            std::uint32_t n, float* out_f32,
                                            void* out_half,
                                            hipStream_t stream) {
  const LayerData& ld = layers_[layer];
  const auto* xh = static_cast<const __half*>(x_half);
  if (!rocm::FitqDenseRotateQuantizeBlock256(
          x_f32, xh, use_half, ld.gate.sign_in, n, ld.gate.K, ld.gate.rot_in,
          scratch_, stream)) {
    throw std::runtime_error("FITQ dense gate/up input rotation failed");
  }
  if (!ld.gate_up_shared_sign) {
    throw std::runtime_error(
        "FITQ dense gate/up with distinct sign_in vectors is unsupported");
  }
  if (!rocm::FitqDenseGateUpGeGlu(ld.gate, ld.up, scratch_, n, out_f32,
                                  static_cast<__half*>(out_half), stream)) {
    throw std::runtime_error("FITQ dense gate/up GeGLU failed");
  }
}

void FitqGemma4Dense::ProjectFfnDown(std::uint32_t layer, const float* x_f32,
                                     const void* x_half, bool use_half,
                                     std::uint32_t n, float* y_out,
                                     hipStream_t stream) {
  const LayerData& ld = layers_[layer];
  const auto* xh = static_cast<const __half*>(x_half);
  if (!rocm::FitqDenseRotateQuantizeBlock256(
          x_f32, xh, use_half, ld.down.sign_in, n, ld.down.K, ld.down.rot_in,
          scratch_, stream)) {
    throw std::runtime_error("FITQ dense down input rotation failed");
  }
  if (!rocm::FitqDenseProject(ld.down, scratch_, n, y_out, stream))
    throw std::runtime_error("FITQ dense down projection failed");
  if (ld.mlp_v != nullptr && ld.mlp_lam != 0.0F) {
    if (!rocm::FitqHouseholderRowsF32(y_out, n, ld.down.N, ld.mlp_v, ld.mlp_lam,
                                      stream)) {
      throw std::runtime_error("FITQ dense down abliteration failed");
    }
  }
  if (ld.mlp_lr.rank > 0U) {
    if (!rocm::FitqAddLowRank(x_f32, xh, use_half, ld.mlp_lr.a, ld.mlp_lr.b,
                              lr_scale_, n, ld.down.K, ld.down.N,
                              ld.mlp_lr.rank, scratch_.lr_tmp, y_out, stream)) {
      throw std::runtime_error("FITQ dense down low-rank delta failed");
    }
  }
}

}  // namespace gufo::ext::gemma4_fitq
