#include "flash_next/weight_source.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <gufo/ext/families/qwen/models/flash_next/ngram.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "fitq/container.hpp"
#include "fitq/format.hpp"
#include "fitq/rocm/fitq.hpp"
#include "flash_next/bind.hpp"
#include "flash_next/device_format.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {
namespace {

namespace qx = ::gufo::ext::qwen::qwen4exp;
using ::gufo::models::qwen4exp::MtpWeights;
using ::gufo::models::qwen4exp::NgramTable;

constexpr std::size_t kTailMargin = 4096;

bool ReadExactAt(platform::PlatformFile file, std::uint64_t offset, void* dst,
                 std::size_t nbytes) noexcept {
  auto* out = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
  std::error_code ec;
  while (done < nbytes) {
    const std::size_t n =
        platform::ReadAt(file, offset + done, out + done, nbytes - done, ec);
    if (n == 0 && ec == std::errc::interrupted)
      continue;
    if (n == 0)
      return false;
    done += n;
  }
  return true;
}

class FitqWeightSource final : public qx::WeightSource {
public:
  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    return IsFlashNextFitq(model_path);
  }

  [[nodiscard]] std::uint32_t NativeContextLength(
      const std::string& model_path) const override {
    return FitqContextLength(model_path);
  }

  [[nodiscard]] std::string MtpPath(
      const std::string& model_path,
      const std::string& requested) const override {
    (void)model_path;
    return requested;
  }

  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    if (!mtp_path.empty()) {
      if (error != nullptr)
        *error = "Qwen3.8-Flash-Next FITQ omits built-in MTP; omit --mtp-model";
      return false;
    }
    if (const char* env = std::getenv("GUFO_FITQ_PROFILE");
        env != nullptr && env[0] != '\0' && env[0] != '0')
      prof_load_ = true;
    const auto t0 = std::chrono::steady_clock::now();
    file_ = FitqFile::Open(model_path, error);
    if (prof_load_) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      std::fprintf(stderr, "[FITQ-LOAD] Open: %.1f ms\n", ms);
    }
    return file_ != nullptr;
  }

  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    const auto t0 = std::chrono::steady_clock::now();
    auto bound =
        qwen38_flash_next_fitq::BindTrunk(*file_, host_, &ngram_, error);
    if (prof_load_) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      std::fprintf(stderr, "[FITQ-LOAD] BindTrunk (dense FWHT+Q8_0): %.1f ms\n", ms);
    }
    if (!bound)
      return false;
    *weights = std::move(*bound);
    return true;
  }

  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    (void)trunk;
    (void)mtp;
    if (error != nullptr)
      *error = "FITQ checkpoint has no built-in MTP block";
    return false;
  }

  std::unique_ptr<::gufo::tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    return ::gufo::tokenization::QwenTokenizer::CreateFromTokenizerJson(
        file_->ReadSidecarText("tokenizer.json"), config.vocab_size, error);
  }

  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    const Config& c = weights.config;
    if (ngram_.shards.empty() || ngram_.row_dim != c.ple_head_dim) {
      if (error != nullptr)
        *error = "FITQ n-gram table is missing or mismatched";
      return nullptr;
    }
    const std::uint32_t dim = ngram_.row_dim;
    const std::size_t row_bytes = 2U + dim;
    auto shards = ngram_.shards;
    auto starts = ngram_.shard_starts;
    auto reader = [shards = std::move(shards), starts = std::move(starts), dim](
                      platform::PlatformFile file, std::uint32_t row,
                      std::uint8_t* dst, std::size_t rb) -> bool {
      if (rb < 2U + dim)
        return false;
      const auto it = std::upper_bound(starts.begin(), starts.end(),
                                       static_cast<std::uint64_t>(row));
      if (it == starts.begin() || it == starts.end())
        return false;
      const std::size_t s = static_cast<std::size_t>((it - starts.begin()) - 1);
      const std::uint64_t local = static_cast<std::uint64_t>(row) - starts[s];
      const FitqNgramShard& sh = shards[s];
      if (local >= sh.rows)
        return false;
      return ReadExactAt(file, sh.scale_offset + 2ULL * local, dst, 2U) &&
             ReadExactAt(file,
                         sh.u8_offset + static_cast<std::uint64_t>(dim) * local,
                         dst + 2U, dim);
    };
    auto decoder = [dim](const std::uint8_t* src, std::uint32_t row,
                         float* dst) {
      (void)row;
      std::uint16_t bits = 0;
      std::memcpy(&bits, src, 2);
      const float sc = HalfToFloat(bits);
      for (std::uint32_t i = 0; i < dim; ++i)
        dst[i] = sc * static_cast<float>(static_cast<int>(src[2U + i]) - 128);
    };
    const std::uint64_t table_start =
        std::min(ngram_.shards.front().scale_offset,
                 ngram_.shards.front().u8_offset);
    return NgramTable::OpenEncoded(file_->FileHandle(), table_start,
                                   ngram_.total_rows, dim, row_bytes,
                                   std::move(decoder), error,
                                   std::move(reader));
  }

  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions(
      bool mtp) const override {
    (void)mtp;
    return file_->Regions();
  }

  void UploadDone(bool measuring) override {
    if (prof_load_ && !measuring) {
      std::fprintf(stderr, "[FITQ-LOAD] Upload (FITQ experts, %zu stacks): %.1f ms\n",
                   upload_stacks_, upload_ms_);
    }
    // Free temporary host Q8_0 buffers once the uploading walk completes.
    if (!measuring)
      host_.ReleaseBuffers();
  }

  qx::Tensor Upload(const TensorRef& t, const qx::UploadHint& hint,
                    qx::UploadContext& up) override;

  [[nodiscard]] std::string Identity() const override {
    std::string id = file_->Identity();
    if (const char* ab = std::getenv("GUFO_FITQ_ABLITERATE");
        ab != nullptr && ab[0] != '\0') {
      std::error_code ec;
      const auto p = std::filesystem::path(ab);
      const auto sz = std::filesystem::file_size(p, ec);
      id += "+ab:" + p.filename().string() + ":" + std::to_string(ec ? 0ULL : sz);
    }
    if (const char* lr = std::getenv("GUFO_FITQ_LM_HEAD_LORA");
        lr != nullptr && lr[0] != '\0') {
      std::error_code ec;
      const auto p = std::filesystem::path(lr);
      const auto sz = std::filesystem::file_size(p, ec);
      const char* s = std::getenv("GUFO_FITQ_LM_HEAD_LORA_STRENGTH");
      const char* ls = std::getenv("GUFO_FITQ_LM_HEAD_LORA_LATIN_SCALE");
      id += "+lr:" + p.filename().string() + ":" +
            std::to_string(ec ? 0ULL : sz) + ":" +
            ((s != nullptr && s[0] != '\0') ? s : "1.0") + ":" +
            ((ls != nullptr && ls[0] != '\0') ? ls : "0.0");
    }
    return id;
  }
  [[nodiscard]] std::string ModelName() const override {
    return "Qwen3.8 Flash Next (FITQ)";
  }
  [[nodiscard]] std::string VisionPath(
      const std::string& model_path) const override {
    std::filesystem::path dir;
    if (ResolveFitqPath(model_path, &dir, nullptr))
      return (dir / "config.json").string();
    return model_path;
  }
  [[nodiscard]] std::uint32_t PreferredPrefillChunk() const override {
    return 4096U;
  }

private:
  std::unique_ptr<FitqFile> file_;
  HostTensors host_;
  FitqNgramRef ngram_;
  std::deque<DeviceFormat> formats_;
  bool prof_load_{false};
  double upload_ms_{0.0};
  std::size_t upload_stacks_{0};
};

qx::Tensor FitqWeightSource::Upload(const TensorRef& t,
                                    const qx::UploadHint& hint,
                                    qx::UploadContext& up) {
  (void)hint;
  const FitqStackRef* ref_ptr = RefOf(t);
  if (ref_ptr == nullptr) {
    up.Fail("tensor " + std::string(t.name) + " carries no FITQ state");
    return {};
  }
  const FitqStackRef& ref = *ref_ptr;
  if (ref.is_up_alias) {
    void* dummy = nullptr;
    if (!up.Allocate(&dummy, 64)) {
      up.Fail("device allocation failed for FITQ up alias");
      return {};
    }
    if (up.Measuring())
      return {};
    const DeviceFormat& fmt = formats_.emplace_back(DeviceFormat{{}, true, {}});
    return qx::Tensor(dummy, core::GgmlType::kI32, ref.K, ref.N,
                      static_cast<std::uint32_t>(t.experts), &fmt);
  }

  const std::size_t E = ref.parts.size();
  std::size_t total_stream_bytes = 0;
  std::vector<rocm::FitqExpertDesc> descs(E);
  for (std::size_t e = 0; e < E; ++e) {
    const auto& p = ref.parts[e];
    const FitqCodeInfo* ci = CodeInfo(p.code);
    if (ci == nullptr || (p.streams_bytes % 4ULL) != 0ULL) {
      up.Fail("invalid FITQ expert stream in " + std::string(t.name));
      return {};
    }
    descs[e].stream_word_offset = total_stream_bytes / 4ULL;
    descs[e].unit = static_cast<float>(p.unit);
    descs[e].c_shift = ci->CentreS8();
    descs[e].code = static_cast<std::uint8_t>(p.code);
    descs[e].xor80 = ci->xor80 ? 1U : 0U;
    descs[e].W = static_cast<std::uint16_t>(ci->W);
    total_stream_bytes += static_cast<std::size_t>(p.streams_bytes);
  }

  const std::size_t s_row_each = static_cast<std::size_t>(ref.N) * 2U;
  const std::size_t s_row_bytes = E * s_row_each;
  const std::size_t out_signs_each =
      ref.rot_out > 1U ? SignWords(ref.N) * 4U : 0U;
  const std::size_t out_signs_bytes = E * out_signs_each;
  const std::size_t sign_in_each = ref.rot_in > 1U ? SignWords(ref.K) * 4U : 0U;
  const std::size_t sign_in_bytes =
      (ref.shared_sign_in ? 1U : E) * sign_in_each;
  const std::size_t desc_bytes = E * sizeof(rocm::FitqExpertDesc);

  void* d_streams = nullptr;
  void* d_srow = nullptr;
  void* d_out_signs = nullptr;
  void* d_sign_in = nullptr;
  void* d_descs = nullptr;

  if (!up.Allocate(&d_streams, total_stream_bytes + kTailMargin) ||
      !up.Allocate(&d_srow, s_row_bytes + kTailMargin) ||
      (out_signs_bytes > 0 &&
       !up.Allocate(&d_out_signs, out_signs_bytes + kTailMargin)) ||
      (sign_in_bytes > 0 &&
       !up.Allocate(&d_sign_in, sign_in_bytes + kTailMargin)) ||
      !up.Allocate(&d_descs, desc_bytes + 64)) {
    up.Fail("device allocation failed for FITQ stack " + std::string(t.name));
    return {};
  }
  if (up.Measuring())
    return {};

  const auto t_up0 = std::chrono::steady_clock::now();
  auto* streams_dst = static_cast<std::uint8_t*>(d_streams);

  // Sort experts by ascending file offset so SSD reads are sequential rather
  // than jumping ~250 MB across code-type groups.
  std::vector<std::size_t> order(E);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return ref.parts[a].streams_offset < ref.parts[b].streams_offset;
  });

  // Queue only the large (1.0-1.6 MB) packed streams through the async upload
  // stager in ascending file order, without draining the pipeline per stack.
  for (std::size_t idx = 0; idx < E; ++idx) {
    const std::size_t e = order[idx];
    const auto& p = ref.parts[e];
    const std::size_t dst_off =
        static_cast<std::size_t>(descs[e].stream_word_offset) * 4U;
    if (!up.CopyFromRegion(0, p.streams_offset,
                           static_cast<std::size_t>(p.streams_bytes),
                           streams_dst + dst_off)) {
      up.Fail("upload failed for expert " + std::to_string(e) + " of " +
              std::string(t.name));
      return {};
    }
  }

  // Batch small per-expert metadata (s_row ~2.5 KB, out_signs ~160 B, sign_in
  // ~80 B) into contiguous host staging buffers read in ascending offset order
  // and upload in single bulk hipMemcpy calls instead of ~150K tiny stager jobs.
  std::vector<std::uint8_t> srow_host(s_row_bytes);
  std::vector<std::uint8_t> os_host(out_signs_bytes);
  std::vector<std::uint8_t> si_host(sign_in_bytes);
  std::vector<std::uint8_t> tmp_pair;
  std::string rerr;

  if (sign_in_bytes > 0 && ref.shared_sign_in) {
    if (!file_->ReadBytes(ref.shared_sign_in_offset, sign_in_each,
                          si_host.data(), &rerr)) {
      up.Fail("read failed for shared sign_in of " + std::string(t.name) + ": " +
              rerr);
      return {};
    }
  }
  for (std::size_t idx = 0; idx < E; ++idx) {
    const std::size_t e = order[idx];
    const auto& p = ref.parts[e];
    bool coalesced = false;
    if (out_signs_each > 0) {
      const std::uint64_t lo = std::min(p.out_signs_offset, p.s_row_offset);
      const std::uint64_t hi = std::max(p.out_signs_offset + out_signs_each,
                                        p.s_row_offset + s_row_each);
      if (hi - lo <= 8192ULL) {
        tmp_pair.resize(static_cast<std::size_t>(hi - lo));
        if (!file_->ReadBytes(lo, tmp_pair.size(), tmp_pair.data(), &rerr)) {
          up.Fail("metadata read failed for expert " + std::to_string(e) +
                  " of " + std::string(t.name) + ": " + rerr);
          return {};
        }
        std::memcpy(os_host.data() + e * out_signs_each,
                    tmp_pair.data() + (p.out_signs_offset - lo), out_signs_each);
        std::memcpy(srow_host.data() + e * s_row_each,
                    tmp_pair.data() + (p.s_row_offset - lo), s_row_each);
        coalesced = true;
      }
    }
    if (!coalesced) {
      if (!file_->ReadBytes(p.s_row_offset, s_row_each,
                            srow_host.data() + e * s_row_each, &rerr) ||
          (out_signs_each > 0 &&
           !file_->ReadBytes(p.out_signs_offset, out_signs_each,
                             os_host.data() + e * out_signs_each, &rerr))) {
        up.Fail("metadata read failed for expert " + std::to_string(e) +
                " of " + std::string(t.name) + ": " + rerr);
        return {};
      }
    }
    if (sign_in_each > 0 && !ref.shared_sign_in) {
      if (!file_->ReadBytes(p.sign_in_offset, sign_in_each,
                            si_host.data() + e * sign_in_each, &rerr)) {
        up.Fail("sign_in read failed for expert " + std::to_string(e) + " of " +
                std::string(t.name) + ": " + rerr);
        return {};
      }
    }
  }

  if (hipMemcpy(d_srow, srow_host.data(), s_row_bytes, hipMemcpyHostToDevice) !=
          hipSuccess ||
      (out_signs_bytes > 0 &&
       hipMemcpy(d_out_signs, os_host.data(), out_signs_bytes,
                 hipMemcpyHostToDevice) != hipSuccess) ||
      (sign_in_bytes > 0 &&
       hipMemcpy(d_sign_in, si_host.data(), sign_in_bytes,
                 hipMemcpyHostToDevice) != hipSuccess) ||
      hipMemcpy(d_descs, descs.data(), desc_bytes, hipMemcpyHostToDevice) !=
          hipSuccess) {
    up.Fail("metadata upload failed for " + std::string(t.name));
    return {};
  }

  rocm::FitqExpertStack st;
  st.streams = static_cast<const std::uint32_t*>(d_streams);
  st.s_row = static_cast<const __half*>(d_srow);
  st.out_signs = static_cast<const std::uint32_t*>(d_out_signs);
  st.sign_in = static_cast<const std::uint32_t*>(d_sign_in);
  st.descs = static_cast<const rocm::FitqExpertDesc*>(d_descs);
  st.N = ref.N;
  st.K = ref.K;
  st.experts = static_cast<std::uint32_t>(E);
  st.rot_in = ref.rot_in;
  st.rot_out = ref.rot_out;
  st.shared_sign_in = ref.shared_sign_in;
  st.fused_gate_up = ref.fused_gate_up;

  std::vector<std::uint8_t> host_codes(E);
  for (std::size_t e = 0; e < E; ++e)
    host_codes[e] = descs[e].code;
  const DeviceFormat& fmt =
      formats_.emplace_back(DeviceFormat{st, false, std::move(host_codes)});
  if (prof_load_) {
    upload_ms_ += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t_up0)
                      .count();
    upload_stacks_ += 1;
  }
  const std::uint32_t logical_rows = ref.fused_gate_up ? (ref.N >> 1) : ref.N;
  return qx::Tensor(d_streams, core::GgmlType::kI32, ref.K, logical_rows,
                    static_cast<std::uint32_t>(E), &fmt);
}

}  // namespace

std::unique_ptr<::gufo::ext::qwen::qwen4exp::WeightSource>
CreateFitqWeightSource() {
  return std::make_unique<FitqWeightSource>();
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
