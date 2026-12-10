// CPU unit tests for Gemma 4 FITQ format primitives, packed/plain8/int8row
// Q8_0 unrotation, and (when GUFO_GEMMA4_FITQ_MODEL is set) real config +
// tokenizer parity checks.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "fitq/container.hpp"
#include "fitq/format.hpp"
#include "fitq/reference.hpp"
#include "gemma4/config_json.hpp"
#include "gemma4/tokenizer_json.hpp"

namespace {

using namespace gufo::ext::gemma4_fitq;

std::uint32_t RngNext(std::uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

void DequantizeQ8_0(const std::uint8_t* src, std::uint32_t rows,
                    std::uint32_t cols, float* dst) {
  const std::size_t row_bytes = (cols / 32U) * 34U;
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t b = 0; b < cols / 32U; ++b) {
      const std::uint8_t* blk = src + static_cast<std::size_t>(r) * row_bytes +
                                static_cast<std::size_t>(b) * 34U;
      std::uint16_t dh = 0;
      std::memcpy(&dh, blk, 2);
      const float d = HalfToFloat(dh);
      for (int i = 0; i < 32; ++i) {
        const auto q = static_cast<std::int8_t>(blk[2 + i]);
        dst[static_cast<std::size_t>(r) * cols + b * 32U + i] =
            d * static_cast<float>(q);
      }
    }
  }
}

bool TestFwhtInvolution() {
  std::uint32_t rng = 0x12345U;
  for (std::uint32_t blk : {64U, 128U, 256U}) {
    const std::uint32_t n = blk * 3U;
    std::vector<double> orig(n);
    for (double& v : orig)
      v = (static_cast<double>(RngNext(rng) & 0xFFFFU) / 32768.0 - 1.0) * 2.0;
    std::vector<double> buf = orig;
    FwhtBlocks(buf.data(), n, blk);
    FwhtBlocks(buf.data(), n, blk);
    double max_err = 0.0;
    for (std::uint32_t i = 0; i < n; ++i)
      max_err = std::max(max_err, std::fabs(buf[i] - orig[i]));
    if (max_err > 1e-12) {
      std::fprintf(stderr, "FAIL FWHT involution blk=%u err=%g\n", blk, max_err);
      return false;
    }
  }
  return true;
}

bool TestUnrotateQ8_0() {
  std::uint32_t rng = 0x54321U;
  constexpr std::uint32_t N = 128;
  constexpr std::uint32_t K = 256;

  // Test plain8 -> Q8_0 (rot_in=256, rot_out=64)
  std::vector<std::uint8_t> u8(N * K);
  for (auto& v : u8) v = static_cast<std::uint8_t>(RngNext(rng) & 0xFFU);
  std::vector<std::uint16_t> s_row(N);
  for (auto& sr : s_row) sr = FloatToHalf(0.015F);
  std::vector<std::uint32_t> sign_in(SignWords(K));
  for (auto& w : sign_in) w = RngNext(rng);
  std::vector<std::uint32_t> sign_out(SignWords(N));
  for (auto& w : sign_out) w = RngNext(rng);

  std::vector<float> rot_f32(N * K);
  DecodePlain8Rotated(u8.data(), s_row.data(), N, K, rot_f32.data());
  std::vector<float> ref_f32(N * K);
  UnrotateMatrixF64(rot_f32.data(), N, K, sign_in.data(), 256U, sign_out.data(),
                    64U, ref_f32.data());
  std::vector<std::uint8_t> q8(N * (K / 32U) * 34U);
  UnrotatePlain8ToQ8_0(u8.data(), s_row.data(), N, K, sign_in.data(), 256U,
                       sign_out.data(), 64U, q8.data());
  std::vector<float> got_f32(N * K);
  DequantizeQ8_0(q8.data(), N, K, got_f32.data());
  double me = 0.0, mr = 0.0;
  for (std::size_t i = 0; i < ref_f32.size(); ++i) {
    me = std::max<double>(me, std::fabs(got_f32[i] - ref_f32[i]));
    mr = std::max<double>(mr, std::fabs(ref_f32[i]));
  }
  const double rel_p8 = me / std::max(1e-9, mr);
  std::printf("[FORMAT] plain8->Q8_0 rel_err=%.6f\n", rel_p8);
  if (rel_p8 > 0.01) {
    std::fprintf(stderr, "FAIL plain8->Q8_0 rel_err=%g\n", rel_p8);
    return false;
  }

  // Test packed (t6) -> Q8_0 (rot_in=256, rot_out=64)
  const FitqCodeInfo* ci = CodeInfo(FitqCode::kT6);
  std::vector<std::uint32_t> streams((N / 16U) * (K / 16U) * ci->W);
  for (auto& w : streams) w = RngNext(rng);
  DecodePackedRotated(*ci, streams.data(), 0.02, s_row.data(), N, K,
                      rot_f32.data());
  UnrotateMatrixF64(rot_f32.data(), N, K, sign_in.data(), 256U, sign_out.data(),
                    64U, ref_f32.data());
  UnrotatePackedToQ8_0(*ci, streams.data(), 0.02, s_row.data(), N, K,
                       sign_in.data(), 256U, sign_out.data(), 64U, q8.data());
  DequantizeQ8_0(q8.data(), N, K, got_f32.data());
  me = 0.0;
  mr = 0.0;
  for (std::size_t i = 0; i < ref_f32.size(); ++i) {
    me = std::max<double>(me, std::fabs(got_f32[i] - ref_f32[i]));
    mr = std::max<double>(mr, std::fabs(ref_f32[i]));
  }
  const double rel_t6 = me / std::max(1e-9, mr);
  std::printf("[FORMAT] packed(t6)->Q8_0 rel_err=%.6f\n", rel_t6);
  if (rel_t6 > 0.01) {
    std::fprintf(stderr, "FAIL packed(t6)->Q8_0 rel_err=%g\n", rel_t6);
    return false;
  }

  // Test left-side Householder/orthogonal projection on both plain8 and packed
  // (lam=1.0 orthogonalizes v^T W' == 0; lam=2.0 reflects v^T W' == -v^T W).
  std::vector<float> v(N);
  double vnorm2 = 0.0;
  for (std::uint32_t r = 0; r < N; ++r) {
    v[r] = static_cast<float>(static_cast<double>(RngNext(rng) & 0xFFFFU) /
                                  32768.0 -
                              1.0);
    vnorm2 += static_cast<double>(v[r]) * v[r];
  }
  const float inv_vnorm = static_cast<float>(1.0 / std::sqrt(vnorm2));
  for (float& x : v)
    x *= inv_vnorm;

  auto check_ablate = [&](const char* tag, const std::vector<float>& w_base,
                          const std::vector<std::uint8_t>& q8_ab,
                          float lam) -> bool {
    std::vector<float> w_ab(N * K);
    DequantizeQ8_0(q8_ab.data(), N, K, w_ab.data());
    double max_err = 0.0, max_ref = 0.0;
    for (std::uint32_t c = 0; c < K; ++c) {
      double dot_base = 0.0, dot_ab = 0.0;
      for (std::uint32_t r = 0; r < N; ++r) {
        dot_base += static_cast<double>(v[r]) * w_base[r * K + c];
        dot_ab += static_cast<double>(v[r]) * w_ab[r * K + c];
      }
      const double expected = (1.0 - static_cast<double>(lam)) * dot_base;
      max_err = std::max(max_err, std::fabs(dot_ab - expected));
      max_ref = std::max(max_ref, std::fabs(dot_base));
    }
    const double rel = max_err / std::max(1e-9, max_ref);
    std::printf("[FORMAT] %s left_ablate(lam=%.1f) rel_err=%.6f\n", tag, lam,
                rel);
    if (rel > 0.02) {
      std::fprintf(stderr, "FAIL %s left_ablate(lam=%.1f) rel_err=%g\n", tag,
                   lam, rel);
      return false;
    }
    return true;
  };

  // plain8 base
  DecodePlain8Rotated(u8.data(), s_row.data(), N, K, rot_f32.data());
  UnrotateMatrixF64(rot_f32.data(), N, K, sign_in.data(), 256U, sign_out.data(),
                    64U, ref_f32.data());
  for (float lam : {1.0F, 2.0F}) {
    UnrotatePlain8ToQ8_0(u8.data(), s_row.data(), N, K, sign_in.data(), 256U,
                         sign_out.data(), 64U, q8.data(), v.data(), lam);
    if (!check_ablate("plain8", ref_f32, q8, lam))
      return false;
  }

  // packed(t6) base
  DecodePackedRotated(*ci, streams.data(), 0.02, s_row.data(), N, K,
                      rot_f32.data());
  UnrotateMatrixF64(rot_f32.data(), N, K, sign_in.data(), 256U, sign_out.data(),
                    64U, ref_f32.data());
  for (float lam : {1.0F, 2.0F}) {
    UnrotatePackedToQ8_0(*ci, streams.data(), 0.02, s_row.data(), N, K,
                         sign_in.data(), 256U, sign_out.data(), 64U, q8.data(),
                         v.data(), lam);
    if (!check_ablate("packed(t6)", ref_f32, q8, lam))
      return false;
  }
  return true;
}

bool TestRealModelIfSet() {
  const char* env = std::getenv("GUFO_GEMMA4_FITQ_MODEL");
  if (env == nullptr || env[0] == '\0')
    return true;
  if (!IsGemma4Fitq(env)) {
    std::fprintf(stderr, "FAIL IsGemma4Fitq(%s) == false\n", env);
    return false;
  }
  std::string err;
  auto file = FitqFile::Open(env, &err);
  if (!file) {
    std::fprintf(stderr, "FAIL FitqFile::Open: %s\n", err.c_str());
    return false;
  }
  gufo::models::gemma4::Config c{};
  gufo::models::gemma4::RopeFactors rope{};
  std::uint32_t vocab = 0;
  if (!ParseGemma4Config(*file, &c, &rope, &vocab, &err)) {
    std::fprintf(stderr, "FAIL ParseGemma4Config: %s\n", err.c_str());
    return false;
  }
  auto tok = LoadGemma4Tokenizer(*file, &err);
  if (!tok) {
    std::fprintf(stderr, "FAIL LoadGemma4Tokenizer: %s\n", err.c_str());
    return false;
  }
  if (tok->VocabSize() != vocab || tok->BosToken() != 2 ||
      tok->TokenText(100, false) != "<|channel>" ||
      tok->TokenText(101, false) != "<channel|>" ||
      tok->TokenText(48, false) != "<|tool_call>" ||
      !tok->TokenText(105, false).empty() ||
      !tok->IsEndOfGeneration(1) || !tok->IsEndOfGeneration(106) ||
      !tok->IsEndOfGeneration(50)) {
    std::fprintf(stderr, "FAIL Gemma 4 tokenizer contract checks\n");
    return false;
  }
  std::printf("[FORMAT] Real model %s verified: L=%u H=%u E=%u vocab=%u\n", env,
              c.num_layers, c.hidden_size, c.num_experts, vocab);
  return true;
}

}  // namespace

int main() {
  if (!TestFwhtInvolution())
    return 1;
  if (!TestUnrotateQ8_0())
    return 1;
  if (!TestRealModelIfSet())
    return 1;
  std::printf("PASS gemma4_fitq_format_test\n");
  return 0;
}
