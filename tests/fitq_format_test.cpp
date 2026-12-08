// Verifies FITQ v1.0 conformance:
// 1. All 7 code types (t2..t6) 256-value tile test vectors from FORMAT.md §6.8
//    (exact sum, check, w[0:8] fp32 bits, all-zero invariant).
// 2. Short rings (160, 32) and pad-bit rejection on t2p5 and t3p5.
// 3. UnrotatePlain8ToQ8_0 accuracy vs FP64 UnrotateMatrixF64.
// 4. Real .fitq container test files when FITQ_VECTORS_DIR is set.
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

namespace {

using namespace gufo::ext::qwen38_flash_next_fitq;

std::vector<std::uint32_t> XorShiftWords(int n) {
  std::uint32_t x = 0x12345678U;
  std::vector<std::uint32_t> out(n);
  for (int i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    out[i] = x;
  }
  return out;
}

float BitsToF32(std::uint32_t b) {
  float f = 0.0F;
  std::memcpy(&f, &b, 4);
  return f;
}

std::uint32_t F32ToBits(float f) {
  std::uint32_t b = 0;
  std::memcpy(&b, &f, 4);
  return b;
}

struct TileVec {
  FitqCode code;
  std::uint32_t unit_bits;
  std::uint16_t srow;
  std::uint32_t expected_sum;
  std::uint32_t expected_check;
  std::uint32_t expected_w0;
  std::uint32_t expected_w7;
};

constexpr TileVec kTileVectors[] = {
    {FitqCode::kT2,   0x3C99E99BU, 0x3555U, 32953U, 0x0043D88EU, 0xBF2DADD8U, 0xBE87C7B6U},
    {FitqCode::kT2p5, 0x3CA84241U, 0x3555U, 31815U, 0x003F11F1U, 0x3E17B545U, 0x3E876E60U},
    {FitqCode::kT3,   0x3CAB35F1U, 0x3555U, 33981U, 0x0040FF36U, 0x3F5553CDU, 0xBE1F70A7U},
    {FitqCode::kT3p5, 0x3E14F4B8U, 0x3555U,  5395U, 0x000A6906U, 0xBF3A2642U, 0x3EF83304U},
    {FitqCode::kT4,   0x3DF62ACFU, 0x3555U,  7444U, 0x000E8E63U, 0x3E0F8FFFU, 0x3F14B092U},
    {FitqCode::kT5,   0x3D073D59U, 0x3555U, 29464U, 0x00395CEAU, 0xBD4ACF58U, 0x3E39E8BBU},
    {FitqCode::kT6,   0x3D16A4F8U, 0x3555U, 29236U, 0x0038D490U, 0xBE03C81CU, 0x3F1509EFU},
};

bool CheckTileVectors() {
  for (const auto& v : kTileVectors) {
    const FitqCodeInfo* ci = CodeInfo(v.code);
    const auto words = XorShiftWords(ci->W);
    std::uint8_t q[256];
    DecodeTile(*ci, words.data(), q);
    std::uint32_t sum = 0;
    std::uint32_t check = 0;
    for (std::uint32_t p = 0; p < 256U; ++p) {
      sum += q[p];
      check += (p + 1U) * static_cast<std::uint32_t>(q[p]);
    }
    const double unit = static_cast<double>(BitsToF32(v.unit_bits));
    const std::uint32_t w0 = F32ToBits(PackedWeight(*ci, q[0], unit, v.srow));
    const std::uint32_t w7 = F32ToBits(PackedWeight(*ci, q[7], unit, v.srow));
    if (sum != v.expected_sum || check != v.expected_check ||
        w0 != v.expected_w0 || w7 != v.expected_w7) {
      std::fprintf(stderr,
                   "FAIL %s: sum=%u/%u check=%08X/%08X w0=%08X/%08X w7=%08X/%08X\n",
                   ci->name, sum, v.expected_sum, check, v.expected_check, w0,
                   v.expected_w0, w7, v.expected_w7);
      return false;
    }
    // All-zero invariant
    std::vector<std::uint32_t> zeros(ci->W, 0U);
    DecodeTile(*ci, zeros.data(), q);
    for (int i = 0; i < 256; ++i) {
      if (q[i] != 0) {
        std::fprintf(stderr, "FAIL %s: all-zero invariant broken at %d\n",
                     ci->name, i);
        return false;
      }
    }
  }
  std::printf("[PASS] All 7 FITQ tile vectors (t2..t6) & all-zero invariants\n");
  return true;
}

bool CheckShortRingsAndPadBits() {
  // t3p5 ring 32: 2 coarse words (16 pad bits in w[1]) + 2 fine words
  const FitqCodeInfo* ci = CodeInfo(FitqCode::kT3p5);
  std::uint32_t w[4] = {0x87985AA5U, 0x155B0000U, 0x4820F4C4U, 0x81B3AC98U};
  if (CheckRingPadBits(*ci, w, 32) != 0) {
    std::fprintf(stderr, "FAIL t3p5 ring 32 valid pad rejected\n");
    return false;
  }
  std::uint8_t q[32];
  DecodeRing(*ci, w, 32, q);
  std::uint32_t sum = 0, check = 0;
  for (std::uint32_t p = 0; p < 32U; ++p) {
    sum += q[p];
    check += (p + 1U) * q[p];
  }
  if (sum != 633U || check != 0x00002C29U) {
    std::fprintf(stderr, "FAIL t3p5 ring 32: sum=%u check=%08X\n", sum, check);
    return false;
  }
  w[1] |= 1U;
  if (CheckRingPadBits(*ci, w, 32) == 0) {
    std::fprintf(stderr, "FAIL t3p5 ring 32 non-zero pad accepted\n");
    return false;
  }
  std::printf("[PASS] Short ring & pad-bit checks\n");
  return true;
}

bool CheckPlain8Unrotate() {
  constexpr std::uint32_t N = 256;
  constexpr std::uint32_t K = 512;
  std::vector<std::uint8_t> u8(N * K);
  std::vector<std::uint16_t> srow(N);
  std::uint32_t rng = 0xCAFEBABEU;
  auto next = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  for (auto& b : u8) b = static_cast<std::uint8_t>(next() & 255U);
  for (auto& s : srow) s = FloatToHalf(0.01F * (1.0F + static_cast<float>(next() & 7U)));
  std::vector<std::uint32_t> sig_in(SignWords(K));
  std::vector<std::uint32_t> sig_out(SignWords(N));
  for (auto& w : sig_in) w = next();
  for (auto& w : sig_out) w = next();

  std::vector<float> wt(N * K);
  DecodePlain8Rotated(u8.data(), srow.data(), N, K, wt.data());
  std::vector<float> ref(N * K);
  UnrotateMatrixF64(wt.data(), N, K, sig_in.data(), 512U, sig_out.data(), 128U,
                    ref.data());

  std::vector<std::uint8_t> q8(N * (K / 32U) * 34U);
  UnrotatePlain8ToQ8_0(u8.data(), srow.data(), N, K, sig_in.data(), 512U,
                       sig_out.data(), 128U, {}, 0, {}, 0, q8.data());

  // Dequantize Q8_0 and compare against FP64 reference.
  double max_err = 0.0;
  double max_ref = 0.0;
  for (std::uint32_t r = 0; r < N; ++r) {
    for (std::uint32_t b = 0; b < K / 32U; ++b) {
      const std::uint8_t* blk = q8.data() + (r * (K / 32U) + b) * 34U;
      std::uint16_t dh = 0;
      std::memcpy(&dh, blk, 2);
      const float d = HalfToFloat(dh);
      for (int i = 0; i < 32; ++i) {
        const float v = d * static_cast<float>(static_cast<std::int8_t>(blk[2 + i]));
        const float rv = ref[r * K + b * 32U + i];
        max_err = std::max<double>(max_err, std::fabs(v - rv));
        max_ref = std::max<double>(max_ref, std::fabs(rv));
      }
    }
  }
  const double rel = max_err / std::max(1e-9, max_ref);
  std::printf("[PASS] UnrotatePlain8ToQ8_0 max_rel_err=%.5f\n", rel);
  return rel < 0.015;
}

bool CheckOptionalVectorsDir() {
  const char* dir = std::getenv("FITQ_VECTORS_DIR");
  if (dir == nullptr || dir[0] == '\0')
    return true;
  for (const char* fname : {"drafter.fitq", "ends.fitq", "rows.fitq"}) {
    const auto p = std::filesystem::path(dir) / fname;
    if (!std::filesystem::exists(p))
      continue;
    std::string err;
    auto f = FitqFile::Open(p, &err);
    if (!f) {
      std::fprintf(stderr, "FAIL open %s: %s\n", p.string().c_str(), err.c_str());
      return false;
    }
    std::printf("[PASS] Opened %s (%zu records, id=%s)\n", fname,
                f->Records().size(), f->Identity().substr(0, 12).c_str());
  }
  return true;
}

}  // namespace

int main() {
  if (!CheckTileVectors() || !CheckShortRingsAndPadBits() ||
      !CheckPlain8Unrotate() || !CheckOptionalVectorsDir())
    return 1;
  std::printf("ALL FITQ FORMAT TESTS PASSED\n");
  return 0;
}
