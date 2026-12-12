#pragma once

// FITQ (Fewest-Instruction Trellis Quantization) format v1.0 primitives.
// Spec and C99 reference decoder: Copyright 2026 Morrowmake (Apache-2.0 / CC BY 4.0).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace gufo::fitq {

inline constexpr std::uint32_t kFitqContainerVersion = 1;
inline constexpr std::size_t kFitqAlignment = 64;
inline constexpr std::uint32_t kFitqTileDim = 16;
inline constexpr std::uint32_t kFitqTileVals = 256;
inline constexpr std::uint32_t kFitqStepVals = 4;

enum class FitqCode : std::uint8_t {
  kT2 = 0,
  kT2p5 = 1,
  kT3 = 2,
  kT3p5 = 3,
  kT4 = 4,
  kT5 = 5,
  kT6 = 6,
  kCount = 7,
  kUnknown = 255,
};

enum class FitqKind : std::uint8_t {
  kPacked = 0,
  kPlain8 = 1,
  kInt8Row = 2,
  kPackedRow = 3,
  kExact = 4,
  kSigns = 5,
  kUnknown = 255,
};

enum class FitqExactDType : std::uint8_t {
  kBool = 0,
  kU8,
  kI8,
  kU16,
  kI16,
  kU32,
  kI32,
  kU64,
  kI64,
  kF16,
  kBF16,
  kF32,
  kF64,
  kF8E4M3,
  kF8E5M2,
  kUnknown = 255,
};

struct FitqCodeInfo {
  FitqCode code;
  const char* name;
  int L;
  int kS;
  int W;            // u32 words per 256-value tile
  int32_t c256;     // centre = c256 / 256.0
  int32_t c256_s8;  // shifted centre for signed int8 (q ^ 0x80 if xor80)
  bool xor80;       // true if q ^ 0x80808080 needed for signed sdot4
  bool is_split;
  bool is_q2;
  int kS_c;
  int W_c;          // coarse u32 words per 256-value tile
  int f_bits;
  std::uint32_t sc;
  std::uint32_t delta;

  constexpr float Centre() const noexcept {
    return static_cast<float>(c256) / 256.0F;
  }
  constexpr float CentreS8() const noexcept {
    return static_cast<float>(c256_s8) / 256.0F;
  }
};

inline constexpr FitqCodeInfo kCodeInfos[static_cast<std::size_t>(FitqCode::kCount)] = {
    // Monolithic SyAv family (§6.2)
    {FitqCode::kT2,   "t2",   32,  8, 16, 32347,  -421, true,  false, false, 0,  0, 0, 0U, 0U},
    {FitqCode::kT2p5, "t2p5", 32, 10, 20, 32347,  -421, true,  false, false, 0,  0, 0, 0U, 0U},
    {FitqCode::kT3,   "t3",   32, 12, 24, 32347,  -421, true,  false, false, 0,  0, 0, 0U, 0U},
    // Split-trellis family (§6.3)
    {FitqCode::kT3p5, "t3p5", 24, 14, 28,  5376,  5376, false, true,  true,  6, 12, 2, 1U, 4U},
    {FitqCode::kT4,   "t4",   32, 16, 32,  7296,  7296, false, true,  false, 8, 16, 2, 1U, 4U},
    {FitqCode::kT5,   "t5",   32, 20, 40, 29312, -3456, true,  true,  false, 8, 16, 3, 4U, 7U},
    {FitqCode::kT6,   "t6",   32, 24, 48, 28800, -3968, true,  true,  false, 8, 16, 4, 4U, 3U},
};

inline constexpr const FitqCodeInfo* CodeInfo(FitqCode code) noexcept {
  const auto idx = static_cast<std::size_t>(code);
  return idx < static_cast<std::size_t>(FitqCode::kCount) ? &kCodeInfos[idx]
                                                          : nullptr;
}

inline FitqCode ParseCode(std::string_view name) noexcept {
  for (const auto& info : kCodeInfos) {
    if (name == info.name)
      return info.code;
  }
  return FitqCode::kUnknown;
}

inline FitqKind ParseKind(std::string_view name) noexcept {
  if (name == "packed") return FitqKind::kPacked;
  if (name == "plain8") return FitqKind::kPlain8;
  if (name == "int8row") return FitqKind::kInt8Row;
  if (name == "packedrow") return FitqKind::kPackedRow;
  if (name == "exact") return FitqKind::kExact;
  if (name == "signs") return FitqKind::kSigns;
  return FitqKind::kUnknown;
}

inline FitqExactDType ParseExactDType(std::string_view name,
                                      std::size_t* item_bytes = nullptr) noexcept {
  struct Entry {
    std::string_view name;
    FitqExactDType dt;
    std::size_t bytes;
  };
  static constexpr Entry kEntries[] = {
      {"BOOL", FitqExactDType::kBool, 1},   {"U8", FitqExactDType::kU8, 1},
      {"I8", FitqExactDType::kI8, 1},       {"U16", FitqExactDType::kU16, 2},
      {"I16", FitqExactDType::kI16, 2},     {"U32", FitqExactDType::kU32, 4},
      {"I32", FitqExactDType::kI32, 4},     {"U64", FitqExactDType::kU64, 8},
      {"I64", FitqExactDType::kI64, 8},     {"F16", FitqExactDType::kF16, 2},
      {"BF16", FitqExactDType::kBF16, 2},   {"F32", FitqExactDType::kF32, 4},
      {"F64", FitqExactDType::kF64, 8},     {"F8_E4M3", FitqExactDType::kF8E4M3, 1},
      {"F8_E5M2", FitqExactDType::kF8E5M2, 1},
  };
  for (const auto& e : kEntries) {
    if (name == e.name) {
      if (item_bytes != nullptr)
        *item_bytes = e.bytes;
      return e.dt;
    }
  }
  return FitqExactDType::kUnknown;
}

// §6.2 & §6.3 constants
inline constexpr std::uint32_t kSyavK[4] = {
    0x229C08B7U, 0x1721C301U, 0x1CBE79B1U, 0xEF93FDEDU};
inline constexpr std::uint32_t kSyavMask = 0x87878787U;
inline constexpr std::uint32_t kFitqK0[4] = {
    0xA4B0A0D3U, 0x56A38BFBU, 0x67BC822DU, 0xED744423U};
inline constexpr std::uint32_t kFitqK1[4] = {
    0xCA260199U, 0xE0A3BAE7U, 0x30541CA5U, 0x6764AA37U};

// Exact IEEE 754 binary16 -> binary32 conversion (§6.6, subnormals included).
inline float HalfToFloat(std::uint16_t h) noexcept {
  std::uint32_t s = static_cast<std::uint32_t>(h >> 15) << 31;
  std::uint32_t e = (h >> 10) & 31U;
  std::uint32_t m = h & 1023U;
  std::uint32_t f = 0;
  if (e == 31U) {
    f = s | 0x7F800000U | (m << 13);
  } else if (e != 0U) {
    f = s | ((e + 112U) << 23) | (m << 13);
  } else if (m == 0U) {
    f = s;
  } else {
    e = 113U;
    while ((m & 1024U) == 0U) {
      m <<= 1;
      --e;
    }
    f = s | (e << 23) | ((m & 1023U) << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// IEEE 754 binary32 -> binary16 (RNE).
inline std::uint16_t FloatToHalf(float x) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000U;
  const std::uint32_t exp = (bits >> 23) & 0xFFU;
  const std::uint32_t mant = bits & 0x7FFFFFU;
  if (exp == 0xFFU) {
    if (mant != 0U)
      return static_cast<std::uint16_t>(sign | 0x7E00U | (mant >> 13));
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31)
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (e <= 0) {
    if (e < -10)
      return static_cast<std::uint16_t>(sign);
    const std::uint32_t full = mant | 0x800000U;
    const int shift = 14 - e;
    std::uint32_t half = full >> shift;
    const std::uint32_t rem = full & ((1U << shift) - 1U);
    const std::uint32_t mid = 1U << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1U) != 0U))
      ++half;
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t half = (static_cast<std::uint32_t>(e) << 10) | (mant >> 13);
  const std::uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0U))
    ++half;
  return static_cast<std::uint16_t>(sign | half);
}

inline float Bf16ToFloat(std::uint16_t b) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline constexpr bool IsPowerOfTwo(std::uint32_t x) noexcept {
  return x != 0U && (x & (x - 1U)) == 0U;
}

inline constexpr std::size_t SignWords(std::uint64_t n) noexcept {
  return static_cast<std::size_t>((n + 31ULL) / 32ULL);
}

inline constexpr std::size_t PackedRowWords(std::uint64_t d,
                                            const FitqCodeInfo& ci) noexcept {
  const std::uint64_t nfull = d / 256ULL;
  const std::uint64_t rem = d % 256ULL;
  const std::uint64_t tail_bits =
      (rem / 4ULL) * static_cast<std::uint64_t>(ci.kS);
  const std::uint64_t w_t = (tail_bits + 31ULL) / 32ULL;
  return static_cast<std::size_t>(nfull * static_cast<std::uint64_t>(ci.W) + w_t);
}

// Reference decoders (§6.6)
inline std::uint32_t StreamBit(const std::uint32_t* w, long B, long x) noexcept {
  x %= B;
  if (x < 0)
    x += B;
  return (w[x >> 5] >> (31 - (x & 31))) & 1U;
}

inline std::uint32_t ExtractWindow(const std::uint32_t* w, long B, long e,
                                   int L) noexcept {
  std::uint32_t s = 0;
  for (int i = 0; i < L; ++i)
    s = (s << 1) | StreamBit(w, B, e - L + i);
  return s;
}

inline std::uint32_t WordSyav(std::uint32_t x, int t) noexcept {
  const std::uint32_t r1 = x * kSyavK[t & 3];
  return (r1 & kSyavMask) * 0x11U + r1;
}

inline std::uint32_t CoarseQ2(std::uint32_t x, int t) noexcept {
  const std::uint32_t a = x * kFitqK0[t & 3];
  return (a & 0x0F0F0F0FU) + ((a >> 4) & 0x0F0F0F0FU);
}

inline std::uint32_t CoarseQ3(std::uint32_t x, int t) noexcept {
  const std::uint32_t a = x * kFitqK0[t & 3];
  const std::uint32_t b = x * kFitqK1[t & 3];
  return (a & 0x0F0F0F0FU) + ((a >> 4) & 0x0F0F0F0FU) + (b & 0x0F0F0F0FU);
}

inline std::uint32_t FineWord(const std::uint32_t* wf, int t,
                              int f_bits) noexcept {
  if (f_bits == 2)
    return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303U;
  if (f_bits == 3) {
    const int g = t >> 3;
    const int s = t & 7;
    switch (s) {
      case 0: return wf[3 * g + 0] & 0x07070707U;
      case 1: return (wf[3 * g + 0] >> 3) & 0x07070707U;
      case 2: return wf[3 * g + 1] & 0x07070707U;
      case 3: return (wf[3 * g + 1] >> 3) & 0x07070707U;
      case 4: return wf[3 * g + 2] & 0x07070707U;
      case 5: return (wf[3 * g + 2] >> 3) & 0x07070707U;
      case 6:
        return ((wf[3 * g + 0] >> 6) & 0x03030303U) |
               ((wf[3 * g + 1] >> 4) & 0x04040404U);
      default:
        return ((wf[3 * g + 1] >> 7) & 0x01010101U) |
               ((wf[3 * g + 2] >> 5) & 0x06060606U);
    }
  }
  if (f_bits == 4) {
    const std::uint32_t u = wf[t >> 1];
    return (t & 1) ? ((u >> 4) & 0x0F0F0F0FU) : (u & 0x0F0F0F0FU);
  }
  return 0U;
}

inline int CheckRingPadBits(const FitqCodeInfo& ci, const std::uint32_t* w,
                            int nvals) noexcept {
  if (nvals <= 0 || (nvals & 31) != 0)
    return 3;
  const int n_steps = nvals / 4;
  if (ci.is_split) {
    const long bc = static_cast<long>(n_steps) * ci.kS_c;
    const int wc = static_cast<int>((bc + 31L) / 32L);
    const int cpad = static_cast<int>(32L * wc - bc);
    return (cpad != 0 && (w[wc - 1] & ((1U << cpad) - 1U)) != 0U) ? 1 : 0;
  }
  const long b = static_cast<long>(n_steps) * ci.kS;
  const int nw = static_cast<int>((b + 31L) / 32L);
  const int pad = static_cast<int>(32L * nw - b);
  return (pad != 0 && (w[nw - 1] & ((1U << pad) - 1U)) != 0U) ? 1 : 0;
}

inline void DecodeRing(const FitqCodeInfo& ci, const std::uint32_t* w,
                       int nvals, std::uint8_t* q) noexcept {
  const int n_steps = nvals / 4;
  if (ci.is_split) {
    const long bc = static_cast<long>(n_steps) * ci.kS_c;
    const int wc = static_cast<int>((bc + 31L) / 32L);
    const std::uint32_t* wf = w + wc;
    for (int t = 0; t < n_steps; ++t) {
      const std::uint32_t x =
          ExtractWindow(w, bc, static_cast<long>(t + 1) * ci.kS_c, ci.L);
      const std::uint32_t cv =
          ci.is_q2 ? CoarseQ2(x, t) : CoarseQ3(x, t);
      const std::uint32_t fv = FineWord(wf, t, ci.f_bits);
      const std::uint32_t r = ci.sc * cv + ci.delta * fv;
      for (int v = 0; v < 4; ++v)
        q[4 * t + v] = static_cast<std::uint8_t>(r >> (8 * v));
    }
    return;
  }
  const long b = static_cast<long>(n_steps) * ci.kS;
  for (int t = 0; t < n_steps; ++t) {
    const std::uint32_t r =
        WordSyav(ExtractWindow(w, b, static_cast<long>(t + 1) * ci.kS, ci.L), t);
    for (int v = 0; v < 4; ++v)
      q[4 * t + v] = static_cast<std::uint8_t>(r >> (8 * v));
  }
}

inline void DecodeTile(const FitqCodeInfo& ci, const std::uint32_t* w,
                       std::uint8_t q[256]) noexcept {
  DecodeRing(ci, w, 256, q);
}

inline float PackedWeight(const FitqCodeInfo& ci, std::uint8_t q, double unit,
                          std::uint16_t s_row) noexcept {
  const float v = (static_cast<float>(q) - ci.Centre()) *
                  static_cast<float>(unit);
  return v * HalfToFloat(s_row);
}

// Fast 1D in-place normalized Walsh-Hadamard transform (Sylvester order) over
// consecutive blocks of size `block` along a vector of length `n`.
template <typename Real>
inline void FwhtBlocks(Real* x, std::size_t n, std::uint32_t block) noexcept {
  if (block <= 1U)
    return;
  const Real inv_sqrt =
      static_cast<Real>(1.0 / std::sqrt(static_cast<double>(block)));
  for (std::size_t base = 0; base < n; base += block) {
    Real* p = x + base;
    for (std::uint32_t h = 1; h < block; h <<= 1) {
      const std::uint32_t step = h << 1;
      for (std::uint32_t i = 0; i < block; i += step) {
        for (std::uint32_t j = 0; j < h; ++j) {
          const Real a = p[i + j];
          const Real b = p[i + j + h];
          p[i + j] = a + b;
          p[i + j + h] = a - b;
        }
      }
    }
    for (std::uint32_t i = 0; i < block; ++i)
      p[i] *= inv_sqrt;
  }
}

inline bool SignBit(const std::uint32_t* words, std::size_t i) noexcept {
  return ((words[i >> 5] >> (i & 31U)) & 1U) != 0U;
}

inline float SiLU(float x) noexcept {
  return x / (1.0F + std::exp(-x));
}

inline float GeluTanh(float x) noexcept {
  return 0.5F * x *
         (1.0F + std::tanh(0.7978845608028654F * (x + 0.044715F * x * x * x)));
}

}  // namespace gufo::fitq
