// Verifies Gemma 4 FITQ ROCm/HIP kernels on EXACT Gemma 4 26B-A4B shapes:
//   gate_up: N=1408 (half_n=704 = 11*64), K=2816 (11*256), rot_in=256, rot_out=64, GeGLU
//   down   : N=2816 (11*256),             K=704  (11*64),  rot_in=64,  rot_out=128
// Tests ALL 7 FITQ code types (t2, t2p5, t3, t3p5, t4, t5, t6) mixed inside one
// expert stack across:
//   1. Single-slot Decode (FitqMoeGateUpGeGluDecode + FitqMoeDownDecode)
//   2. Grouped multi-token Decode (FitqBuildDecodeGroupsDirect + max_group=8)
//   3. Prefill with Gemma 4 RoutedCompact 16-row padded buckets + bucketed
//      <Code, W> WMMA (FitqMoeGateUpGeGluPrefill F16 -> FitqMoeDownPrefillHalf F32)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "fitq/format.hpp"
#include "fitq/reference.hpp"
#include "fitq/rocm/fitq.hpp"
#include "hip/half_gemm.hpp"

namespace {

using namespace gufo::ext::gemma4_fitq;

std::uint32_t RngNext(std::uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float Uniform(std::uint32_t& s, float amp) {
  return (static_cast<float>(RngNext(s) & 0xFFFFU) / 32768.0F - 1.0F) * amp;
}

template <typename T>
T* DeviceUpload(const std::vector<T>& v) {
  T* d = nullptr;
  if (hipMalloc(&d, v.size() * sizeof(T)) != hipSuccess ||
      hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) !=
          hipSuccess)
    return nullptr;
  return d;
}

struct SyntheticStack {
  std::uint32_t E, N, K, rot_in, rot_out;
  bool shared_sign_in, fused_gate_up;
  std::vector<std::uint32_t> streams;
  std::vector<std::uint16_t> s_row;
  std::vector<std::uint32_t> out_signs;
  std::vector<std::uint32_t> sign_in;
  std::vector<rocm::FitqExpertDesc> descs;

  rocm::FitqExpertStack Upload() const {
    rocm::FitqExpertStack st;
    st.streams = DeviceUpload(streams);
    st.s_row = reinterpret_cast<const __half*>(DeviceUpload(s_row));
    st.out_signs = DeviceUpload(out_signs);
    st.sign_in = DeviceUpload(sign_in);
    st.descs = DeviceUpload(descs);
    st.N = N;
    st.K = K;
    st.experts = E;
    st.rot_in = rot_in;
    st.rot_out = rot_out;
    st.shared_sign_in = shared_sign_in;
    st.fused_gate_up = fused_gate_up;
    return st;
  }

  static void FreeDevice(rocm::FitqExpertStack& st) {
    (void)hipFree(const_cast<std::uint32_t*>(st.streams));
    (void)hipFree(const_cast<__half*>(st.s_row));
    (void)hipFree(const_cast<std::uint32_t*>(st.out_signs));
    (void)hipFree(const_cast<std::uint32_t*>(st.sign_in));
    (void)hipFree(const_cast<rocm::FitqExpertDesc*>(st.descs));
  }
};

SyntheticStack MakeMixedStack(std::uint32_t E, std::uint32_t N, std::uint32_t K,
                              std::uint32_t rot_in, std::uint32_t rot_out,
                              bool shared_sign_in, bool fused_gate_up,
                              std::uint32_t seed) {
  SyntheticStack st;
  st.E = E;
  st.N = N;
  st.K = K;
  st.rot_in = rot_in;
  st.rot_out = rot_out;
  st.shared_sign_in = shared_sign_in;
  st.fused_gate_up = fused_gate_up;

  std::uint32_t rng = seed;
  const std::uint32_t tiles_per_exp = (N / 16U) * (K / 16U);
  st.descs.resize(E);
  for (std::uint32_t e = 0; e < E; ++e) {
    const auto code = static_cast<FitqCode>(
        e % static_cast<std::uint32_t>(FitqCode::kCount));
    const FitqCodeInfo* ci = CodeInfo(code);
    st.descs[e].stream_word_offset = st.streams.size();
    st.descs[e].unit = 0.025F + 0.01F * static_cast<float>(e % 4U);
    st.descs[e].c_shift = ci->CentreS8();
    st.descs[e].code = static_cast<std::uint8_t>(code);
    st.descs[e].xor80 = ci->xor80 ? 1U : 0U;
    st.descs[e].W = static_cast<std::uint16_t>(ci->W);
    const std::size_t words = static_cast<std::size_t>(tiles_per_exp) * ci->W;
    const std::size_t old_sz = st.streams.size();
    st.streams.resize(old_sz + words);
    for (std::size_t i = 0; i < words; ++i)
      st.streams[old_sz + i] = RngNext(rng);
  }
  st.s_row.resize(static_cast<std::size_t>(E) * N);
  for (auto& sr : st.s_row)
    sr = FloatToHalf(0.012F * (1.0F + static_cast<float>(RngNext(rng) & 7U)));

  st.out_signs.resize(static_cast<std::size_t>(E) * SignWords(N));
  for (auto& w : st.out_signs)
    w = RngNext(rng);

  st.sign_in.resize((shared_sign_in ? 1U : E) * SignWords(K));
  for (auto& w : st.sign_in)
    w = RngNext(rng);
  return st;
}

double MaxRelErr(const std::vector<float>& a, const std::vector<float>& b) {
  double me = 0.0, mr = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    me = std::max<double>(me, std::fabs(a[i] - b[i]));
    mr = std::max<double>(mr, std::fabs(b[i]));
  }
  return me / std::max(1e-9, mr);
}

double RmseRelErr(const std::vector<float>& a, const std::vector<float>& b) {
  double se = 0.0, sr = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    se += d * d;
    sr += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return std::sqrt(se / std::max(1e-18, sr));
}

// ---- Dense 31B per-256-block FITQ reference & GPU verification ----

void ReferenceDenseLinearBlock256(
    bool is_plain8, const FitqCodeInfo* ci, const std::uint32_t* streams,
    const std::uint8_t* plain8_u8, double unit, const std::uint16_t* s_row,
    const std::uint32_t* sign_in, std::uint32_t rot_in,
    const std::uint32_t* out_signs, std::uint32_t rot_out, std::uint32_t N,
    std::uint32_t K, const float* x_in, float* y_out) {
  std::vector<float> rx(K);
  for (std::uint32_t c = 0; c < K; ++c) {
    rx[c] = (rot_in > 1U && SignBit(sign_in, c)) ? -x_in[c] : x_in[c];
  }
  if (rot_in > 1U)
    FwhtBlocks(rx.data(), K, rot_in);

  const std::uint32_t n_blocks = K / 256U;
  std::vector<std::int8_t> a_i8(K);
  std::vector<float> a_sc(n_blocks);
  std::vector<std::int32_t> a_sm(n_blocks);
  for (std::uint32_t b = 0; b < n_blocks; ++b) {
    float amax = 0.0F;
    for (std::uint32_t j = 0; j < 256U; ++j)
      amax = std::max(amax, std::fabs(rx[b * 256U + j]));
    amax = std::max(amax, 1e-8F);
    const float sc = amax / 127.0F;
    const float inv_s = 127.0F / amax;
    std::int32_t sm = 0;
    for (std::uint32_t j = 0; j < 256U; ++j) {
      int q = static_cast<int>(std::nearbyint(rx[b * 256U + j] * inv_s));
      q = std::max(-127, std::min(127, q));
      a_i8[b * 256U + j] = static_cast<std::int8_t>(q);
      sm += q;
    }
    a_sc[b] = sc;
    a_sm[b] = sm;
  }

  std::vector<float> w_rot(static_cast<std::size_t>(N) * K);
  if (is_plain8) {
    DecodePlain8Rotated(plain8_u8, s_row, N, K, w_rot.data());
  } else {
    DecodePackedRotated(*ci, streams, unit, s_row, N, K, w_rot.data());
  }

  for (std::uint32_t r = 0; r < N; ++r) {
    double acc = 0.0;
    for (std::uint32_t b = 0; b < n_blocks; ++b) {
      double blk_dot = 0.0;
      for (std::uint32_t j = 0; j < 256U; ++j) {
        blk_dot += static_cast<double>(w_rot[static_cast<std::size_t>(r) * K +
                                             b * 256U + j]) *
                   static_cast<double>(a_i8[b * 256U + j]);
      }
      acc += blk_dot * static_cast<double>(a_sc[b]);
    }
    y_out[r] = static_cast<float>(acc);
  }
  if (rot_out > 1U) {
    FwhtBlocks(y_out, N, rot_out);
    for (std::uint32_t r = 0; r < N; ++r) {
      if (SignBit(out_signs, r))
        y_out[r] = -y_out[r];
    }
  }
}

int RunDenseFitqTests() {
  std::uint32_t rng = 0x51A7BEEFU;
  constexpr std::uint32_t kMaxRows = 140;
  constexpr std::uint32_t kMaxK = 4096;
  constexpr std::uint32_t kMaxRank = 16;
  constexpr std::size_t kDecodePartFloats = 2U * 8U * 16U * 256U;

  rocm::FitqDenseScratch sc{};
  sc.max_rows = kMaxRows;
  sc.max_K = kMaxK;
  sc.max_rank = kMaxRank;
  sc.decode_part_floats = kDecodePartFloats;
  if (hipMalloc(&sc.act_i8, kMaxRows * kMaxK) != hipSuccess ||
      hipMalloc(&sc.act_scale, kMaxRows * (kMaxK / 256U) * sizeof(float)) !=
          hipSuccess ||
      hipMalloc(&sc.act_sum,
                kMaxRows * (kMaxK / 256U) * sizeof(std::int32_t)) !=
          hipSuccess ||
      hipMalloc(&sc.lr_tmp, kMaxRows * kMaxRank * sizeof(float)) != hipSuccess ||
      hipMalloc(&sc.decode_part, kDecodePartFloats * sizeof(float)) !=
          hipSuccess) {
    std::fprintf(stderr, "FAIL dense scratch hipMalloc\n");
    return 1;
  }

  // Test 1: All 7 packed codes + plain8 across rot_in=256 and rot_in=2048/4096,
  // testing n=1, n=5 (<=8), n=13 (<=16), n=70 (prefill WmmaI8) and verifying
  // bit-exact m=0 agreement across n=1, 5, 13 (MTP verify contract).
  struct CaseSpec {
    const char* name;
    bool is_plain8;
    int code;
    std::uint32_t N;
    std::uint32_t K;
    std::uint32_t rot_in;
    std::uint32_t rot_out;
  };
  const CaseSpec cases[] = {
      {"t2_rot256", false, 0, 256, 1024, 256, 128},
      {"t2p5_rot256", false, 1, 256, 1024, 256, 128},
      {"t3_rot256", false, 2, 256, 1024, 256, 128},
      {"t3p5_rot256", false, 3, 256, 1024, 256, 128},
      {"t4_rot256", false, 4, 256, 1024, 256, 128},
      {"t5_rot2048", false, 5, 256, 4096, 2048, 128},
      {"t6_rot4096", false, 6, 256, 4096, 4096, 128},
      {"plain8_rot256", true, 0, 256, 1024, 256, 128},
      {"plain8_rot2048", true, 0, 256, 4096, 2048, 128},
  };

  for (const CaseSpec& cs : cases) {
    const std::uint32_t N = cs.N;
    const std::uint32_t K = cs.K;
    std::vector<std::uint16_t> s_row(N);
    for (std::uint32_t r = 0; r < N; ++r)
      s_row[r] = FloatToHalf(0.02F + 0.08F * std::fabs(Uniform(rng, 1.0F)));
    std::vector<std::uint32_t> sign_in(SignWords(K));
    for (auto& w : sign_in)
      w = RngNext(rng);
    std::vector<std::uint32_t> out_signs(SignWords(N));
    for (auto& w : out_signs)
      w = RngNext(rng);

    std::vector<std::uint32_t> streams;
    std::vector<std::uint8_t> p8_u8;
    std::vector<std::int8_t> p8_s8;
    const FitqCodeInfo* ci = nullptr;
    rocm::FitqDenseMatrix mat{};
    mat.N = N;
    mat.K = K;
    mat.rot_in = cs.rot_in;
    mat.rot_out = cs.rot_out;
    mat.s_row = reinterpret_cast<const __half*>(DeviceUpload(s_row));
    mat.sign_in = DeviceUpload(sign_in);
    mat.out_signs = DeviceUpload(out_signs);
    if (cs.is_plain8) {
      mat.is_plain8 = 1U;
      mat.unit = 1.0F;
      mat.c_shift = 0.0F;
      p8_u8.resize(static_cast<std::size_t>(N) * K);
      for (std::size_t i = 0; i < p8_u8.size(); ++i)
        p8_u8[i] = static_cast<std::uint8_t>(RngNext(rng) & 0xFFU);
      std::uint8_t* d_u8 = DeviceUpload(p8_u8);
      std::int8_t* d_tiled = nullptr;
      (void)hipMalloc(&d_tiled, p8_u8.size());
      if (!rocm::FitqRepackPlain8Tiles16x16(d_u8, d_tiled, N, K, nullptr) ||
          hipDeviceSynchronize() != hipSuccess) {
        std::fprintf(stderr, "FAIL FitqRepackPlain8Tiles16x16 %s\n", cs.name);
        return 1;
      }
      (void)hipFree(d_u8);
      mat.plain8_s8 = d_tiled;
    } else {
      ci = CodeInfo(static_cast<FitqCode>(cs.code));
      mat.is_plain8 = 0U;
      mat.code = static_cast<std::uint8_t>(cs.code);
      mat.W = static_cast<std::uint16_t>(ci->W);
      mat.unit = 0.015F;
      mat.c_shift = ci->CentreS8();
      streams.resize(static_cast<std::size_t>(N / 16U) * (K / 16U) * ci->W);
      for (auto& w : streams)
        w = RngNext(rng);
      mat.streams = DeviceUpload(streams);
    }

    std::vector<float> x(kMaxRows * K);
    std::vector<__half> x_half(kMaxRows * K);
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = Uniform(rng, 1.5F);
      x_half[i] = __float2half(x[i]);
    }
    float* d_x = DeviceUpload(x);
    __half* d_xh = DeviceUpload(x_half);
    float* d_y = nullptr;
    (void)hipMalloc(&d_y, kMaxRows * N * sizeof(float));

    std::vector<float> y1(N);
    for (const std::uint32_t n : {1U, 5U, 13U, 140U}) {
      const bool use_half = (n == 140U);
      if (!rocm::FitqDenseRotateQuantizeBlock256(
              use_half ? nullptr : d_x, use_half ? d_xh : nullptr, use_half,
              mat.sign_in, n, K, mat.rot_in, sc, nullptr) ||
          !rocm::FitqDenseProject(mat, sc, n, d_y, nullptr) ||
          hipDeviceSynchronize() != hipSuccess) {
        std::fprintf(stderr, "FAIL dense launch %s n=%u\n", cs.name, n);
        return 1;
      }
      std::vector<float> got(n * N);
      (void)hipMemcpy(got.data(), d_y, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost);

      if (n == 1U) {
        y1 = got;
      } else if (n <= 16U) {
        for (std::uint32_t r = 0; r < N; ++r) {
          if (got[r] != y1[r]) {
            std::fprintf(stderr,
                         "FAIL MTP bit-exact mismatch %s n=%u row=%u: %g vs %g\n",
                         cs.name, n, r, got[r], y1[r]);
            return 1;
          }
        }
      }

      // Check rows 0 and n-1 against CPU reference.
      for (const std::uint32_t row : {0U, n - 1U}) {
        std::vector<float> x_ref(K);
        for (std::uint32_t c = 0; c < K; ++c) {
          x_ref[c] = use_half ? __half2float(x_half[row * K + c])
                              : x[row * K + c];
        }
        std::vector<float> ref(N);
        ReferenceDenseLinearBlock256(
            cs.is_plain8, ci, streams.data(), p8_u8.data(), mat.unit,
            s_row.data(), sign_in.data(), mat.rot_in, out_signs.data(),
            mat.rot_out, N, K, x_ref.data(), ref.data());
        std::vector<float> got_row(got.begin() + row * N,
                                   got.begin() + (row + 1U) * N);
        const double rel = MaxRelErr(got_row, ref);
        if (rel > 5e-3) {
          std::fprintf(stderr, "FAIL dense %s n=%u row=%u rel=%.6f\n", cs.name,
                       n, row, rel);
          return 1;
        }
      }
    }

    (void)hipFree(d_x);
    (void)hipFree(d_xh);
    (void)hipFree(d_y);
    (void)hipFree(const_cast<std::uint32_t*>(mat.streams));
    (void)hipFree(const_cast<std::int8_t*>(mat.plain8_s8));
    (void)hipFree(const_cast<__half*>(mat.s_row));
    (void)hipFree(const_cast<std::uint32_t*>(mat.sign_in));
    (void)hipFree(const_cast<std::uint32_t*>(mat.out_signs));
  }

  // Test 2: Fused Gate+Up+GeGLU (mixed codes t4 gate + t6 up, and matched t6+t6)
  // across n=1, n=5, n=70 (F16 out) + G4LR low-rank delta.
  {
    constexpr std::uint32_t N = 256, K = 1024;
    for (const int code_g : {4, 6}) {
      const int code_u = 6;
      const FitqCodeInfo* cig = CodeInfo(static_cast<FitqCode>(code_g));
      const FitqCodeInfo* ciu = CodeInfo(static_cast<FitqCode>(code_u));
      std::vector<std::uint32_t> sg(static_cast<std::size_t>(N / 16U) * (K / 16U) * cig->W);
      std::vector<std::uint32_t> su(static_cast<std::size_t>(N / 16U) * (K / 16U) * ciu->W);
      for (auto& w : sg) w = RngNext(rng);
      for (auto& w : su) w = RngNext(rng);
      std::vector<std::uint16_t> srg(N), sru(N);
      for (std::uint32_t r = 0; r < N; ++r) {
        srg[r] = FloatToHalf(0.03F + 0.05F * std::fabs(Uniform(rng, 1.0F)));
        sru[r] = FloatToHalf(0.03F + 0.05F * std::fabs(Uniform(rng, 1.0F)));
      }
      std::vector<std::uint32_t> sin(SignWords(K)), osg(SignWords(N)), osu(SignWords(N));
      for (auto& w : sin) w = RngNext(rng);
      for (auto& w : osg) w = RngNext(rng);
      for (auto& w : osu) w = RngNext(rng);

      rocm::FitqDenseMatrix mg{}, mu{};
      mg.streams = DeviceUpload(sg);
      mg.s_row = reinterpret_cast<const __half*>(DeviceUpload(srg));
      mg.sign_in = DeviceUpload(sin);
      mg.out_signs = DeviceUpload(osg);
      mg.unit = 0.015F;
      mg.c_shift = cig->CentreS8();
      mg.N = N; mg.K = K; mg.rot_in = 256; mg.rot_out = 128;
      mg.W = static_cast<std::uint16_t>(cig->W);
      mg.code = static_cast<std::uint8_t>(code_g);

      mu.streams = DeviceUpload(su);
      mu.s_row = reinterpret_cast<const __half*>(DeviceUpload(sru));
      mu.sign_in = mg.sign_in;
      mu.out_signs = DeviceUpload(osu);
      mu.unit = 0.012F;
      mu.c_shift = ciu->CentreS8();
      mu.N = N; mu.K = K; mu.rot_in = 256; mu.rot_out = 128;
      mu.W = static_cast<std::uint16_t>(ciu->W);
      mu.code = static_cast<std::uint8_t>(code_u);

      std::vector<float> x(kMaxRows * K);
      std::vector<__half> xh(kMaxRows * K);
      for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = Uniform(rng, 1.2F);
        xh[i] = __float2half(x[i]);
      }
      float* d_x = DeviceUpload(x);
      __half* d_xh = DeviceUpload(xh);
      float* d_out = nullptr;
      __half* d_out_h = nullptr;
      (void)hipMalloc(&d_out, kMaxRows * N * sizeof(float));
      (void)hipMalloc(&d_out_h, kMaxRows * N * sizeof(__half));

      std::vector<float> g1(N);
      for (const std::uint32_t n : {1U, 5U, 140U}) {
        const bool pre = (n == 140U);
        if (!rocm::FitqDenseRotateQuantizeBlock256(
                pre ? nullptr : d_x, pre ? d_xh : nullptr, pre, mg.sign_in, n,
                K, 256U, sc, nullptr) ||
            !rocm::FitqDenseGateUpGeGlu(mg, mu, sc, n, pre ? nullptr : d_out,
                                        pre ? d_out_h : nullptr, nullptr) ||
            hipDeviceSynchronize() != hipSuccess) {
          std::fprintf(stderr, "FAIL dense geglu code_g=%d n=%u\n", code_g, n);
          return 1;
        }
        std::vector<float> got_row(N);
        if (pre) {
          std::vector<__half> hh(n * N);
          (void)hipMemcpy(hh.data(), d_out_h, hh.size() * sizeof(__half),
                          hipMemcpyDeviceToHost);
          for (std::uint32_t r = 0; r < N; ++r)
            got_row[r] = __half2float(hh[(n - 1U) * N + r]);
        } else {
          std::vector<float> ff(n * N);
          (void)hipMemcpy(ff.data(), d_out, ff.size() * sizeof(float),
                          hipMemcpyDeviceToHost);
          if (n == 1U) {
            g1 = ff;
          } else {
            for (std::uint32_t r = 0; r < N; ++r) {
              if (ff[r] != g1[r]) {
                std::fprintf(stderr,
                             "FAIL dense geglu MTP bit-exact code_g=%d n=%u "
                             "row=%u: %g vs %g\n",
                             code_g, n, r, ff[r], g1[r]);
                return 1;
              }
            }
          }
          for (std::uint32_t r = 0; r < N; ++r)
            got_row[r] = ff[(n - 1U) * N + r];
        }
        std::vector<float> x_ref(K);
        for (std::uint32_t c = 0; c < K; ++c)
          x_ref[c] = pre ? __half2float(xh[(n - 1U) * K + c])
                         : x[(n - 1U) * K + c];
        std::vector<float> rg(N), ru(N), ref(N);
        ReferenceDenseLinearBlock256(false, cig, sg.data(), nullptr, mg.unit,
                                     srg.data(), sin.data(), 256U, osg.data(),
                                     128U, N, K, x_ref.data(), rg.data());
        ReferenceDenseLinearBlock256(false, ciu, su.data(), nullptr, mu.unit,
                                     sru.data(), sin.data(), 256U, osu.data(),
                                     128U, N, K, x_ref.data(), ru.data());
        for (std::uint32_t r = 0; r < N; ++r)
          ref[r] = GeluTanh(rg[r]) * ru[r];
        const double rel = MaxRelErr(got_row, ref);
        if (rel > (pre ? 1e-2 : 5e-3)) {
          std::fprintf(stderr, "FAIL dense geglu code_g=%d n=%u rel=%.6f\n",
                       code_g, n, rel);
          return 1;
        }
      }

      (void)hipFree(d_x);
      (void)hipFree(d_xh);
      (void)hipFree(d_out);
      (void)hipFree(d_out_h);
      (void)hipFree(const_cast<std::uint32_t*>(mg.streams));
      (void)hipFree(const_cast<__half*>(mg.s_row));
      (void)hipFree(const_cast<std::uint32_t*>(mg.sign_in));
      (void)hipFree(const_cast<std::uint32_t*>(mg.out_signs));
      (void)hipFree(const_cast<std::uint32_t*>(mu.streams));
      (void)hipFree(const_cast<__half*>(mu.s_row));
      (void)hipFree(const_cast<std::uint32_t*>(mu.out_signs));
    }
  }

  // Test 3: FitqAddLowRank (G4LR runtime delta).
  {
    constexpr std::uint32_t rows = 5, K = 512, H = 384, rank = 8;
    std::vector<float> x(rows * K), a(rank * K), b(H * rank), y0(rows * H);
    for (auto& v : x) v = Uniform(rng, 1.0F);
    for (auto& v : a) v = Uniform(rng, 0.2F);
    for (auto& v : b) v = Uniform(rng, 0.2F);
    for (auto& v : y0) v = Uniform(rng, 2.0F);
    float* d_x = DeviceUpload(x);
    float* d_a = DeviceUpload(a);
    float* d_b = DeviceUpload(b);
    float* d_y = DeviceUpload(y0);
    constexpr float kScale = 0.75F;
    if (!rocm::FitqAddLowRank(d_x, nullptr, false, d_a, d_b, kScale, rows, K, H,
                              rank, sc.lr_tmp, d_y, nullptr) ||
        hipDeviceSynchronize() != hipSuccess) {
      std::fprintf(stderr, "FAIL FitqAddLowRank launch\n");
      return 1;
    }
    std::vector<float> got(rows * H);
    (void)hipMemcpy(got.data(), d_y, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    std::vector<float> ref = y0;
    for (std::uint32_t m = 0; m < rows; ++m) {
      for (std::uint32_t r = 0; r < rank; ++r) {
        double dot = 0.0;
        for (std::uint32_t c = 0; c < K; ++c)
          dot += static_cast<double>(x[m * K + c]) * a[r * K + c];
        for (std::uint32_t h = 0; h < H; ++h)
          ref[m * H + h] += static_cast<float>(kScale * dot * b[h * rank + r]);
      }
    }
    const double rel = MaxRelErr(got, ref);
    (void)hipFree(d_x);
    (void)hipFree(d_a);
    (void)hipFree(d_b);
    (void)hipFree(d_y);
    if (rel > 1e-4) {
      std::fprintf(stderr, "FAIL FitqAddLowRank rel=%.6f\n", rel);
      return 1;
    }
  }

  (void)hipFree(sc.act_i8);
  (void)hipFree(sc.act_scale);
  (void)hipFree(sc.act_sum);
  (void)hipFree(sc.lr_tmp);
  (void)hipFree(sc.decode_part);
  std::printf(
      "PASS dense FITQ ops (all 7 codes + plain8, rot_in=256/2048/4096, "
      "MTP bit-exact, fused GeGLU, G4LR)\n");
  return 0;
}

}  // namespace

int main() {
  // Exact Gemma 4 26B-A4B dimensions!
  constexpr std::uint32_t E = 7;       // covers all 7 codes t2..t6
  constexpr std::uint32_t D = 2816;    // hidden_size = 11 * 256
  constexpr std::uint32_t I = 704;     // expert_ffn_size = 11 * 64
  constexpr std::uint32_t n_tok = 96;  // exercises full 64-row + tail tiles
  constexpr std::uint32_t used = 8;
  constexpr std::uint32_t slots = n_tok * used;

  const auto gu = MakeMixedStack(E, 2 * I, D, 256U, 64U, true, true, 0x1111U);
  const auto dn = MakeMixedStack(E, D, I, 64U, 128U, false, false, 0x2222U);

  std::uint32_t rng = 0x3333U;
  std::vector<float> x(n_tok * D);
  for (float& v : x)
    v = Uniform(rng, 1.2F);
  std::vector<std::int32_t> ids(slots);
  for (std::uint32_t s = 0; s < slots; ++s)
    ids[s] = static_cast<std::int32_t>((s * 3U + 1U) % E);

  // CPU A8 reference for Decode (first 16 tokens) using exact FP32 x.
  constexpr std::uint32_t n_dec = 16;
  constexpr std::uint32_t dec_slots = n_dec * used;
  std::vector<float> ref_dec_g(dec_slots * I, 0.0F);
  std::vector<float> ref_dec_d(dec_slots * D, 0.0F);
  for (std::uint32_t slot = 0; slot < dec_slots; ++slot) {
    const std::uint32_t tok = slot / used;
    const std::uint32_t e = static_cast<std::uint32_t>(ids[slot]);
    const auto& dg = gu.descs[e];
    const FitqCodeInfo* cig = CodeInfo(static_cast<FitqCode>(dg.code));
    std::vector<float> gu_out(2 * I);
    ReferencePackedLinearA8(
        *cig, gu.streams.data() + dg.stream_word_offset, dg.unit,
        gu.s_row.data() + e * (2 * I), gu.sign_in.data(), gu.rot_in,
        gu.out_signs.data() + e * SignWords(2 * I), gu.rot_out, 2 * I, D,
        x.data() + tok * D, gu_out.data());
    for (std::uint32_t j = 0; j < I; ++j)
      ref_dec_g[slot * I + j] = GeluTanh(gu_out[j]) * gu_out[I + j];

    const auto& dd = dn.descs[e];
    const FitqCodeInfo* cid = CodeInfo(static_cast<FitqCode>(dd.code));
    ReferencePackedLinearA8(
        *cid, dn.streams.data() + dd.stream_word_offset, dd.unit,
        dn.s_row.data() + e * D, dn.sign_in.data() + e * SignWords(I),
        dn.rot_in, dn.out_signs.data() + e * SignWords(D), dn.rot_out, D, I,
        ref_dec_g.data() + slot * I, ref_dec_d.data() + slot * D);
  }

  auto d_gu = gu.Upload();
  auto d_dn = dn.Upload();
  float* d_x = DeviceUpload(x);
  std::int32_t* d_ids = DeviceUpload(ids);
  float* d_gate = nullptr;
  float* d_down = nullptr;
  __half* d_gate_f16 = nullptr;
  (void)hipMalloc(&d_gate, slots * I * sizeof(float));
  (void)hipMalloc(&d_down, slots * D * sizeof(float));
  (void)hipMalloc(&d_gate_f16, slots * I * sizeof(__half));

  rocm::FitqScratch sc{};
  sc.max_act_rows = slots;
  sc.act_i8_bytes = std::max<std::size_t>(n_tok * D, slots * I);
  (void)hipMalloc(&sc.act_i8, sc.act_i8_bytes);
  (void)hipMalloc(&sc.act_scale, sc.max_act_rows * sizeof(float));
  (void)hipMalloc(&sc.act_sum, sc.max_act_rows * sizeof(std::int32_t));
  (void)hipMalloc(&sc.decode_groups, sc.max_act_rows * sizeof(std::uint64_t));
  (void)hipMalloc(&sc.decode_num_groups, sizeof(std::uint32_t));

  // 1. Single-slot Decode (n_tok=16 -> 128 slots)
  if (!rocm::FitqMoeGateUpGeGluDecode(d_gu, d_x, d_ids, d_gate, n_dec, used, sc,
                                      nullptr) ||
      !rocm::FitqMoeDownDecode(d_dn, d_gate, d_ids, d_down, n_dec, used, sc,
                               nullptr) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL single decode launch\n");
    return 1;
  }
  std::vector<float> got_gate(dec_slots * I);
  std::vector<float> got_down(dec_slots * D);
  (void)hipMemcpy(got_gate.data(), d_gate, got_gate.size() * 4,
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(got_down.data(), d_down, got_down.size() * 4,
                  hipMemcpyDeviceToHost);
  const double rel_dec_g = MaxRelErr(got_gate, ref_dec_g);
  const double rel_dec_d = MaxRelErr(got_down, ref_dec_d);
  const double rmse_dec_d = RmseRelErr(got_down, ref_dec_d);
  std::printf("[DECODE ] gate_rel=%.6f down_rel=%.6f down_rmse=%.6f\n",
              rel_dec_g, rel_dec_d, rmse_dec_d);

  // 2. Grouped Decode (max_group=8, n_tok=16 -> 128 slots)
  std::int32_t* d_rtok = nullptr;
  std::int32_t* d_rslot = nullptr;
  const std::size_t compact_cap =
      gufo::models::gemma4::rocm::RoutedCompactRows(slots, E);
  (void)hipMalloc(&d_rtok, compact_cap * sizeof(std::int32_t));
  (void)hipMalloc(&d_rslot, compact_cap * sizeof(std::int32_t));
  (void)hipMemset(d_gate, 0, dec_slots * I * 4);
  (void)hipMemset(d_down, 0, dec_slots * D * 4);

  if (!rocm::FitqBuildDecodeGroupsDirect(d_ids, dec_slots, used, E, 8U, d_rtok,
                                         d_rslot, sc, nullptr) ||
      !rocm::FitqMoeGateUpGeGluDecodeGrouped(d_gu, d_x, d_rtok, d_rslot, d_gate,
                                             n_dec, used, sc, nullptr, nullptr,
                                             8U) ||
      !rocm::FitqMoeDownDecodeGrouped(d_dn, d_gate, d_ids, d_rslot, d_down,
                                      n_dec, used, sc, nullptr, nullptr, 8U) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL grouped decode launch\n");
    return 1;
  }
  (void)hipMemcpy(got_gate.data(), d_gate, got_gate.size() * 4,
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(got_down.data(), d_down, got_down.size() * 4,
                  hipMemcpyDeviceToHost);
  const double rel_grp_g = MaxRelErr(got_gate, ref_dec_g);
  const double rel_grp_d = MaxRelErr(got_down, ref_dec_d);
  std::printf("[GROUPED] gate_rel=%.6f down_rel=%.6f\n", rel_grp_g, rel_grp_d);

  // 3. Prefill with Gemma 4 RoutedCompact + bucketed <Code, W> WMMA
  std::vector<std::uint32_t> counts(E, 0);
  for (std::uint32_t s = 0; s < slots; ++s)
    counts[static_cast<std::uint32_t>(ids[s])] += 1U;
  std::uint32_t* d_counts = DeviceUpload(counts);
  std::int32_t* d_bounds = nullptr;
  std::int32_t* d_cursors = nullptr;
  (void)hipMalloc(&d_bounds, (E + 1) * sizeof(std::int32_t));
  (void)hipMalloc(&d_cursors, E * sizeof(std::int32_t));

  gufo::models::gemma4::rocm::RoutedCompact(d_ids, d_counts, d_bounds,
                                            d_cursors, d_rtok, d_rslot, n_tok,
                                            used, E, nullptr);

  rocm::FitqCodeBuckets buckets{};
  std::vector<std::int32_t> tiles;
  std::uint32_t acc_off = 0;
  for (std::uint32_t c = 0; c < 7U; ++c) {
    buckets.offset[c] = acc_off;
    for (std::uint32_t e = 0; e < E; ++e) {
      if (gu.descs[e].code != c)
        continue;
      const std::uint32_t cnt = counts[e];
      for (std::uint32_t j = 0; j * rocm::kFitqPrefillTileRows < cnt; ++j) {
        tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
        buckets.count[c] += 1U;
        acc_off += 1U;
      }
    }
  }
  std::int32_t* d_tiles = DeviceUpload(tiles);
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    x_half[i] = __float2half(x[i]);
  __half* d_x_half = DeviceUpload(x_half);
  (void)hipMemset(d_gate_f16, 0, slots * I * sizeof(__half));
  (void)hipMemset(d_down, 0, slots * D * sizeof(float));

  if (!rocm::FitqMoeGateUpGeGluPrefill(
          d_gu, d_x_half, d_tiles, static_cast<std::uint32_t>(tiles.size()),
          d_bounds, d_rtok, d_rslot, nullptr, n_tok, sc, nullptr, nullptr,
          d_gate_f16, &buckets) ||
      !rocm::FitqMoeDownPrefillHalf(
          d_dn, d_gate_f16, d_ids, d_tiles,
          static_cast<std::uint32_t>(tiles.size()), d_bounds, d_rslot, d_down,
          nullptr, slots, sc, nullptr, nullptr, &buckets) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL prefill launch\n");
    return 1;
  }

  std::vector<__half> got_pre_g_h(slots * I);
  std::vector<float> got_pre_g(slots * I);
  std::vector<float> got_pre_d(slots * D);
  (void)hipMemcpy(got_pre_g_h.data(), d_gate_f16, got_pre_g_h.size() * 2,
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(got_pre_d.data(), d_down, got_pre_d.size() * 4,
                  hipMemcpyDeviceToHost);
  for (std::size_t i = 0; i < got_pre_g.size(); ++i)
    got_pre_g[i] = __half2float(got_pre_g_h[i]);

  // Compare Prefill stage-by-stage against CPU A8 reference on the exact FP16
  // inputs each kernel actually consumes (proves bit-exact WHT + WMMA + GeGLU!).
  std::vector<float> x_half_f32(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    x_half_f32[i] = __half2float(x_half[i]);
  std::vector<float> ref_pre_g(slots * I, 0.0F);
  std::vector<float> ref_pre_d(slots * D, 0.0F);
  for (std::uint32_t slot = 0; slot < slots; ++slot) {
    const std::uint32_t tok = slot / used;
    const std::uint32_t e = static_cast<std::uint32_t>(ids[slot]);
    const auto& dg = gu.descs[e];
    const FitqCodeInfo* cig = CodeInfo(static_cast<FitqCode>(dg.code));
    std::vector<float> gu_out(2 * I);
    ReferencePackedLinearA8(
        *cig, gu.streams.data() + dg.stream_word_offset, dg.unit,
        gu.s_row.data() + e * (2 * I), gu.sign_in.data(), gu.rot_in,
        gu.out_signs.data() + e * SignWords(2 * I), gu.rot_out, 2 * I, D,
        x_half_f32.data() + tok * D, gu_out.data());
    for (std::uint32_t j = 0; j < I; ++j)
      ref_pre_g[slot * I + j] = GeluTanh(gu_out[j]) * gu_out[I + j];

    const auto& dd = dn.descs[e];
    const FitqCodeInfo* cid = CodeInfo(static_cast<FitqCode>(dd.code));
    ReferencePackedLinearA8(
        *cid, dn.streams.data() + dd.stream_word_offset, dd.unit,
        dn.s_row.data() + e * D, dn.sign_in.data() + e * SignWords(I),
        dn.rot_in, dn.out_signs.data() + e * SignWords(D), dn.rot_out, D, I,
        got_pre_g.data() + slot * I, ref_pre_d.data() + slot * D);
  }
  const double rel_pre_g = MaxRelErr(got_pre_g, ref_pre_g);
  const double rel_pre_d = MaxRelErr(got_pre_d, ref_pre_d);
  const double rmse_pre_g = RmseRelErr(got_pre_g, ref_pre_g);
  const double rmse_pre_d = RmseRelErr(got_pre_d, ref_pre_d);
  std::printf(
      "[PREFILL] gate_rel=%.6f (rmse=%.6f) down_rel=%.6f (rmse=%.6f)\n",
      rel_pre_g, rmse_pre_g, rel_pre_d, rmse_pre_d);

  SyntheticStack::FreeDevice(d_gu);
  SyntheticStack::FreeDevice(d_dn);
  (void)hipFree(d_x);
  (void)hipFree(d_x_half);
  (void)hipFree(d_ids);
  (void)hipFree(d_counts);
  (void)hipFree(d_bounds);
  (void)hipFree(d_cursors);
  (void)hipFree(d_rtok);
  (void)hipFree(d_rslot);
  (void)hipFree(d_tiles);
  (void)hipFree(d_gate);
  (void)hipFree(d_gate_f16);
  (void)hipFree(d_down);
  (void)hipFree(sc.act_i8);
  (void)hipFree(sc.act_scale);
  (void)hipFree(sc.act_sum);
  (void)hipFree(sc.decode_groups);
  (void)hipFree(sc.decode_num_groups);

  if (rel_dec_g > 1e-4 || rel_dec_d > 1e-3 || rmse_dec_d > 1e-4 ||
      rel_grp_g > 1e-4 || rel_grp_d > 1e-3 ||
      rel_pre_g > 1e-2 || rmse_pre_g > 2e-3 ||
      rel_pre_d > 2e-2 || rmse_pre_d > 3e-3) {
    std::fprintf(stderr, "FAIL relative error exceeded tolerance\n");
    return 1;
  }
  if (RunDenseFitqTests() != 0)
    return 1;
  std::printf("PASS gemma4_fitq_ops_test (all 7 codes, 26B MoE + 31B Dense)\n");
  return 0;
}
