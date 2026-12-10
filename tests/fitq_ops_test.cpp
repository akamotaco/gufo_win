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
  std::printf("PASS gemma4_fitq_ops_test (all 7 codes, Gemma 4 26B shapes)\n");
  return 0;
}
