// Verifies FITQ ROCm/HIP kernels (FitqMoeGateUpSwiGluDecode, FitqMoeDownDecode,
// FitqMoeGateUpSwiGluPrefill, FitqMoeDownPrefill) against the CPU A8 reference
// across ALL 7 FITQ code types (t2, t2p5, t3, t3p5, t4, t5, t6) mixed inside
// one expert stack.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "fitq/format.hpp"
#include "fitq/reference.hpp"
#include "fitq/rocm/fitq.hpp"

namespace {

using namespace gufo::ext::qwen38_flash_next_fitq;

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
    const auto code = static_cast<FitqCode>(e % static_cast<std::uint32_t>(FitqCode::kCount));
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
    sr = FloatToHalf(0.02F * (1.0F + static_cast<float>(RngNext(rng) & 7U)));

  st.out_signs.resize(static_cast<std::size_t>(E) * SignWords(N));
  for (auto& w : st.out_signs) w = RngNext(rng);

  st.sign_in.resize((shared_sign_in ? 1U : E) * SignWords(K));
  for (auto& w : st.sign_in) w = RngNext(rng);
  return st;
}

}  // namespace

int main() {
  constexpr std::uint32_t E = 7;       // covers all 7 codes t2..t6!
  constexpr std::uint32_t D = 512;     // rot_in = 512
  constexpr std::uint32_t I = 256;     // half_n = 256 (2 blocks of 128), rot_in = 128
  constexpr std::uint32_t n_tok = 160;  // exercises full 64-row WMMA + tail tiles across all 7 codes
  constexpr std::uint32_t used = 3;
  constexpr std::uint32_t slots = n_tok * used;

  const auto gu = MakeMixedStack(E, 2 * I, D, 512U, 128U, true, true, 0x1111U);
  const auto dn = MakeMixedStack(E, D, I, 128U, 128U, false, false, 0x2222U);

  std::uint32_t rng = 0x3333U;
  std::vector<float> x(n_tok * D);
  for (float& v : x) v = Uniform(rng, 1.5F);
  std::vector<std::int32_t> ids(slots);
  for (std::uint32_t s = 0; s < slots; ++s)
    ids[s] = static_cast<std::int32_t>((s * 3U + 1U) % E);

  // CPU A8 reference for gate_up + SwiGLU and down.
  std::vector<float> ref_gate(slots * I, 0.0F);
  std::vector<float> ref_down(slots * D, 0.0F);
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
        x.data() + tok * D, gu_out.data());
    for (std::uint32_t j = 0; j < I; ++j) {
      const float g = gu_out[j];
      const float u = gu_out[I + j];
      ref_gate[slot * I + j] = (g / (1.0F + std::exp(-g))) * u;
    }

    const auto& dd = dn.descs[e];
    const FitqCodeInfo* cid = CodeInfo(static_cast<FitqCode>(dd.code));
    ReferencePackedLinearA8(
        *cid, dn.streams.data() + dd.stream_word_offset, dd.unit,
        dn.s_row.data() + e * D, dn.sign_in.data() + e * SignWords(I),
        dn.rot_in, dn.out_signs.data() + e * SignWords(D), dn.rot_out, D, I,
        ref_gate.data() + slot * I, ref_down.data() + slot * D);
  }

  // Upload to GPU
  auto d_gu = gu.Upload();
  auto d_dn = dn.Upload();
  float* d_x = DeviceUpload(x);
  std::int32_t* d_ids = DeviceUpload(ids);
  float* d_gate = nullptr;
  float* d_down = nullptr;
  (void)hipMalloc(&d_gate, slots * I * sizeof(float));
  (void)hipMalloc(&d_down, slots * D * sizeof(float));

  rocm::FitqScratch sc{};
  sc.max_act_rows = slots;
  sc.act_i8_bytes = std::max<std::size_t>(n_tok * D, slots * I);
  (void)hipMalloc(&sc.act_i8, sc.act_i8_bytes);
  (void)hipMalloc(&sc.act_scale, sc.max_act_rows * sizeof(float));
  (void)hipMalloc(&sc.act_sum, sc.max_act_rows * sizeof(std::int32_t));
  (void)hipMalloc(&sc.decode_groups, sc.max_act_rows * sizeof(std::uint64_t));
  (void)hipMalloc(&sc.decode_num_groups, sizeof(std::uint32_t));

  // 1. Test Decode kernels
  if (!rocm::FitqMoeGateUpSwiGluDecode(d_gu, d_x, d_ids, d_gate, n_tok, used,
                                       sc, nullptr) ||
      !rocm::FitqMoeDownDecode(d_dn, d_gate, d_ids, d_down, n_tok, used, sc,
                               nullptr) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL decode launch\n");
    return 1;
  }

  std::vector<float> got_gate(slots * I);
  std::vector<float> got_down(slots * D);
  (void)hipMemcpy(got_gate.data(), d_gate, got_gate.size() * 4, hipMemcpyDeviceToHost);
  (void)hipMemcpy(got_down.data(), d_down, got_down.size() * 4, hipMemcpyDeviceToHost);

  auto max_rel = [](const std::vector<float>& a, const std::vector<float>& b) {
    double me = 0.0, mr = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      me = std::max<double>(me, std::fabs(a[i] - b[i]));
      mr = std::max<double>(mr, std::fabs(b[i]));
    }
    return me / std::max(1e-9, mr);
  };

  auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0.0, sr = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
      se += d * d;
      sr += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(se / std::max(1e-18, sr));
  };

  const double rel_dec_g = max_rel(got_gate, ref_gate);
  const double rel_dec_d = max_rel(got_down, ref_down);
  const double rmse_dec_d = rel_rmse(got_down, ref_down);
  std::printf("[DECODE ] gate_rel=%.6f down_rel=%.6f down_rmse=%.6f\n",
              rel_dec_g, rel_dec_d, rmse_dec_d);

  // 2. Test Prefill compacted kernels
  std::vector<std::int32_t> bounds(E + 1, 0);
  std::vector<std::vector<std::int32_t>> by_e(E);
  for (std::uint32_t s = 0; s < slots; ++s)
    by_e[ids[s]].push_back(static_cast<std::int32_t>(s));
  std::vector<std::int32_t> rows_tok, rows_slot, tiles;
  for (std::uint32_t e = 0; e < E; ++e) {
    bounds[e] = static_cast<std::int32_t>(rows_slot.size());
    for (std::int32_t s : by_e[e]) {
      rows_slot.push_back(s);
      rows_tok.push_back(s / static_cast<std::int32_t>(used));
    }
    const std::uint32_t cnt = static_cast<std::uint32_t>(by_e[e].size());
    for (std::uint32_t j = 0; j * rocm::kFitqPrefillTileRows < cnt; ++j)
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
  }
  bounds[E] = static_cast<std::int32_t>(rows_slot.size());

  std::int32_t* d_bounds = DeviceUpload(bounds);
  std::int32_t* d_rtok = DeviceUpload(rows_tok);
  std::int32_t* d_rslot = DeviceUpload(rows_slot);
  std::int32_t* d_tiles = DeviceUpload(tiles);
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    x_half[i] = __float2half(x[i]);
  __half* d_x_half = DeviceUpload(x_half);
  (void)hipMemset(d_gate, 0, slots * I * 4);
  (void)hipMemset(d_down, 0, slots * D * 4);

  if (!rocm::FitqMoeGateUpSwiGluPrefill(
          d_gu, d_x_half, d_tiles, static_cast<std::uint32_t>(tiles.size()),
          d_bounds, d_rtok, d_rslot, d_gate, n_tok, sc, nullptr) ||
      !rocm::FitqMoeDownPrefill(
          d_dn, d_gate, d_ids, d_tiles, static_cast<std::uint32_t>(tiles.size()),
          d_bounds, d_rslot, d_down, nullptr, slots, sc, nullptr) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL prefill launch\n");
    return 1;
  }

  (void)hipMemcpy(got_gate.data(), d_gate, got_gate.size() * 4, hipMemcpyDeviceToHost);
  (void)hipMemcpy(got_down.data(), d_down, got_down.size() * 4, hipMemcpyDeviceToHost);
  const double rel_pre_g = max_rel(got_gate, ref_gate);
  const double rel_pre_d = max_rel(got_down, ref_down);
  std::printf("[PREFILL] gate_rel=%.6f down_rel=%.6f\n", rel_pre_g, rel_pre_d);

  // 3. Test Prefill compacted kernels with F16 intermediate gate buffer
  __half* d_gate_half = nullptr;
  (void)hipMalloc(&d_gate_half, slots * I * sizeof(__half));
  (void)hipMemset(d_gate_half, 0, slots * I * sizeof(__half));
  (void)hipMemset(d_down, 0, slots * D * 4);
  if (!rocm::FitqMoeGateUpSwiGluPrefill(
          d_gu, d_x_half, d_tiles, static_cast<std::uint32_t>(tiles.size()),
          d_bounds, d_rtok, d_rslot, nullptr, n_tok, sc, nullptr, nullptr,
          d_gate_half) ||
      !rocm::FitqMoeDownPrefillHalf(
          d_dn, d_gate_half, d_ids, d_tiles,
          static_cast<std::uint32_t>(tiles.size()), d_bounds, d_rslot, d_down,
          nullptr, slots, sc, nullptr) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL prefill-f16 launch\n");
    return 1;
  }
  std::vector<__half> got_gate_h(slots * I);
  (void)hipMemcpy(got_gate_h.data(), d_gate_half,
                  got_gate_h.size() * sizeof(__half), hipMemcpyDeviceToHost);
  for (std::size_t i = 0; i < got_gate.size(); ++i)
    got_gate[i] = __half2float(got_gate_h[i]);
  (void)hipMemcpy(got_down.data(), d_down, got_down.size() * 4,
                  hipMemcpyDeviceToHost);
  const double rel_pref16_g = max_rel(got_gate, ref_gate);
  const double rel_pref16_d = max_rel(got_down, ref_down);
  std::printf("[PREF16 ] gate_rel=%.6f down_rel=%.6f\n", rel_pref16_g,
              rel_pref16_d);
  // 3b. Test Bucketed <Code, W> Prefill with F16 intermediate + F16 output (256-row down + half4 stores)
  rocm::FitqCodeBuckets buckets{};
  std::vector<std::int32_t> bucket_tiles;
  for (int c = 0; c < 7; ++c) {
    buckets.offset[c] = static_cast<std::uint32_t>(bucket_tiles.size());
    for (std::uint32_t e = 0; e < E; ++e) {
      if (gu.descs[e].code != static_cast<std::uint8_t>(c))
        continue;
      const std::uint32_t cnt = static_cast<std::uint32_t>(by_e[e].size());
      for (std::uint32_t j = 0; j * rocm::kFitqPrefillTileRows < cnt; ++j)
        bucket_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
    buckets.count[c] =
        static_cast<std::uint32_t>(bucket_tiles.size()) - buckets.offset[c];
  }
  std::int32_t* d_btiles = DeviceUpload(bucket_tiles);
  __half* d_down_half = nullptr;
  (void)hipMalloc(&d_down_half, slots * D * sizeof(__half));
  (void)hipMemset(d_gate_half, 0, slots * I * sizeof(__half));
  (void)hipMemset(d_down_half, 0, slots * D * sizeof(__half));
  if (!rocm::FitqMoeGateUpSwiGluPrefill(
          d_gu, d_x_half, d_btiles, static_cast<std::uint32_t>(bucket_tiles.size()),
          d_bounds, d_rtok, d_rslot, nullptr, n_tok, sc, nullptr, nullptr,
          d_gate_half, &buckets) ||
      !rocm::FitqMoeDownPrefillHalf(
          d_dn, d_gate_half, d_ids, d_btiles,
          static_cast<std::uint32_t>(bucket_tiles.size()), d_bounds, d_rslot,
          nullptr, d_down_half, slots, sc, nullptr, nullptr, &buckets) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL bucketed prefill-f16 launch\n");
    return 1;
  }
  (void)hipMemcpy(got_gate_h.data(), d_gate_half,
                  got_gate_h.size() * sizeof(__half), hipMemcpyDeviceToHost);
  for (std::size_t i = 0; i < got_gate.size(); ++i)
    got_gate[i] = __half2float(got_gate_h[i]);
  std::vector<__half> got_down_h(slots * D);
  (void)hipMemcpy(got_down_h.data(), d_down_half,
                  got_down_h.size() * sizeof(__half), hipMemcpyDeviceToHost);
  for (std::size_t i = 0; i < got_down.size(); ++i)
    got_down[i] = __half2float(got_down_h[i]);
  const double rel_bkt_g = max_rel(got_gate, ref_gate);
  const double rel_bkt_d = max_rel(got_down, ref_down);
  std::printf("[BKT-F16] gate_rel=%.6f down_rel=%.6f\n", rel_bkt_g, rel_bkt_d);
  (void)hipFree(d_btiles);
  (void)hipFree(d_down_half);
  (void)hipFree(d_gate_half);

  // 4. Test Direct Grouped Decode kernels (m <= 8, replaces CompactRoutes)
  (void)hipMemset(d_gate, 0, slots * I * 4);
  (void)hipMemset(d_down, 0, slots * D * 4);
  if (!rocm::FitqBuildDecodeGroupsDirect(d_ids, slots, used, E, 8U, d_rtok,
                                         d_rslot, sc, nullptr) ||
      !rocm::FitqMoeGateUpSwiGluDecodeGrouped(d_gu, d_x, d_rtok, d_rslot, d_gate,
                                              n_tok, used, sc, nullptr, nullptr,
                                              8U) ||
      !rocm::FitqMoeDownDecodeGrouped(d_dn, d_gate, d_ids, d_rslot, d_down,
                                      n_tok, used, sc, nullptr, nullptr, 8U) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "FAIL direct grouped decode launch\n");
    return 1;
  }
  (void)hipMemcpy(got_gate.data(), d_gate, got_gate.size() * 4,
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(got_down.data(), d_down, got_down.size() * 4,
                  hipMemcpyDeviceToHost);
  const double rel_grp_g = max_rel(got_gate, ref_gate);
  const double rel_grp_d = max_rel(got_down, ref_down);
  std::printf("[GRP-8  ] gate_rel=%.6f down_rel=%.6f\n", rel_grp_g, rel_grp_d);

  // 5. Test K=2560 single-pass 640-thread rot_in=512 kernel parity
  double rel_rot2560 = 0.0;
  {
    constexpr std::uint32_t K2 = 2560;
    constexpr std::uint32_t R2 = 8;
    std::vector<float> x2(R2 * K2);
    for (float& v : x2) v = Uniform(rng, 1.5F);
    std::vector<std::uint32_t> sig2(SignWords(K2));
    for (auto& w : sig2) w = RngNext(rng);
    float* d_x2 = DeviceUpload(x2);
    std::uint32_t* d_sig2 = DeviceUpload(sig2);
    std::int8_t* d_i8_2 = nullptr;
    float* d_sc2 = nullptr;
    std::int32_t* d_sm2 = nullptr;
    (void)hipMalloc(&d_i8_2, R2 * K2);
    (void)hipMalloc(&d_sc2, R2 * sizeof(float));
    (void)hipMalloc(&d_sm2, R2 * sizeof(std::int32_t));
    if (!rocm::FitqRotateQuantizeA8(d_x2, d_sig2, nullptr, R2, K2, 512U, d_i8_2,
                                    d_sc2, d_sm2, nullptr) ||
        hipDeviceSynchronize() != hipSuccess) {
      std::fprintf(stderr, "FAIL rot512 k2560 launch\n");
      return 1;
    }
    std::vector<std::int8_t> got_i8(R2 * K2);
    std::vector<float> got_sc(R2);
    std::vector<std::int32_t> got_sm(R2);
    (void)hipMemcpy(got_i8.data(), d_i8_2, R2 * K2, hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_sc.data(), d_sc2, R2 * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_sm.data(), d_sm2, R2 * 4, hipMemcpyDeviceToHost);
    // Reference CPU FWHT-512 + A8 quantize on row 0..R2-1
    for (std::uint32_t r = 0; r < R2; ++r) {
      std::vector<double> v(K2);
      for (std::uint32_t c = 0; c < K2; ++c) {
        const bool neg = ((sig2[c >> 5] >> (c & 31U)) & 1U) != 0U;
        v[c] = neg ? -x2[r * K2 + c] : x2[r * K2 + c];
      }
      for (std::uint32_t base = 0; base < K2; base += 512U) {
        for (std::uint32_t h = 1; h < 512U; h <<= 1) {
          for (std::uint32_t i = 0; i < 512U; i += h << 1) {
            for (std::uint32_t j = 0; j < h; ++j) {
              const double a = v[base + i + j], b = v[base + i + j + h];
              v[base + i + j] = a + b;
              v[base + i + j + h] = a - b;
            }
          }
        }
      }
      const double inv_s512 = 1.0 / std::sqrt(512.0);
      double amax = 1e-8;
      for (double& xval : v) {
        xval *= inv_s512;
        amax = std::max(amax, std::fabs(xval));
      }
      std::int32_t ref_sum = 0;
      for (std::uint32_t c = 0; c < K2; ++c) {
        int q = static_cast<int>(std::llround(v[c] * (127.0 / amax)));
        q = std::max(-127, std::min(127, q));
        ref_sum += q;
        const double deq_ref = static_cast<double>(q) * (amax / 127.0);
        const double deq_got = static_cast<double>(got_i8[r * K2 + c]) * got_sc[r];
        rel_rot2560 = std::max(rel_rot2560, std::fabs(deq_got - deq_ref) / amax);
      }
      if (std::abs(got_sm[r] - ref_sum) > 4) {
        std::fprintf(stderr, "FAIL rot512 k2560 sum mismatch row %u: got=%d ref=%d\n",
                     r, got_sm[r], ref_sum);
        return 1;
      }
    }
    std::printf("[ROT2560] max_rel=%.6f\n", rel_rot2560);
    (void)hipFree(d_x2);
    (void)hipFree(d_sig2);
    (void)hipFree(d_i8_2);
    (void)hipFree(d_sc2);
    (void)hipFree(d_sm2);
  }

  SyntheticStack::FreeDevice(d_gu);
  SyntheticStack::FreeDevice(d_dn);
  (void)hipFree(d_x);
  (void)hipFree(d_x_half);
  (void)hipFree(d_ids);
  (void)hipFree(d_gate);
  (void)hipFree(d_down);
  (void)hipFree(sc.act_i8);
  (void)hipFree(sc.act_scale);
  (void)hipFree(sc.act_sum);
  (void)hipFree(sc.decode_groups);
  (void)hipFree(sc.decode_num_groups);
  (void)hipFree(d_bounds);
  (void)hipFree(d_rtok);
  (void)hipFree(d_rslot);
  (void)hipFree(d_tiles);

  if (rel_dec_g > 1e-4 || rel_dec_d > 1e-3 || rmse_dec_d > 1e-4 ||
      rel_grp_g > 1e-4 || rel_grp_d > 1e-3 ||
      rel_pre_g > 1e-2 || rel_pre_d > 1e-2 ||
      rel_pref16_g > 1e-2 || rel_pref16_d > 1e-2 ||
      rel_bkt_g > 1e-2 || rel_bkt_d > 1e-2 ||
      rel_rot2560 > 1e-2) {
    std::fprintf(stderr, "FAIL accuracy exceeded tolerance\n");
    return 1;
  }
  std::printf("ALL FITQ ROCM OPS TESTS PASSED\n");
  return 0;
}
