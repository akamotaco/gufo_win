#pragma once

// Shared FITQ MoE compacted prefill kernels for AMD gfx11 wave32 using RDNA3
// matrix-core v_wmma_i32_16x16x16_iu8_w32 (BN=64, BK=16), bucketed `<Code, W>`
// specialization, and vectorized half4/float4 epilogues.
//
// NOTE: Include inside an extension-private anonymous namespace AFTER
// `<fitq_common/rocm/trellis_gfx11.cuh>`.

constexpr std::uint32_t kPrefillBkTiles = 16U;  // 16 K-tiles = 256 cols per stage

template <int Code, int StaticW>
__device__ __forceinline__ void WmmaChunkTemplated(
    std::uint8_t dyn_code, std::uint32_t dyn_W,
    const std::uint32_t* __restrict__ expert_streams,
    const int32x4_t (&s_b)[kPrefillBkTiles][4][16], std::uint32_t ti,
    int sub_lane, int half_id, int half_base, std::uint32_t nt_k,
    std::uint32_t tj0, std::uint32_t n_tj, int live_tok_tiles,
    int32x8_t acc[4]) {
  const std::uint64_t row_base = static_cast<std::uint64_t>(ti) * nt_k + tj0;
  const std::uint64_t tile_stride =
      (Code >= 0) ? static_cast<std::uint64_t>(StaticW)
                  : static_cast<std::uint64_t>(dyn_W);
  const auto load_w = [&](const std::uint32_t* ptr) {
    if constexpr (Code >= 0)
      return LoadTileWordsStatic<Code>(ptr, sub_lane);
    else
      return LoadTileWordsDynamic(dyn_code, ptr, sub_lane);
  };
  const auto decode_w = [&](const TileWords& tw, std::uint32_t qm[4]) {
    if constexpr (Code >= 0)
      DecodeTileFromWordsStatic<Code>(tw, sub_lane, half_base, qm);
    else
      DecodeTileFromWordsDynamic(dyn_code, tw, sub_lane, half_base, qm);
  };

  const std::uint32_t dt0_mine = (half_id == 0 || n_tj <= 1U) ? 0U : 1U;
  TileWords cur = load_w(expert_streams + (row_base + dt0_mine) * tile_stride);
#pragma clang loop unroll(disable)
  for (std::uint32_t dt = 0; dt < n_tj; dt += 2U) {
    const bool has_pair = (dt + 1U < n_tj);
    std::uint32_t qm[4];
    decode_w(cur, qm);
    if (dt + 2U < n_tj) {
      const bool next_pair = (dt + 3U < n_tj);
      const std::uint32_t dt_next =
          (half_id == 0 || !next_pair) ? (dt + 2U) : (dt + 3U);
      cur = load_w(expert_streams + (row_base + dt_next) * tile_stride);
    }
    std::uint32_t qo[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      qo[k] = XorLane16U32(qm[k]);
    int32x4_t a0, a1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
      a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < live_tok_tiles) {
        acc[j] = WmmaI8(a0, s_b[dt][j][sub_lane], acc[j]);
        if (has_pair)
          acc[j] = WmmaI8(a1, s_b[dt + 1U][j][sub_lane], acc[j]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}

// ---- Kernel 4a: Prefill compacted gate_up (64-row block) + Act (BN=64) ----
template <typename ActOp, int Code, int StaticW>
__global__ __launch_bounds__(256, 3) void FitqMoeGateUpPrefill64Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int is_up = wave >> 2;
  const int r_wave = wave & 3;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];
    struct {
      float g[8][64];
      float u[8][64];
    } epi;
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_tok[64];
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_srg[64];
  __shared__ float s_sru[64];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      const std::int32_t tok = rows_token[row0 + tid];
      s_slot[tid] = slot;
      s_tok[tid] = tok;
      if (slot >= 0) {
        s_sc[tid] = act_scale[tok] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_tok[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t rg = blk * 64U + static_cast<std::uint32_t>(tid);
    s_srg[tid] = __half2float(sr_e[rg]);
    s_sru[tid] = __half2float(sr_e[half_n + rg]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 4U + static_cast<std::uint32_t>(r_wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    const std::uint32_t total = live_m_padded * 16U;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total;
         idx += 256U) {
      const std::uint32_t m = idx >> 4;
      const std::uint32_t dt = idx & 15U;
      if (dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_tok[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
        if (is_up == 0) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.g[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_srg[rl];
          }
        } else {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.u[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_sru[rl];
          }
        }
      }
      __syncthreads();
      if (wave < n_grp) {
        float* buf = (half_id == 0) ? sh.epi.g[wave] : sh.epi.u[wave];
        const std::uint32_t row_base =
            (half_id == 0) ? (blk * 64U) : (half_n + blk * 64U);
        UnrotateOut64HalfWave(buf, os_e, row_base, st.rot_out, sub_lane);
      }
      __syncthreads();
      if (out_f32 == nullptr && out_f16 != nullptr) {
        const int total_v4 = n_grp * 16;
        if (tid < total_v4) {
          const int dmi = tid >> 4;
          const int r0 = (tid & 15) << 2;
          const float sw0 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 0], sh.epi.u[dmi][r0 + 0]);
          const float sw1 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 1], sh.epi.u[dmi][r0 + 1]);
          const float sw2 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 2], sh.epi.u[dmi][r0 + 2]);
          const float sw3 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 3], sh.epi.u[dmi][r0 + 3]);
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 64U;
          reinterpret_cast<uint2*>(out_f16 + out_base)[r0 >> 2] =
              PackHalf4(sw0, sw1, sw2, sw3);
        }
      } else {
        const int total_out = n_grp * 64;
        for (int idx = tid; idx < total_out; idx += 256) {
          const int dmi = idx >> 6;
          const int r = idx & 63;
          const float sw = ActOp::Prefill(sh.epi.g[dmi][r], sh.epi.u[dmi][r]);
          const std::size_t out_idx =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 64U + static_cast<std::uint32_t>(r);
          if (out_f32 != nullptr)
            out_f32[out_idx] = sw;
          if (out_f16 != nullptr)
            out_f16[out_idx] = __float2half(sw);
        }
      }
      if (tok_group + 8 < m_rows)
        __syncthreads();
    }
  }
}

// ---- Kernel 4b: Prefill compacted gate_up (128-row block) + Act (BN=64) ----
template <typename ActOp, int Code, int StaticW>
__global__ __launch_bounds__(512, 2) void FitqMoeGateUpPrefill128Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int is_up = wave >> 3;
  const int r_wave = wave & 7;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];
    struct {
      float g[8][128];
      float u[8][128];
    } epi;
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_tok[64];
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_srg[128];
  __shared__ float s_sru[128];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      const std::int32_t tok = rows_token[row0 + tid];
      s_slot[tid] = slot;
      s_tok[tid] = tok;
      if (slot >= 0) {
        s_sc[tid] = act_scale[tok] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_tok[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
  }
  if (tid < 128) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t rg = blk * 128U + static_cast<std::uint32_t>(tid);
    s_srg[tid] = __half2float(sr_e[rg]);
    s_sru[tid] = __half2float(sr_e[half_n + rg]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 8U + static_cast<std::uint32_t>(r_wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    {
      const std::uint32_t m = static_cast<std::uint32_t>(tid) >> 4;
      const std::uint32_t dt = static_cast<std::uint32_t>(tid) & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_tok[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    if (live_m_padded > 32U) {
      const std::uint32_t idx = 512U + static_cast<std::uint32_t>(tid);
      const std::uint32_t m = idx >> 4;
      const std::uint32_t dt = idx & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_tok[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
        if (is_up == 0) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.g[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_srg[rl];
          }
        } else {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const int rl = r_wave * 16 + 2 * l + half_id;
            sh.epi.u[dm][rl] =
                (static_cast<float>(acc[j][l]) - ct) * sc * s_sru[rl];
          }
        }
      }
      __syncthreads();
      if (r_wave < n_grp) {
        if (is_up == 0) {
          UnrotateOut128Wave(sh.epi.g[r_wave], os_e, blk * 128U, st.rot_out,
                             lane);
        } else {
          UnrotateOut128Wave(sh.epi.u[r_wave], os_e, half_n + blk * 128U,
                             st.rot_out, lane);
        }
      }
      __syncthreads();
      if (out_f32 == nullptr && out_f16 != nullptr) {
        const int total_v4 = n_grp * 32;
        if (tid < total_v4) {
          const int dmi = tid >> 5;
          const int r0 = (tid & 31) << 2;
          const float sw0 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 0], sh.epi.u[dmi][r0 + 0]);
          const float sw1 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 1], sh.epi.u[dmi][r0 + 1]);
          const float sw2 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 2], sh.epi.u[dmi][r0 + 2]);
          const float sw3 =
              ActOp::Prefill(sh.epi.g[dmi][r0 + 3], sh.epi.u[dmi][r0 + 3]);
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 128U;
          reinterpret_cast<uint2*>(out_f16 + out_base)[r0 >> 2] =
              PackHalf4(sw0, sw1, sw2, sw3);
        }
      } else {
        const int total_out = n_grp * 128;
        for (int idx = tid; idx < total_out; idx += 512) {
          const int dmi = idx >> 7;
          const int r = idx & 127;
          const float sw = ActOp::Prefill(sh.epi.g[dmi][r], sh.epi.u[dmi][r]);
          const std::size_t out_idx =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * half_n +
              blk * 128U + static_cast<std::uint32_t>(r);
          if (out_f32 != nullptr)
            out_f32[out_idx] = sw;
          if (out_f16 != nullptr)
            out_f16[out_idx] = __float2half(sw);
        }
      }
      if (tok_group + 8 < m_rows)
        __syncthreads();
    }
  }
}

// ---- Kernel 5a: Prefill compacted 256-row down + R_out^-1 (BN=64 WMMA) ----
template <int Code, int StaticW>
__global__ __launch_bounds__(512, 2) void FitqMoeDownPrefill256Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk256 = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int half_blk = wave >> 3;
  const int r_wave = wave & 7;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];
    float y[2][8][128];
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_sr[256];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      s_slot[tid] = slot;
      if (slot >= 0) {
        s_sc[tid] = act_scale[slot] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[slot]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
  }
  if (tid < 256) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    s_sr[tid] =
        __half2float(sr_e[blk256 * 256U + static_cast<std::uint32_t>(tid)]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti = blk256 * 16U + static_cast<std::uint32_t>(wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    {
      const std::uint32_t m = static_cast<std::uint32_t>(tid) >> 4;
      const std::uint32_t dt = static_cast<std::uint32_t>(tid) & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_slot[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    if (live_m_padded > 32U) {
      const std::uint32_t idx = 512U + static_cast<std::uint32_t>(tid);
      const std::uint32_t m = idx >> 4;
      const std::uint32_t dt = idx & 15U;
      if (m < live_m_padded && dt < n_tj) {
        sh.b[dt][m >> 4][m & 15U] =
            (static_cast<int>(m) < m_rows)
                ? act_v4[static_cast<std::size_t>(s_slot[m]) * nt_k + tj0 + dt]
                : int32x4_t{0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
        const float* sr_half = s_sr + half_blk * 128;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int rl = r_wave * 16 + 2 * l + half_id;
          sh.y[half_blk][dm][rl] =
              (static_cast<float>(acc[j][l]) - ct) * sc * sr_half[rl];
        }
      }
      __syncthreads();
      if (r_wave < n_grp) {
        UnrotateOut128Wave(
            sh.y[half_blk][r_wave], os_e,
            blk256 * 256U + static_cast<std::uint32_t>(half_blk) * 128U,
            st.rot_out, lane);
      }
      __syncthreads();
      if (out_f32 != nullptr && out_f16 == nullptr) {
        const int total_v4 = n_grp * 64;
        if (tid < total_v4) {
          const int dmi = tid >> 6;
          const int r0 = (tid & 63) << 2;
          const int hb = r0 >> 7;
          const int ri = r0 & 127;
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
              blk256 * 256U;
          reinterpret_cast<float4*>(out_f32 + out_base)[r0 >> 2] =
              make_float4(sh.y[hb][dmi][ri + 0], sh.y[hb][dmi][ri + 1],
                          sh.y[hb][dmi][ri + 2], sh.y[hb][dmi][ri + 3]);
        }
      } else if (out_f32 == nullptr && out_f16 != nullptr) {
        const int total_v4 = n_grp * 64;
        if (tid < total_v4) {
          const int dmi = tid >> 6;
          const int r0 = (tid & 63) << 2;
          const int hb = r0 >> 7;
          const int ri = r0 & 127;
          const std::size_t out_base =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
              blk256 * 256U;
          reinterpret_cast<uint2*>(out_f16 + out_base)[r0 >> 2] = PackHalf4(
              sh.y[hb][dmi][ri + 0], sh.y[hb][dmi][ri + 1],
              sh.y[hb][dmi][ri + 2], sh.y[hb][dmi][ri + 3]);
        }
      } else {
        const int total_out = n_grp * 256;
        for (int idx = tid; idx < total_out; idx += 512) {
          const int dmi = idx >> 8;
          const int r = idx & 255;
          const float v = sh.y[r >> 7][dmi][r & 127];
          const std::size_t out_idx =
              static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
              blk256 * 256U + static_cast<std::uint32_t>(r);
          if (out_f32 != nullptr)
            out_f32[out_idx] = v;
          if (out_f16 != nullptr)
            out_f16[out_idx] = __float2half(v);
        }
      }
      if (tok_group + 8 < m_rows)
        __syncthreads();
    }
  }
}

// ---- Kernel 5b: Fallback 128-row Prefill down (when N % 256 != 0) ----
template <int Code, int StaticW>
__global__ __launch_bounds__(256, 3) void FitqMoeDownPrefillKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t blk = blockIdx.x;
  const std::int32_t tile_code = tiles[blockIdx.y];
  const std::uint32_t e = static_cast<std::uint32_t>(tile_code & 0xFFFF);
  const std::uint32_t t_idx = static_cast<std::uint32_t>(tile_code >> 16);
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub_lane = lane & 15;
  const int half_id = lane >> 4;
  const int half_base = lane & 16;

  const std::int32_t b_start = bounds[e];
  const std::int32_t b_end = bounds[e + 1];
  const std::int32_t row0 =
      b_start + static_cast<std::int32_t>(t_idx * kFitqPrefillTileRows);
  const int m_cap = min(static_cast<int>(kFitqPrefillTileRows),
                        max(0, static_cast<int>(b_end - row0)));
  if (m_cap <= 0)
    return;

  const std::uint32_t nt_k = st.K >> 4;

  union SharedBuf {
    int32x4_t b[kPrefillBkTiles][4][16];
    float y[8][128];
  };
  __shared__ SharedBuf sh;
  __shared__ std::int32_t s_slot[64];
  __shared__ float s_sc[64];
  __shared__ float s_ct[64];
  __shared__ float s_sr[128];

  const FitqExpertDesc d = st.descs[e];
  if (tid < 64) {
    if (tid < m_cap) {
      const std::int32_t slot = rows_slot[row0 + tid];
      s_slot[tid] = slot;
      if (slot >= 0) {
        s_sc[tid] = act_scale[slot] * d.unit;
        s_ct[tid] = d.c_shift * static_cast<float>(act_sum[slot]);
      } else {
        s_sc[tid] = 0.0F;
        s_ct[tid] = 0.0F;
      }
    } else {
      s_slot[tid] = -1;
      s_sc[tid] = 0.0F;
      s_ct[tid] = 0.0F;
    }
  }
  if (tid < 128) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    s_sr[tid] = __half2float(sr_e[blk * 128U + static_cast<std::uint32_t>(tid)]);
  }
  __syncthreads();

  int m_rows = 0;
  for (int m = 0; m < m_cap; ++m) {
    if (s_slot[m] >= 0)
      ++m_rows;
    else
      break;
  }
  if (m_rows == 0)
    return;

  const int live_tok_tiles = (m_rows + 15) >> 4;
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(wave);

  int32x8_t acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

  const auto* act_v4 = reinterpret_cast<const int32x4_t*>(act_i8);
  const std::uint32_t live_m_padded =
      static_cast<std::uint32_t>(live_tok_tiles) * 16U;
  for (std::uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
    const std::uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
    const std::uint32_t total = live_m_padded * n_tj;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total;
         idx += 256U) {
      const std::uint32_t m = idx / n_tj;
      const std::uint32_t dt = idx - m * n_tj;
      const int j = static_cast<int>(m >> 4);
      const int tm = static_cast<int>(m & 15U);
      if (static_cast<int>(m) < m_rows) {
        sh.b[dt][j][tm] =
            act_v4[static_cast<std::size_t>(s_slot[m]) * nt_k + tj0 + dt];
      } else {
        sh.b[dt][j][tm] = {0, 0, 0, 0};
      }
    }
    __syncthreads();
    WmmaChunkTemplated<Code, StaticW>(d.code, d.W, e_streams, sh.b, ti,
                                      sub_lane, half_id, half_base, nt_k, tj0,
                                      n_tj, live_tok_tiles, acc);
    __syncthreads();
  }

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j >= live_tok_tiles)
      break;
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
      const int tok_group = j * 16 + half_t * 8;
      if (tok_group >= m_rows)
        break;
      const int n_grp = min(8, m_rows - tok_group);
      const int dm = sub_lane - half_t * 8;
      if (dm >= 0 && dm < n_grp) {
        const float sc = s_sc[tok_group + dm];
        const float ct = s_ct[tok_group + dm];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int rl = wave * 16 + 2 * l + half_id;
          sh.y[dm][rl] = (static_cast<float>(acc[j][l]) - ct) * sc * s_sr[rl];
        }
      }
      __syncthreads();
      if (wave < n_grp) {
        UnrotateOut128Wave(sh.y[wave], os_e, blk * 128U, st.rot_out, lane);
      }
      __syncthreads();
      const int total_out = n_grp * 128;
      for (int idx = tid; idx < total_out; idx += 256) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        const std::size_t out_idx =
            static_cast<std::size_t>(s_slot[tok_group + dmi]) * st.N +
            blk * 128U + static_cast<std::uint32_t>(r);
        const float v = sh.y[dmi][r];
        if (out_f32 != nullptr)
          out_f32[out_idx] = v;
        if (out_f16 != nullptr)
          out_f16[out_idx] = __float2half(v);
      }
      __syncthreads();
    }
  }
}

template <typename ActOp, bool Allow64Row, int Code, int StaticW>
void LaunchGateUpPrefillCode(const FitqExpertStack& gate_up,
                             const FitqScratch& scratch,
                             const std::int32_t* tiles, std::uint32_t n_tiles,
                             const std::int32_t* bounds,
                             const std::int32_t* rows_token,
                             const std::int32_t* rows_slot, float* out_f32,
                             __half* out_f16, hipStream_t stream) {
  const std::uint32_t half_n = gate_up.N >> 1;
  if constexpr (Allow64Row) {
    if (gate_up.rot_out == 64U || (half_n % 128U) != 0U) {
      const dim3 grid(half_n / 64U, n_tiles);
      FitqMoeGateUpPrefill64Kernel<ActOp, Code, StaticW>
          <<<grid, 256, 0, stream>>>(
              gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum,
              tiles, bounds, rows_token, rows_slot, out_f32, out_f16);
      return;
    }
  }
  const dim3 grid(half_n / 128U, n_tiles);
  FitqMoeGateUpPrefill128Kernel<ActOp, Code, StaticW><<<grid, 512, 0, stream>>>(
      gate_up, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
      bounds, rows_token, rows_slot, out_f32, out_f16);
}

template <int Code, int StaticW>
void LaunchDownPrefillCode(const FitqExpertStack& down,
                           const FitqScratch& scratch,
                           const std::int32_t* tiles, std::uint32_t n_tiles,
                           const std::int32_t* bounds,
                           const std::int32_t* rows_slot, float* out_f32,
                           __half* out_f16, hipStream_t stream) {
  if ((down.N % 256U) == 0U) {
    const dim3 grid(down.N / 256U, n_tiles);
    FitqMoeDownPrefill256Kernel<Code, StaticW><<<grid, 512, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
        bounds, rows_slot, out_f32, out_f16);
  } else {
    const dim3 grid(down.N / 128U, n_tiles);
    FitqMoeDownPrefillKernel<Code, StaticW><<<grid, 256, 0, stream>>>(
        down, scratch.act_i8, scratch.act_scale, scratch.act_sum, tiles,
        bounds, rows_slot, out_f32, out_f16);
  }
}

template <typename ActOp, bool Allow64Row>
void LaunchGateUpPrefillBuckets(
    const FitqExpertStack& gate_up, const FitqScratch& scratch,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* bounds, const std::int32_t* rows_token,
    const std::int32_t* rows_slot, float* out_f32, __half* out_f16,
    const FitqCodeBuckets* buckets, hipStream_t stream) {
  if (buckets == nullptr) {
    LaunchGateUpPrefillCode<ActOp, Allow64Row, -1, 0>(
        gate_up, scratch, tiles, n_tiles, bounds, rows_token, rows_slot,
        out_f32, out_f16, stream);
    return;
  }
  if (buckets->count[4] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 4, 32>(
        gate_up, scratch, tiles + buckets->offset[4], buckets->count[4], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
  if (buckets->count[5] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 5, 40>(
        gate_up, scratch, tiles + buckets->offset[5], buckets->count[5], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
  if (buckets->count[3] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 3, 28>(
        gate_up, scratch, tiles + buckets->offset[3], buckets->count[3], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
  if (buckets->count[6] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 6, 48>(
        gate_up, scratch, tiles + buckets->offset[6], buckets->count[6], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
  if (buckets->count[2] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 2, 24>(
        gate_up, scratch, tiles + buckets->offset[2], buckets->count[2], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
  if (buckets->count[1] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 1, 20>(
        gate_up, scratch, tiles + buckets->offset[1], buckets->count[1], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
  if (buckets->count[0] > 0U)
    LaunchGateUpPrefillCode<ActOp, Allow64Row, 0, 16>(
        gate_up, scratch, tiles + buckets->offset[0], buckets->count[0], bounds,
        rows_token, rows_slot, out_f32, out_f16, stream);
}

inline void LaunchDownPrefillBuckets(
    const FitqExpertStack& down, const FitqScratch& scratch,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* bounds, const std::int32_t* rows_slot, float* out_f32,
    __half* out_f16, const FitqCodeBuckets* buckets, hipStream_t stream) {
  if (buckets == nullptr) {
    LaunchDownPrefillCode<-1, 0>(down, scratch, tiles, n_tiles, bounds,
                                 rows_slot, out_f32, out_f16, stream);
    return;
  }
  if (buckets->count[4] > 0U)
    LaunchDownPrefillCode<4, 32>(down, scratch, tiles + buckets->offset[4],
                                 buckets->count[4], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[5] > 0U)
    LaunchDownPrefillCode<5, 40>(down, scratch, tiles + buckets->offset[5],
                                 buckets->count[5], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[3] > 0U)
    LaunchDownPrefillCode<3, 28>(down, scratch, tiles + buckets->offset[3],
                                 buckets->count[3], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[6] > 0U)
    LaunchDownPrefillCode<6, 48>(down, scratch, tiles + buckets->offset[6],
                                 buckets->count[6], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[2] > 0U)
    LaunchDownPrefillCode<2, 24>(down, scratch, tiles + buckets->offset[2],
                                 buckets->count[2], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[1] > 0U)
    LaunchDownPrefillCode<1, 20>(down, scratch, tiles + buckets->offset[1],
                                 buckets->count[1], bounds, rows_slot, out_f32,
                                 out_f16, stream);
  if (buckets->count[0] > 0U)
    LaunchDownPrefillCode<0, 16>(down, scratch, tiles + buckets->offset[0],
                                 buckets->count[0], bounds, rows_slot, out_f32,
                                 out_f16, stream);
}
