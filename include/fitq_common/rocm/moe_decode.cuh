#pragma once

// Shared FITQ MoE single-token and grouped multi-token decode kernels for
// AMD gfx11 wave32 (v_dot4_i32_i8 software-pipelined accumulators +
// device-side decode group builders + templated gated activation epilogues).
//
// NOTE: Include inside an extension-private anonymous namespace AFTER
// `<fitq_common/rocm/trellis_gfx11.cuh>`.

// ---- Dot-product accumulators (branchless software-pipelined) ----

template <int Code, int W>
__device__ __forceinline__ std::int32_t AccumulateRowSingle(
    const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t* __restrict__ s_a, std::uint32_t ti, int r,
    int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride) {
  if (tj_start >= nt_k)
    return 0;
  const std::uint64_t row_tile_base = static_cast<std::uint64_t>(ti) * nt_k;
  const std::uint64_t stride_w = static_cast<std::uint64_t>(tj_stride) * W;
  const std::uint32_t* tw =
      expert_streams + (row_tile_base + tj_start) * static_cast<std::uint64_t>(W);
  const auto* a_v4 = reinterpret_cast<const uint4*>(s_a);
  TileWords cur = LoadTileWordsStatic<Code>(tw, r);
  std::int32_t acc = 0;
#pragma clang loop unroll(disable)
  for (std::uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
    const std::uint32_t* tw_next =
        (tj + tj_stride < nt_k) ? (tw + stride_w) : tw;
    const TileWords nxt = LoadTileWordsStatic<Code>(tw_next, r);
    __builtin_amdgcn_sched_barrier(0);
    std::uint32_t q[4];
    DecodeTileFromWordsStatic<Code>(cur, r, half_base, q);
    const uint4 a = a_v4[tj];
    acc = Sdot4(q[0], a.x, acc);
    acc = Sdot4(q[1], a.y, acc);
    acc = Sdot4(q[2], a.z, acc);
    acc = Sdot4(q[3], a.w, acc);
    tw = tw_next;
    cur = nxt;
  }
  return acc;
}

__device__ __forceinline__ std::int32_t DispatchAccumulateSingle(
    std::uint8_t code, const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t* __restrict__ s_a, std::uint32_t ti, int r,
    int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride) {
  switch (code) {
    case 4: return AccumulateRowSingle<4, 32>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 5: return AccumulateRowSingle<5, 40>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 3: return AccumulateRowSingle<3, 28>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 6: return AccumulateRowSingle<6, 48>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 2: return AccumulateRowSingle<2, 24>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    case 1: return AccumulateRowSingle<1, 20>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
    default: return AccumulateRowSingle<0, 16>(expert_streams, s_a, ti, r, half_base, nt_k, tj_start, tj_stride);
  }
}

// ---- Kernel 2a: Wave-Split Decode gate|up (64-row block) + R_out^-1 + Act ----
template <typename ActOp>
__global__ __launch_bounds__(256) void FitqMoeGateUpDecode64Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, std::uint32_t used,
    float* __restrict__ out_gate, float* __restrict__ out_up) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::uint32_t tok = slot / used;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ float s_y[2][64];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(tok) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 256U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 64) {
      const std::size_t idx =
          static_cast<std::size_t>(slot) * half_n + blk * 64U + tid;
      out_gate[idx] = 0.0F;
      if (out_up != nullptr)
        out_up[idx] = 0.0F;
    }
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int is_up = tid >> 7;
  const int ks = (tid >> 6) & 1;
  const int row_local = tid & 63;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 4U +
      static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  const std::int32_t acc = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti, r_in_tile, half_base, nt_k,
      static_cast<std::uint32_t>(ks), 2U);

  if (ks == 1)
    s_y[is_up][row_local] = __int_as_float(acc);
  __syncthreads();

  if (ks == 0) {
    const float sc = act_scale[tok] * d.unit;
    const float c_term = d.c_shift * static_cast<float>(act_sum[tok]);
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t r_glob =
        (is_up ? half_n : 0U) + blk * 64U + static_cast<std::uint32_t>(row_local);
    const float tot =
        static_cast<float>(acc + __float_as_int(s_y[is_up][row_local]));
    s_y[is_up][row_local] = (tot - c_term) * sc * __half2float(sr_e[r_glob]);
  }
  __syncthreads();

  if (tid < 32) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    const int half_id = tid >> 4;
    const int sub_lane = tid & 15;
    float* buf = (half_id == 0) ? s_y[0] : s_y[1];
    const std::uint32_t row_base =
        (half_id == 0) ? (blk * 64U) : (half_n + blk * 64U);
    UnrotateOut64HalfWave(buf, os_e, row_base, st.rot_out, sub_lane);
  }
  __syncthreads();

  if (tid < 64) {
    const float g = s_y[0][tid];
    const float u = s_y[1][tid];
    const std::size_t idx =
        static_cast<std::size_t>(slot) * half_n + blk * 64U + tid;
    if (out_up == nullptr) {
      out_gate[idx] = ActOp::Decode(g, u);
    } else {
      out_gate[idx] = g;
      out_up[idx] = u;
    }
  }
}

// ---- Kernel 2b: Wave-Split Decode gate|up (128-row block) + R_out^-1 + Act ----
template <typename ActOp>
__global__ __launch_bounds__(512) void FitqMoeGateUpDecode128WaveSplitKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, std::uint32_t used,
    float* __restrict__ out_gate, float* __restrict__ out_up) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::uint32_t tok = slot / used;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ float s_y[2][128];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(tok) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 512U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 128) {
      const std::size_t idx =
          static_cast<std::size_t>(slot) * half_n + blk * 128U + tid;
      out_gate[idx] = 0.0F;
      if (out_up != nullptr)
        out_up[idx] = 0.0F;
    }
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int is_up = tid >> 8;
  const int ks = (tid >> 7) & 1;
  const int row_local = tid & 127;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 8U +
      static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  const std::int32_t acc = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti, r_in_tile, half_base, nt_k,
      static_cast<std::uint32_t>(ks), 2U);

  if (ks == 1)
    s_y[is_up][row_local] = __int_as_float(acc);
  __syncthreads();

  if (ks == 0) {
    const float sc = act_scale[tok] * d.unit;
    const float c_term = d.c_shift * static_cast<float>(act_sum[tok]);
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t r_glob =
        (is_up ? half_n : 0U) + blk * 128U + static_cast<std::uint32_t>(row_local);
    const float tot =
        static_cast<float>(acc + __float_as_int(s_y[is_up][row_local]));
    s_y[is_up][row_local] = (tot - c_term) * sc * __half2float(sr_e[r_glob]);
  }
  __syncthreads();

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;
  if (tid < 32) {
    UnrotateOut128Wave(s_y[0], os_e, blk * 128U, st.rot_out, tid);
  } else if (tid < 64) {
    UnrotateOut128Wave(s_y[1], os_e, half_n + blk * 128U, st.rot_out, tid - 32);
  }
  __syncthreads();

  if (tid < 128) {
    const float g = s_y[0][tid];
    const float u = s_y[1][tid];
    const std::size_t idx =
        static_cast<std::size_t>(slot) * half_n + blk * 128U + tid;
    if (out_up == nullptr) {
      out_gate[idx] = ActOp::Decode(g, u);
    } else {
      out_gate[idx] = g;
      out_up[idx] = u;
    }
  }
}

// ---- Kernel 2c: 4-K-Split 2-Pass Decode gate|up (128-row block) + Act ----
// Optimal for models with small half_n / large K (e.g. QFN: half_n=640, K=2560)
// where 4-way contiguous K-split DRAM bursts saturate bandwidth.
template <typename ActOp>
__global__ __launch_bounds__(512) void FitqMoeGateUpDecode128KSplit4Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, std::uint32_t used,
    float* __restrict__ out_gate, float* __restrict__ out_up) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::uint32_t tok = slot / used;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ std::int32_t s_acc[512];
  __shared__ float s_y[2][128];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(tok) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 512U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 128) {
      const std::size_t idx =
          static_cast<std::size_t>(slot) * half_n + blk * 128U + tid;
      out_gate[idx] = 0.0F;
      if (out_up != nullptr)
        out_up[idx] = 0.0F;
    }
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti_base =
      blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc_g = 0;
  std::int32_t acc_u = 0;
#pragma clang loop unroll(disable)
  for (int pass = 0; pass < 2; ++pass) {
    const std::uint32_t ti = (pass ? (half_n >> 4) : 0U) + ti_base;
    const std::int32_t val = DispatchAccumulateSingle(
        d.code, e_streams, s_a, ti, r_in_tile, half_base, nt_k, ks, 4U);
    if (pass == 0)
      acc_g = val;
    else
      acc_u = val;
  }

  const float sc = act_scale[tok] * d.unit;
  const float c_term = d.c_shift * static_cast<float>(act_sum[tok]);
  const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;

  s_acc[tid] = acc_g;
  __syncthreads();
  if (tid < 128) {
    const std::uint32_t rg = blk * 128U + static_cast<std::uint32_t>(tid);
    const float tot_g = static_cast<float>(
        s_acc[tid] + s_acc[tid + 128] + s_acc[tid + 256] + s_acc[tid + 384]);
    s_y[0][tid] = (tot_g - c_term) * sc * __half2float(sr_e[rg]);
  }
  __syncthreads();

  s_acc[tid] = acc_u;
  __syncthreads();
  if (tid < 128) {
    const std::uint32_t ru =
        half_n + blk * 128U + static_cast<std::uint32_t>(tid);
    const float tot_u = static_cast<float>(
        s_acc[tid] + s_acc[tid + 128] + s_acc[tid + 256] + s_acc[tid + 384]);
    s_y[1][tid] = (tot_u - c_term) * sc * __half2float(sr_e[ru]);
  }
  __syncthreads();

  const std::uint32_t* os_e =
      st.out_signs != nullptr
          ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
          : nullptr;
  if (tid < 32) {
    UnrotateOut128Wave(s_y[0], os_e, blk * 128U, st.rot_out, tid);
  } else if (tid < 64) {
    UnrotateOut128Wave(s_y[1], os_e, half_n + blk * 128U, st.rot_out, tid - 32);
  }
  __syncthreads();

  if (tid < 128) {
    const float g = s_y[0][tid];
    const float u = s_y[1][tid];
    const std::size_t idx =
        static_cast<std::size_t>(slot) * half_n + blk * 128U + tid;
    if (out_up == nullptr) {
      out_gate[idx] = ActOp::Decode(g, u);
    } else {
      out_gate[idx] = g;
      out_up[idx] = u;
    }
  }
}

// ---- Kernel 3: Decode down + R_out^-1 ----
__global__ __launch_bounds__(256) void FitqMoeDownDecodeKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const std::int32_t* __restrict__ ids, float* __restrict__ out) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t e = ids[slot];
  const int tid = threadIdx.x;

  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ std::uint32_t s_a[1024];
  __shared__ float s_y[128];

  const auto* a_src = reinterpret_cast<const std::uint32_t*>(
      act_i8 + static_cast<std::size_t>(slot) * st.K);
  for (std::uint32_t i = tid; i < k_words; i += 256U)
    s_a[i] = a_src[i];
  __syncthreads();

  if (e < 0 || static_cast<std::uint32_t>(e) >= st.experts) {
    if (tid < 128)
      out[static_cast<std::size_t>(slot) * st.N + blk * 128U + tid] = 0.0F;
    return;
  }

  const FitqExpertDesc d = st.descs[e];
  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  const std::int32_t acc = DispatchAccumulateSingle(
      d.code, e_streams, s_a, ti, r_in_tile, half_base, nt_k, ks, 2U);

  if (ks == 1U)
    s_y[row_local] = __int_as_float(acc);
  __syncthreads();

  if (ks == 0U) {
    const float sc = act_scale[slot] * d.unit;
    const float c_term = d.c_shift * static_cast<float>(act_sum[slot]);
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const std::uint32_t r_glob = blk * 128U + static_cast<std::uint32_t>(row_local);
    const float tot = static_cast<float>(acc + __float_as_int(s_y[row_local]));
    s_y[row_local] = (tot - c_term) * sc * __half2float(sr_e[r_glob]);
  }
  __syncthreads();

  if (tid < 32) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    UnrotateOut128Wave(s_y, os_e, blk * 128U, st.rot_out, tid);
  }
  __syncthreads();

  if (tid < 128) {
    out[static_cast<std::size_t>(slot) * st.N + blk * 128U + tid] = s_y[tid];
  }
}

// ---- Grouped multi-token Decode (speculative verify / multi-session) ----

__global__ __launch_bounds__(512) void FitqBuildDecodeGroupsDirectKernel(
    const std::int32_t* __restrict__ ids, std::uint32_t slots,
    std::uint32_t used, std::uint32_t num_experts, std::uint32_t max_group,
    std::int32_t* __restrict__ rows_token,
    std::int32_t* __restrict__ rows_slot, uint2* __restrict__ groups,
    std::uint32_t* __restrict__ num_groups) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ std::uint32_t s_cnt[512];
  __shared__ std::uint32_t s_off[512];
  __shared__ std::uint32_t s_wave_c[16];
  __shared__ std::uint32_t s_wave_g[16];

  s_cnt[tid] = 0U;
  __syncthreads();

  for (std::uint32_t s = static_cast<std::uint32_t>(tid); s < slots;
       s += 512U) {
    const std::int32_t e = ids[s];
    if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts)
      atomicAdd(&s_cnt[e], 1U);
  }
  __syncthreads();

  const std::uint32_t cnt =
      (static_cast<std::uint32_t>(tid) < num_experts) ? s_cnt[tid] : 0U;
  const std::uint32_t ng =
      (cnt > 0U) ? ((cnt + max_group - 1U) / max_group) : 0U;

  std::uint32_t scan_c = cnt;
  std::uint32_t scan_g = ng;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::uint32_t up_c = __shfl_up(scan_c, off, 32);
    const std::uint32_t up_g = __shfl_up(scan_g, off, 32);
    if (lane >= off) {
      scan_c += up_c;
      scan_g += up_g;
    }
  }
  if (lane == 31) {
    s_wave_c[wave] = scan_c;
    s_wave_g[wave] = scan_g;
  }
  __syncthreads();

  if (wave == 0) {
    std::uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0U;
    std::uint32_t wg = (lane < 16) ? s_wave_g[lane] : 0U;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const std::uint32_t up_c = __shfl_up(wc, off, 32);
      const std::uint32_t up_g = __shfl_up(wg, off, 32);
      if (lane >= off) {
        wc += up_c;
        wg += up_g;
      }
    }
    if (lane < 16) {
      s_wave_c[lane] = wc;
      s_wave_g[lane] = wg;
    }
  }
  __syncthreads();

  const std::uint32_t c_excl =
      ((wave > 0) ? s_wave_c[wave - 1] : 0U) + scan_c - cnt;
  const std::uint32_t g_excl =
      ((wave > 0) ? s_wave_g[wave - 1] : 0U) + scan_g - ng;
  s_off[tid] = c_excl;
  s_cnt[tid] = 0U;
  if (tid == 511)
    *num_groups = s_wave_g[15];

  for (std::uint32_t k = 0; k < ng; ++k) {
    const std::uint32_t off = k * max_group;
    const std::uint32_t m = min(max_group, cnt - off);
    groups[g_excl + k] =
        make_uint2(static_cast<std::uint32_t>(tid) | (m << 16), c_excl + off);
  }
  __syncthreads();

  for (std::uint32_t s = static_cast<std::uint32_t>(tid); s < slots;
       s += 512U) {
    const std::int32_t e = ids[s];
    if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts) {
      const std::uint32_t pos = s_off[e] + atomicAdd(&s_cnt[e], 1U);
      rows_slot[pos] = static_cast<std::int32_t>(s);
      rows_token[pos] = static_cast<std::int32_t>(s / used);
    }
  }
}

__global__ __launch_bounds__(512) void FitqBuildDecodeGroupsKernel(
    const std::int32_t* __restrict__ bounds,
    const std::uint32_t* __restrict__ counts, std::uint32_t num_experts,
    uint2* __restrict__ groups, std::uint32_t* __restrict__ num_groups) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ std::uint32_t s_wave_tot[16];

  std::uint32_t b0 = 0U, cnt = 0U, ng = 0U;
  if (static_cast<std::uint32_t>(tid) < num_experts) {
    b0 = static_cast<std::uint32_t>(bounds[tid]);
    cnt = counts[tid];
    ng = (cnt + 3U) >> 2;
  }

  std::uint32_t scan = ng;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::uint32_t up = __shfl_up(scan, off, 32);
    if (lane >= off)
      scan += up;
  }
  if (lane == 31)
    s_wave_tot[wave] = scan;
  __syncthreads();

  if (wave == 0) {
    std::uint32_t wv = (lane < 16) ? s_wave_tot[lane] : 0U;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const std::uint32_t up = __shfl_up(wv, off, 32);
      if (lane >= off)
        wv += up;
    }
    if (lane < 16)
      s_wave_tot[lane] = wv;
  }
  __syncthreads();

  const std::uint32_t wave_off = (wave > 0) ? s_wave_tot[wave - 1] : 0U;
  const std::uint32_t excl = wave_off + scan - ng;
  if (tid == 511)
    *num_groups = s_wave_tot[15];

  for (std::uint32_t k = 0; k < ng; ++k) {
    const std::uint32_t off = k * 4U;
    const std::uint32_t m = min(4U, cnt - off);
    groups[excl + k] =
        make_uint2(static_cast<std::uint32_t>(tid) | (m << 16), b0 + off);
  }
}

template <int Code, int W, int MaxGroup, int MaxKWords>
__device__ __forceinline__ void AccumulateRowGrouped(
    const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t s_a[MaxGroup][MaxKWords], int m, std::uint32_t ti,
    int r, int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride, std::int32_t acc[MaxGroup]) {
#pragma unroll
  for (int i = 0; i < MaxGroup; ++i)
    acc[i] = 0;
  if (tj_start >= nt_k)
    return;

  const auto dot_group = [&](const std::uint32_t q[4], std::uint32_t tj) {
    if (m == 1) {
      const uint4 a0 = reinterpret_cast<const uint4*>(s_a[0])[tj];
      acc[0] = Sdot4(q[0], a0.x, acc[0]);
      acc[0] = Sdot4(q[1], a0.y, acc[0]);
      acc[0] = Sdot4(q[2], a0.z, acc[0]);
      acc[0] = Sdot4(q[3], a0.w, acc[0]);
    } else if (m == 2) {
      const uint4 a0 = reinterpret_cast<const uint4*>(s_a[0])[tj];
      const uint4 a1 = reinterpret_cast<const uint4*>(s_a[1])[tj];
      acc[0] = Sdot4(q[0], a0.x, acc[0]);
      acc[1] = Sdot4(q[0], a1.x, acc[1]);
      acc[0] = Sdot4(q[1], a0.y, acc[0]);
      acc[1] = Sdot4(q[1], a1.y, acc[1]);
      acc[0] = Sdot4(q[2], a0.z, acc[0]);
      acc[1] = Sdot4(q[2], a1.z, acc[1]);
      acc[0] = Sdot4(q[3], a0.w, acc[0]);
      acc[1] = Sdot4(q[3], a1.w, acc[1]);
    } else {
      uint4 a0[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        a0[i] = reinterpret_cast<const uint4*>(s_a[i < m ? i : 0])[tj];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[i] = Sdot4(q[0], a0[i].x, acc[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[i] = Sdot4(q[1], a0[i].y, acc[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[i] = Sdot4(q[2], a0[i].z, acc[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[i] = Sdot4(q[3], a0[i].w, acc[i]);
      if constexpr (MaxGroup > 4) {
        if (m > 4) {
          uint4 a1[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            a1[i] =
                reinterpret_cast<const uint4*>(s_a[(4 + i) < m ? (4 + i) : 0])[tj];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            acc[4 + i] = Sdot4(q[0], a1[i].x, acc[4 + i]);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            acc[4 + i] = Sdot4(q[1], a1[i].y, acc[4 + i]);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            acc[4 + i] = Sdot4(q[2], a1[i].z, acc[4 + i]);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            acc[4 + i] = Sdot4(q[3], a1[i].w, acc[4 + i]);
        }
      }
    }
  };

  const std::uint64_t row_tile_base = static_cast<std::uint64_t>(ti) * nt_k;
  const std::uint64_t stride_w = static_cast<std::uint64_t>(tj_stride) * W;
  const std::uint32_t* tw =
      expert_streams + (row_tile_base + tj_start) * static_cast<std::uint64_t>(W);
  TileWords cur = LoadTileWordsStatic<Code>(tw, r);
#pragma clang loop unroll(disable)
  for (std::uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
    const std::uint32_t* tw_next =
        (tj + tj_stride < nt_k) ? (tw + stride_w) : tw;
    const TileWords nxt = LoadTileWordsStatic<Code>(tw_next, r);
    __builtin_amdgcn_sched_barrier(0);
    std::uint32_t q[4];
    DecodeTileFromWordsStatic<Code>(cur, r, half_base, q);
    dot_group(q, tj);
    tw = tw_next;
    cur = nxt;
  }
}

template <int MaxGroup, int MaxKWords>
__device__ __forceinline__ void DispatchAccumulateGrouped(
    std::uint8_t code, const std::uint32_t* __restrict__ expert_streams,
    const std::uint32_t s_a[MaxGroup][MaxKWords], int m, std::uint32_t ti,
    int r, int half_base, std::uint32_t nt_k, std::uint32_t tj_start,
    std::uint32_t tj_stride, std::int32_t acc[MaxGroup]) {
  switch (code) {
    case 4: AccumulateRowGrouped<4, 32, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 5: AccumulateRowGrouped<5, 40, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 3: AccumulateRowGrouped<3, 28, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 6: AccumulateRowGrouped<6, 48, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 2: AccumulateRowGrouped<2, 24, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    case 1: AccumulateRowGrouped<1, 20, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
    default: AccumulateRowGrouped<0, 16, MaxGroup, MaxKWords>(expert_streams, s_a, m, ti, r, half_base, nt_k, tj_start, tj_stride, acc); break;
  }
}

// ---- Grouped GateUp 64-row Wave-Split ----
template <typename ActOp, int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(256) void FitqMoeGateUpDecodeGrouped64Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_gate) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    float y[2][MaxGroup][64];
  } sh;
  __shared__ std::int32_t s_tok[MaxGroup];
  __shared__ std::int32_t s_slot[MaxGroup];
  __shared__ float s_sc[MaxGroup];
  __shared__ float s_ct[MaxGroup];

  const FitqExpertDesc d = st.descs[e];
  if (tid < m) {
    const std::int32_t tok = rows_token[start + tid];
    s_tok[tid] = tok;
    s_slot[tid] = rows_slot[start + tid];
    s_sc[tid] = act_scale[tok] * d.unit;
    s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
  }
  __syncthreads();

  for (int i = 0; i < m; ++i) {
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(s_tok[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 256U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int is_up = tid >> 7;
  const int ks = (tid >> 6) & 1;
  const int row_local = tid & 63;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 4U +
      static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc[MaxGroup];
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k,
      static_cast<std::uint32_t>(ks), 2U, acc);
  __syncthreads();

  if (ks == 1) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m)
        sh.y[is_up][i][row_local] = __int_as_float(acc[i]);
    }
  }
  __syncthreads();

  if (ks == 0) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const float sr_v = __half2float(
        sr_e[(is_up ? half_n : 0U) + blk * 64U + static_cast<std::uint32_t>(row_local)]);
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m) {
        const float tot = static_cast<float>(
            acc[i] + __float_as_int(sh.y[is_up][i][row_local]));
        sh.y[is_up][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
      }
    }
  }
  __syncthreads();

  if (wave < m) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    const int half_id = lane >> 4;
    const int sub_lane = lane & 15;
    float* buf = (half_id == 0) ? sh.y[0][wave] : sh.y[1][wave];
    const std::uint32_t row_base =
        (half_id == 0) ? (blk * 64U) : (half_n + blk * 64U);
    UnrotateOut64HalfWave(buf, os_e, row_base, st.rot_out, sub_lane);
  }
  __syncthreads();

  const int total_out = m * 64;
  for (int idx = tid; idx < total_out; idx += 256) {
    const int dmi = idx >> 6;
    const int r = idx & 63;
    const std::size_t out_idx =
        static_cast<std::size_t>(s_slot[dmi]) * half_n + blk * 64U +
        static_cast<std::uint32_t>(r);
    out_gate[out_idx] = ActOp::Decode(sh.y[0][dmi][r], sh.y[1][dmi][r]);
  }
}

// ---- Grouped GateUp 128-row Wave-Split ----
template <typename ActOp, int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(512) void FitqMoeGateUpDecodeGrouped128WaveSplitKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_gate) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    float y[2][MaxGroup][128];
  } sh;
  __shared__ std::int32_t s_tok[MaxGroup];
  __shared__ std::int32_t s_slot[MaxGroup];
  __shared__ float s_sc[MaxGroup];
  __shared__ float s_ct[MaxGroup];

  const FitqExpertDesc d = st.descs[e];
  if (tid < m) {
    const std::int32_t tok = rows_token[start + tid];
    s_tok[tid] = tok;
    s_slot[tid] = rows_slot[start + tid];
    s_sc[tid] = act_scale[tok] * d.unit;
    s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
  }
  __syncthreads();

  for (int i = 0; i < m; ++i) {
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(s_tok[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 512U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int is_up = tid >> 8;
  const int ks = (tid >> 7) & 1;
  const int row_local = tid & 127;
  const std::uint32_t ti =
      (is_up ? (half_n >> 4) : 0U) + blk * 8U +
      static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc[MaxGroup];
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k,
      static_cast<std::uint32_t>(ks), 2U, acc);
  __syncthreads();

  if (ks == 1) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m)
        sh.y[is_up][i][row_local] = __int_as_float(acc[i]);
    }
  }
  __syncthreads();

  if (ks == 0) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const float sr_v = __half2float(
        sr_e[(is_up ? half_n : 0U) + blk * 128U + static_cast<std::uint32_t>(row_local)]);
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m) {
        const float tot = static_cast<float>(
            acc[i] + __float_as_int(sh.y[is_up][i][row_local]));
        sh.y[is_up][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
      }
    }
  }
  __syncthreads();

  const int tok_w = wave & 7;
  if (tok_w < m) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    UnrotateOut128Wave(sh.y[is_up][tok_w], os_e,
                       (is_up ? half_n : 0U) + blk * 128U, st.rot_out, lane);
  }
  __syncthreads();

  const int total_out = m * 128;
  for (int idx = tid; idx < total_out; idx += 512) {
    const int dmi = idx >> 7;
    const int r = idx & 127;
    const std::size_t out_idx =
        static_cast<std::size_t>(s_slot[dmi]) * half_n + blk * 128U +
        static_cast<std::uint32_t>(r);
    out_gate[out_idx] = ActOp::Decode(sh.y[0][dmi][r], sh.y[1][dmi][r]);
  }
}

// ---- Grouped GateUp 128-row 4-K-Split 2-Pass ----
template <typename ActOp, int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(512) void FitqMoeGateUpDecodeGrouped128KSplit4Kernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_token,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out_gate) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t half_n = st.N >> 1;
  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    struct {
      float y[2][MaxGroup][128];
      std::int32_t tmp[3][MaxGroup][128];
    } ep;
  } sh;
  __shared__ std::int32_t s_tok[MaxGroup];
  __shared__ std::int32_t s_slot[MaxGroup];
  __shared__ float s_sc[MaxGroup];
  __shared__ float s_ct[MaxGroup];

  const FitqExpertDesc d = st.descs[e];
  if (tid < m) {
    const std::int32_t tok = rows_token[start + tid];
    s_tok[tid] = tok;
    s_slot[tid] = rows_slot[start + tid];
    s_sc[tid] = act_scale[tok] * d.unit;
    s_ct[tid] = d.c_shift * static_cast<float>(act_sum[tok]);
  }
  __syncthreads();

  for (int i = 0; i < m; ++i) {
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(s_tok[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 512U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti_base =
      blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc_g[MaxGroup], acc_u[MaxGroup];
#pragma clang loop unroll(disable)
  for (int pass = 0; pass < 2; ++pass) {
    const std::uint32_t ti = (pass ? (half_n >> 4) : 0U) + ti_base;
    std::int32_t tmp_acc[MaxGroup];
    DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
        d.code, e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k, ks, 4U,
        tmp_acc);
    if (pass == 0) {
#pragma unroll
      for (int i = 0; i < MaxGroup; ++i)
        acc_g[i] = tmp_acc[i];
    } else {
#pragma unroll
      for (int i = 0; i < MaxGroup; ++i)
        acc_u[i] = tmp_acc[i];
    }
  }
  __syncthreads();

  const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
  if (ks > 0U) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m)
        sh.ep.tmp[ks - 1U][i][row_local] = acc_g[i];
    }
  }
  __syncthreads();
  if (ks == 0U) {
    const float sr_g =
        __half2float(sr_e[blk * 128U + static_cast<std::uint32_t>(row_local)]);
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m) {
        const float tot = static_cast<float>(
            acc_g[i] + sh.ep.tmp[0][i][row_local] + sh.ep.tmp[1][i][row_local] +
            sh.ep.tmp[2][i][row_local]);
        sh.ep.y[0][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_g;
      }
    }
  }
  __syncthreads();

  if (ks > 0U) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m)
        sh.ep.tmp[ks - 1U][i][row_local] = acc_u[i];
    }
  }
  __syncthreads();
  if (ks == 0U) {
    const float sr_u = __half2float(
        sr_e[half_n + blk * 128U + static_cast<std::uint32_t>(row_local)]);
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m) {
        const float tot = static_cast<float>(
            acc_u[i] + sh.ep.tmp[0][i][row_local] + sh.ep.tmp[1][i][row_local] +
            sh.ep.tmp[2][i][row_local]);
        sh.ep.y[1][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_u;
      }
    }
  }
  __syncthreads();

  const int is_up = wave >> 3;
  const int tok_w = wave & 7;
  if (tok_w < m) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    UnrotateOut128Wave(sh.ep.y[is_up][tok_w], os_e,
                       (is_up ? half_n : 0U) + blk * 128U, st.rot_out, lane);
  }
  __syncthreads();

  const int total_out = m * 128;
  for (int idx = tid; idx < total_out; idx += 512) {
    const int dmi = idx >> 7;
    const int r = idx & 127;
    const std::size_t out_idx =
        static_cast<std::size_t>(s_slot[dmi]) * half_n + blk * 128U +
        static_cast<std::uint32_t>(r);
    out_gate[out_idx] = ActOp::Decode(sh.ep.y[0][dmi][r], sh.ep.y[1][dmi][r]);
  }
}

// ---- Grouped Down 128-row ----
template <int MaxGroup, int MaxKWords>
__global__ __launch_bounds__(256) void FitqMoeDownDecodeGroupedKernel(
    FitqExpertStack st, const std::int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const std::int32_t* __restrict__ act_sum,
    const uint2* __restrict__ groups, const std::uint32_t* __restrict__ num_groups,
    const std::int32_t* __restrict__ rows_slot, float* __restrict__ out) {
  const std::uint32_t gidx = blockIdx.y;
  if (gidx >= *num_groups)
    return;
  const std::uint32_t blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const uint2 grp = groups[gidx];
  const std::uint32_t e = grp.x & 0xFFFFU;
  const int m = static_cast<int>(grp.x >> 16);
  const std::uint32_t start = grp.y;

  const std::uint32_t nt_k = st.K >> 4;
  const std::uint32_t k_words = st.K >> 2;

  __shared__ union {
    std::uint32_t s_a[MaxGroup][MaxKWords];
    float y[MaxGroup][128];
  } sh;
  __shared__ std::int32_t s_slot[MaxGroup];
  __shared__ float s_sc[MaxGroup];
  __shared__ float s_ct[MaxGroup];

  const FitqExpertDesc d = st.descs[e];
  if (tid < m) {
    const std::int32_t slt = rows_slot[start + tid];
    s_slot[tid] = slt;
    s_sc[tid] = act_scale[slt] * d.unit;
    s_ct[tid] = d.c_shift * static_cast<float>(act_sum[slt]);
  }
  __syncthreads();

  for (int i = 0; i < m; ++i) {
    const auto* a_src = reinterpret_cast<const std::uint32_t*>(
        act_i8 + static_cast<std::size_t>(s_slot[i]) * st.K);
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < k_words; j += 256U)
      sh.s_a[i][j] = a_src[j];
  }
  __syncthreads();

  const std::uint32_t* e_streams = st.streams + d.stream_word_offset;
  const int row_local = tid & 127;
  const std::uint32_t ks = static_cast<std::uint32_t>(tid >> 7);
  const std::uint32_t ti = blk * 8U + static_cast<std::uint32_t>(row_local >> 4);
  const int r_in_tile = row_local & 15;
  const int half_base = tid & 16;

  std::int32_t acc[MaxGroup];
  DispatchAccumulateGrouped<MaxGroup, MaxKWords>(
      d.code, e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k, ks, 2U,
      acc);
  __syncthreads();

  if (ks == 1U) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m)
        sh.y[i][row_local] = __int_as_float(acc[i]);
    }
  }
  __syncthreads();

  if (ks == 0U) {
    const __half* sr_e = st.s_row + static_cast<std::size_t>(e) * st.N;
    const float sr_v =
        __half2float(sr_e[blk * 128U + static_cast<std::uint32_t>(row_local)]);
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
      if (i < m) {
        const float tot =
            static_cast<float>(acc[i] + __float_as_int(sh.y[i][row_local]));
        sh.y[i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
      }
    }
  }
  __syncthreads();

  if (wave < m) {
    const std::uint32_t* os_e =
        st.out_signs != nullptr
            ? st.out_signs + static_cast<std::size_t>(e) * ((st.N + 31U) >> 5)
            : nullptr;
    UnrotateOut128Wave(sh.y[wave], os_e, blk * 128U, st.rot_out, lane);
  }
  __syncthreads();

  const int total_out = m * 128;
  for (int idx = tid; idx < total_out; idx += 256) {
    const int dmi = idx >> 7;
    const int r = idx & 127;
    out[static_cast<std::size_t>(s_slot[dmi]) * st.N + blk * 128U +
        static_cast<std::uint32_t>(r)] = sh.y[dmi][r];
  }
}
