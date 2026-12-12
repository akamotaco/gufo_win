#pragma once

// Header-only CPU reference decoders and multithreaded FP32 unrotation /
// quantization routines for FITQ v1.0. Include ONLY from an extension's
// `fitq/reference.cpp`.

#include <fitq_common/format.hpp>
#include <fitq_common/reference.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace gufo::fitq::detail {

inline void QuantizeRowQ8_0(const float* x, std::uint8_t* out,
                           std::size_t cols) {
  for (std::size_t b = 0; b < cols / 32; ++b) {
    const float* v = x + b * 32;
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i)
      amax = std::max(amax, std::fabs(v[i]));
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    std::uint8_t* block = out + b * 34;
    const std::uint16_t dh = FloatToHalf(d);
    std::memcpy(block, &dh, sizeof(dh));
    for (int i = 0; i < 32; ++i) {
      const auto q = static_cast<std::int8_t>(std::lround(v[i] * id));
      std::memcpy(block + 2 + i, &q, 1);
    }
  }
}

inline void WriteRowF16(const float* x, std::uint8_t* out, std::size_t cols) {
  auto* dst = reinterpret_cast<std::uint16_t*>(out);
  for (std::size_t i = 0; i < cols; ++i)
    dst[i] = FloatToHalf(x[i]);
}

inline void PermuteVectorBlocks(float* dst, const float* src, std::uint32_t len,
                                const std::vector<std::uint32_t>& blocks,
                                std::uint32_t block_size) {
  if (blocks.empty()) {
    if (dst != src)
      std::memcpy(dst, src, static_cast<std::size_t>(len) * sizeof(float));
    return;
  }
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    std::memcpy(dst + b * block_size,
                src + static_cast<std::size_t>(blocks[b]) * block_size,
                static_cast<std::size_t>(block_size) * sizeof(float));
  }
}

template <typename Fn>
inline void RunParallel(unsigned workers, Fn&& fn) {
  if (workers <= 1U) {
    fn(0U);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (unsigned w = 0; w < workers; ++w)
    threads.emplace_back(fn, w);
  for (auto& th : threads)
    th.join();
}

inline void UnrotateChunkRows(float* block, std::uint32_t r0,
                              std::uint32_t chunk_rows, std::uint32_t K,
                              const std::uint32_t* sign_in,
                              std::uint32_t rot_in,
                              const std::uint32_t* sign_out,
                              std::uint32_t rot_out) {
  if (rot_in > 1U) {
    for (std::uint32_t r = 0; r < chunk_rows; ++r) {
      float* dst = block + static_cast<std::size_t>(r) * K;
      FwhtBlocks(dst, K, rot_in);
      for (std::uint32_t c = 0; c < K; ++c) {
        if (SignBit(sign_in, c))
          dst[c] = -dst[c];
      }
    }
  }
  if (rot_out > 1U) {
    const float inv_sqrt_out =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(rot_out)));
    for (std::uint32_t h = 1; h < rot_out; h <<= 1) {
      const std::uint32_t step = h << 1;
      for (std::uint32_t i = 0; i < rot_out; i += step) {
        for (std::uint32_t j = 0; j < h; ++j) {
          float* pa = block + static_cast<std::size_t>(i + j) * K;
          float* pb = block + static_cast<std::size_t>(i + j + h) * K;
          for (std::uint32_t c = 0; c < K; ++c) {
            const float a = pa[c];
            const float b = pb[c];
            pa[c] = a + b;
            pb[c] = a - b;
          }
        }
      }
    }
    for (std::uint32_t r = 0; r < rot_out; ++r) {
      const float s = SignBit(sign_out, r0 + r) ? -inv_sqrt_out : inv_sqrt_out;
      float* row = block + static_cast<std::size_t>(r) * K;
      for (std::uint32_t c = 0; c < K; ++c)
        row[c] *= s;
    }
  }
}

inline void ApplyAddLowRankRow(float* row, std::uint32_t dst_r, std::uint32_t K,
                               const AddLowRankView* add_lr) {
  if (add_lr == nullptr || add_lr->rank == 0U || add_lr->a == nullptr ||
      add_lr->b == nullptr || add_lr->scale == 0.0F) {
    return;
  }
  const float* b_row =
      add_lr->b + static_cast<std::size_t>(dst_r) * add_lr->rank;
  const float sc = add_lr->scale;
  for (std::uint32_t k = 0; k < add_lr->rank; ++k) {
    const float bk = sc * b_row[k];
    if (bk == 0.0F)
      continue;
    const float* ak = add_lr->a + static_cast<std::size_t>(k) * K;
    for (std::uint32_t c = 0; c < K; ++c)
      row[c] += bk * ak[c];
  }
}

inline void ApplyLeftAblateAndEmit(float* full, std::uint32_t N,
                                   std::uint32_t K, const float* vec, float lam,
                                   const std::vector<std::uint32_t>& col_blocks,
                                   std::uint32_t col_block_size,
                                   std::uint8_t* dst_out, bool out_f16,
                                   const AddLowRankView* add_lr) {
  constexpr std::uint32_t kColTile = 64U;
  const std::uint32_t n_ctiles = (K + kColTile - 1U) / kColTile;
  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const unsigned col_workers = std::min<unsigned>(hw, std::max(1U, n_ctiles));
  RunParallel(col_workers, [&](unsigned wid) {
    double dots[kColTile];
    float scales[kColTile];
    for (std::uint32_t ct = wid; ct < n_ctiles; ct += col_workers) {
      const std::uint32_t c0 = ct * kColTile;
      const std::uint32_t cn = std::min(kColTile, K - c0);
      for (std::uint32_t j = 0; j < cn; ++j)
        dots[j] = 0.0;
      for (std::uint32_t r = 0; r < N; ++r) {
        const double vr = static_cast<double>(vec[r]);
        if (vr == 0.0)
          continue;
        const float* row = full + static_cast<std::size_t>(r) * K + c0;
        for (std::uint32_t j = 0; j < cn; ++j)
          dots[j] += vr * static_cast<double>(row[j]);
      }
      for (std::uint32_t j = 0; j < cn; ++j)
        scales[j] = static_cast<float>(static_cast<double>(lam) * dots[j]);
      for (std::uint32_t r = 0; r < N; ++r) {
        const float vr = vec[r];
        if (vr == 0.0F)
          continue;
        float* row = full + static_cast<std::size_t>(r) * K + c0;
        for (std::uint32_t j = 0; j < cn; ++j)
          row[j] -= vr * scales[j];
      }
    }
  });

  const std::size_t out_row_bytes =
      out_f16 ? static_cast<std::size_t>(K) * 2U : (K / 32U) * 34U;
  const unsigned row_workers = std::min<unsigned>(hw, std::max(1U, N / 32U));
  RunParallel(row_workers, [&](unsigned wid) {
    std::vector<float> perm_row(col_blocks.empty() ? 0U : K);
    const std::uint32_t per = (N + row_workers - 1U) / row_workers;
    const std::uint32_t lo = wid * per;
    const std::uint32_t hi = std::min(N, lo + per);
    for (std::uint32_t r = lo; r < hi; ++r) {
      float* src_row = full + static_cast<std::size_t>(r) * K;
      float* quant_src = src_row;
      if (!col_blocks.empty()) {
        PermuteVectorBlocks(perm_row.data(), src_row, K, col_blocks,
                            col_block_size);
        quant_src = perm_row.data();
      }
      ApplyAddLowRankRow(quant_src, r, K, add_lr);
      if (out_f16) {
        WriteRowF16(quant_src, dst_out + static_cast<std::size_t>(r) * out_row_bytes,
                    K);
      } else {
        QuantizeRowQ8_0(quant_src,
                        dst_out + static_cast<std::size_t>(r) * out_row_bytes, K);
      }
    }
  });
}

inline void DecodePackedRotatedImpl(const FitqCodeInfo& ci,
                                    const std::uint32_t* streams, double unit,
                                    const std::uint16_t* s_row, std::uint32_t N,
                                    std::uint32_t K, float* out) {
  const std::uint32_t nt_n = N / 16U;
  const std::uint32_t nt_k = K / 16U;
  std::uint8_t q[256];
  for (std::uint32_t ti = 0; ti < nt_n; ++ti) {
    for (std::uint32_t tj = 0; tj < nt_k; ++tj) {
      const std::size_t tile_idx = static_cast<std::size_t>(ti) * nt_k + tj;
      DecodeTile(ci, streams + tile_idx * ci.W, q);
      for (std::uint32_t r = 0; r < 16U; ++r) {
        const std::uint32_t row = ti * 16U + r;
        const std::uint16_t sr = s_row[row];
        float* dst = out + static_cast<std::size_t>(row) * K + tj * 16U;
        for (std::uint32_t c = 0; c < 16U; ++c)
          dst[c] = PackedWeight(ci, q[r * 16U + c], unit, sr);
      }
    }
  }
}

inline void DecodePlain8RotatedImpl(const std::uint8_t* u8,
                                    const std::uint16_t* s_row, std::uint32_t N,
                                    std::uint32_t K, float* out) {
  for (std::uint32_t r = 0; r < N; ++r) {
    const float sr = HalfToFloat(s_row[r]);
    const std::uint8_t* src = u8 + static_cast<std::size_t>(r) * K;
    float* dst = out + static_cast<std::size_t>(r) * K;
    for (std::uint32_t c = 0; c < K; ++c)
      dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
  }
}

inline void DecodeInt8RowImpl(const std::uint8_t* u8,
                              const std::uint16_t* scale, std::uint32_t R,
                              std::uint32_t d, float* out) {
  for (std::uint32_t r = 0; r < R; ++r) {
    const float sc = HalfToFloat(scale[r]);
    const std::uint8_t* src = u8 + static_cast<std::size_t>(r) * d;
    float* dst = out + static_cast<std::size_t>(r) * d;
    for (std::uint32_t c = 0; c < d; ++c)
      dst[c] = sc * static_cast<float>(static_cast<int>(src[c]) - 128);
  }
}

inline bool DecodePackedRowImpl(const FitqCodeInfo& ci,
                                const std::uint32_t* streams, double unit,
                                const std::uint16_t* scale, std::uint32_t R,
                                std::uint32_t d, float* out) {
  if (d == 0 || (d & 31U) != 0U)
    return false;
  const std::uint32_t nfull = d / 256U;
  const std::uint32_t rem = d % 256U;
  const std::size_t stride = PackedRowWords(d, ci);
  std::uint8_t q[256];
  for (std::uint32_t r = 0; r < R; ++r) {
    const std::uint32_t* row_w = streams + static_cast<std::size_t>(r) * stride;
    float* dst = out + static_cast<std::size_t>(r) * d;
    const std::uint16_t sc = scale[r];
    for (std::uint32_t p = 0; p < nfull; ++p) {
      DecodeTile(ci, row_w + p * ci.W, q);
      for (std::uint32_t c = 0; c < 256U; ++c)
        dst[p * 256U + c] = PackedWeight(ci, q[c], unit, sc);
    }
    if (rem > 0U) {
      const std::uint32_t* tail_w = row_w + nfull * ci.W;
      if (CheckRingPadBits(ci, tail_w, static_cast<int>(rem)) != 0)
        return false;
      DecodeRing(ci, tail_w, static_cast<int>(rem), q);
      for (std::uint32_t c = 0; c < rem; ++c)
        dst[nfull * 256U + c] = PackedWeight(ci, q[c], unit, sc);
    }
  }
  return true;
}

inline void UnrotateMatrixF64Impl(const float* w_tilde, std::uint32_t N,
                                  std::uint32_t K, const std::uint32_t* sign_in,
                                  std::uint32_t rot_in,
                                  const std::uint32_t* sign_out,
                                  std::uint32_t rot_out, float* out) {
  std::vector<double> buf(static_cast<std::size_t>(N) * K);
  for (std::size_t i = 0; i < buf.size(); ++i)
    buf[i] = static_cast<double>(w_tilde[i]);

  if (rot_in > 1U) {
    for (std::uint32_t r = 0; r < N; ++r) {
      double* row = buf.data() + static_cast<std::size_t>(r) * K;
      FwhtBlocks(row, K, rot_in);
      for (std::uint32_t c = 0; c < K; ++c) {
        if (SignBit(sign_in, c))
          row[c] = -row[c];
      }
    }
  }
  if (rot_out > 1U) {
    std::vector<double> col(N);
    for (std::uint32_t c = 0; c < K; ++c) {
      for (std::uint32_t r = 0; r < N; ++r)
        col[r] = buf[static_cast<std::size_t>(r) * K + c];
      FwhtBlocks(col.data(), N, rot_out);
      for (std::uint32_t r = 0; r < N; ++r) {
        double v = col[r];
        if (SignBit(sign_out, r))
          v = -v;
        buf[static_cast<std::size_t>(r) * K + c] = v;
      }
    }
  }
  for (std::size_t i = 0; i < buf.size(); ++i)
    out[i] = static_cast<float>(buf[i]);
}

inline void Int8RowToQ8_0Impl(const std::uint8_t* u8,
                              const std::uint16_t* scale, std::uint32_t R,
                              std::uint32_t d, std::uint8_t* q8_out) {
  const std::size_t out_row_bytes = (d / 32U) * 34U;
  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const unsigned workers = std::min<unsigned>(hw, std::max(1U, R / 256U));
  RunParallel(workers, [&](unsigned wid) {
    const std::uint32_t per = (R + workers - 1U) / workers;
    const std::uint32_t lo = wid * per;
    const std::uint32_t hi = std::min(R, lo + per);
    std::vector<float> row(d);
    for (std::uint32_t r = lo; r < hi; ++r) {
      const float sc = HalfToFloat(scale[r]);
      const std::uint8_t* src = u8 + static_cast<std::size_t>(r) * d;
      for (std::uint32_t c = 0; c < d; ++c)
        row[c] = sc * static_cast<float>(static_cast<int>(src[c]) - 128);
      QuantizeRowQ8_0(row.data(),
                      q8_out + static_cast<std::size_t>(r) * out_row_bytes, d);
    }
  });
}

inline void UnrotatePlain8Impl(
    const std::uint8_t* u8, const std::uint16_t* s_row, std::uint32_t N,
    std::uint32_t K, const std::uint32_t* sign_in, std::uint32_t rot_in,
    const std::uint32_t* sign_out, std::uint32_t rot_out,
    const std::vector<std::uint32_t>& row_blocks, std::uint32_t row_block_size,
    const std::vector<std::uint32_t>& col_blocks, std::uint32_t col_block_size,
    std::uint8_t* dst_out, bool out_f16, const float* left_ablate_vec,
    float left_ablate_lam, const AddLowRankView* add_low_rank) {
  const std::uint32_t chunk_rows = rot_out > 1U ? rot_out : 16U;
  const std::uint32_t n_chunks = N / chunk_rows;
  const std::size_t out_row_bytes =
      out_f16 ? static_cast<std::size_t>(K) * 2U : (K / 32U) * 34U;
  const bool do_left_ablate =
      left_ablate_vec != nullptr && left_ablate_lam != 0.0F && row_blocks.empty();

  std::vector<std::uint32_t> dst_of_src_row(N, UINT32_MAX);
  if (row_blocks.empty()) {
    for (std::uint32_t r = 0; r < N; ++r)
      dst_of_src_row[r] = r;
  } else {
    for (std::size_t b = 0; b < row_blocks.size(); ++b) {
      const std::uint32_t src_base = row_blocks[b] * row_block_size;
      const std::uint32_t dst_base =
          static_cast<std::uint32_t>(b) * row_block_size;
      for (std::uint32_t i = 0; i < row_block_size; ++i)
        dst_of_src_row[src_base + i] = dst_base + i;
    }
  }

  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const unsigned workers = std::min<unsigned>(hw, std::max(1U, n_chunks));

  if (do_left_ablate) {
    std::vector<float> full(static_cast<std::size_t>(N) * K);
    RunParallel(workers, [&](unsigned wid) {
      for (std::uint32_t ch = wid; ch < n_chunks; ch += workers) {
        const std::uint32_t r0 = ch * chunk_rows;
        float* blk = full.data() + static_cast<std::size_t>(r0) * K;
        for (std::uint32_t r = 0; r < chunk_rows; ++r) {
          const std::uint32_t row = r0 + r;
          const float sr = HalfToFloat(s_row[row]);
          const std::uint8_t* src = u8 + static_cast<std::size_t>(row) * K;
          float* dst = blk + static_cast<std::size_t>(r) * K;
          for (std::uint32_t c = 0; c < K; ++c)
            dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
        }
        UnrotateChunkRows(blk, r0, chunk_rows, K, sign_in, rot_in, sign_out,
                          rot_out);
      }
    });
    ApplyLeftAblateAndEmit(full.data(), N, K, left_ablate_vec, left_ablate_lam,
                           col_blocks, col_block_size, dst_out, out_f16,
                           add_low_rank);
    return;
  }

  RunParallel(workers, [&](unsigned wid) {
    std::vector<float> block(static_cast<std::size_t>(chunk_rows) * K);
    std::vector<float> perm_row(col_blocks.empty() ? 0U : K);
    for (std::uint32_t ch = wid; ch < n_chunks; ch += workers) {
      const std::uint32_t r0 = ch * chunk_rows;
      bool keep_any = false;
      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        if (dst_of_src_row[r0 + r] != UINT32_MAX) {
          keep_any = true;
          break;
        }
      }
      if (!keep_any)
        continue;

      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        const std::uint32_t row = r0 + r;
        const float sr = HalfToFloat(s_row[row]);
        const std::uint8_t* src = u8 + static_cast<std::size_t>(row) * K;
        float* dst = block.data() + static_cast<std::size_t>(r) * K;
        for (std::uint32_t c = 0; c < K; ++c)
          dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
      }
      UnrotateChunkRows(block.data(), r0, chunk_rows, K, sign_in, rot_in,
                        sign_out, rot_out);

      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        const std::uint32_t dst_r = dst_of_src_row[r0 + r];
        if (dst_r == UINT32_MAX)
          continue;
        float* src_row = block.data() + static_cast<std::size_t>(r) * K;
        float* quant_src = src_row;
        if (!col_blocks.empty()) {
          PermuteVectorBlocks(perm_row.data(), src_row, K, col_blocks,
                              col_block_size);
          quant_src = perm_row.data();
        }
        ApplyAddLowRankRow(quant_src, dst_r, K, add_low_rank);
        if (out_f16) {
          WriteRowF16(quant_src,
                      dst_out + static_cast<std::size_t>(dst_r) * out_row_bytes,
                      K);
        } else {
          QuantizeRowQ8_0(
              quant_src,
              dst_out + static_cast<std::size_t>(dst_r) * out_row_bytes, K);
        }
      }
    }
  });
}

inline void UnrotatePackedToQ8_0Impl(
    const FitqCodeInfo& ci, const std::uint32_t* streams, double unit,
    const std::uint16_t* s_row, std::uint32_t N, std::uint32_t K,
    const std::uint32_t* sign_in, std::uint32_t rot_in,
    const std::uint32_t* sign_out, std::uint32_t rot_out, std::uint8_t* q8_out,
    const float* left_ablate_vec, float left_ablate_lam,
    const AddLowRankView* add_low_rank) {
  const std::uint32_t chunk_rows = rot_out > 1U ? std::max(rot_out, 16U) : 16U;
  const std::uint32_t n_chunks = N / chunk_rows;
  const std::uint32_t tiles_per_chunk = chunk_rows / 16U;
  const std::uint32_t nt_k = K / 16U;
  const std::size_t out_row_bytes = (K / 32U) * 34U;
  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const unsigned workers = std::min<unsigned>(hw, std::max(1U, n_chunks));

  if (left_ablate_vec != nullptr && left_ablate_lam != 0.0F) {
    std::vector<float> full(static_cast<std::size_t>(N) * K);
    RunParallel(workers, [&](unsigned wid) {
      std::uint8_t q[256];
      for (std::uint32_t ch = wid; ch < n_chunks; ch += workers) {
        const std::uint32_t r0 = ch * chunk_rows;
        const std::uint32_t ti0 = r0 / 16U;
        float* blk = full.data() + static_cast<std::size_t>(r0) * K;
        for (std::uint32_t dti = 0; dti < tiles_per_chunk; ++dti) {
          const std::uint32_t ti = ti0 + dti;
          for (std::uint32_t tj = 0; tj < nt_k; ++tj) {
            const std::size_t tile_idx =
                static_cast<std::size_t>(ti) * nt_k + tj;
            DecodeTile(ci, streams + tile_idx * ci.W, q);
            for (std::uint32_t lr = 0; lr < 16U; ++lr) {
              const std::uint32_t r_local = dti * 16U + lr;
              const std::uint16_t sr = s_row[r0 + r_local];
              float* dst =
                  blk + static_cast<std::size_t>(r_local) * K + tj * 16U;
              for (std::uint32_t c = 0; c < 16U; ++c)
                dst[c] = PackedWeight(ci, q[lr * 16U + c], unit, sr);
            }
          }
        }
        UnrotateChunkRows(blk, r0, chunk_rows, K, sign_in, rot_in, sign_out,
                          rot_out);
      }
    });
    const std::vector<std::uint32_t> empty_cols;
    ApplyLeftAblateAndEmit(full.data(), N, K, left_ablate_vec, left_ablate_lam,
                           empty_cols, 0U, q8_out, /*out_f16=*/false,
                           add_low_rank);
    return;
  }

  RunParallel(workers, [&](unsigned wid) {
    std::vector<float> block(static_cast<std::size_t>(chunk_rows) * K);
    std::uint8_t q[256];
    for (std::uint32_t ch = wid; ch < n_chunks; ch += workers) {
      const std::uint32_t r0 = ch * chunk_rows;
      const std::uint32_t ti0 = r0 / 16U;
      for (std::uint32_t dti = 0; dti < tiles_per_chunk; ++dti) {
        const std::uint32_t ti = ti0 + dti;
        for (std::uint32_t tj = 0; tj < nt_k; ++tj) {
          const std::size_t tile_idx = static_cast<std::size_t>(ti) * nt_k + tj;
          DecodeTile(ci, streams + tile_idx * ci.W, q);
          for (std::uint32_t lr = 0; lr < 16U; ++lr) {
            const std::uint32_t r_local = dti * 16U + lr;
            const std::uint16_t sr = s_row[r0 + r_local];
            float* dst =
                block.data() + static_cast<std::size_t>(r_local) * K + tj * 16U;
            for (std::uint32_t c = 0; c < 16U; ++c)
              dst[c] = PackedWeight(ci, q[lr * 16U + c], unit, sr);
          }
        }
      }
      UnrotateChunkRows(block.data(), r0, chunk_rows, K, sign_in, rot_in,
                        sign_out, rot_out);
      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        float* row_ptr = block.data() + static_cast<std::size_t>(r) * K;
        ApplyAddLowRankRow(row_ptr, r0 + r, K, add_low_rank);
        QuantizeRowQ8_0(
            row_ptr, q8_out + static_cast<std::size_t>(r0 + r) * out_row_bytes,
            K);
      }
    }
  });
}

inline void ReferencePackedLinearA8Impl(
    const FitqCodeInfo& ci, const std::uint32_t* streams, double unit,
    const std::uint16_t* s_row, const std::uint32_t* sign_in,
    std::uint32_t rot_in, const std::uint32_t* sign_out, std::uint32_t rot_out,
    std::uint32_t N, std::uint32_t K, const float* x, float* y) {
  std::vector<float> x_rot(x, x + K);
  if (rot_in > 1U) {
    for (std::uint32_t c = 0; c < K; ++c) {
      if (SignBit(sign_in, c))
        x_rot[c] = -x_rot[c];
    }
    FwhtBlocks(x_rot.data(), K, rot_in);
  }
  float amax = 1e-8F;
  for (std::uint32_t c = 0; c < K; ++c)
    amax = std::max(amax, std::fabs(x_rot[c]));
  const float inv_s = 127.0F / amax;
  const float act_scale = amax / 127.0F;
  std::vector<std::int8_t> a(K);
  std::int64_t sum_a = 0;
  for (std::uint32_t c = 0; c < K; ++c) {
    const int v = static_cast<int>(std::nearbyint(x_rot[c] * inv_s));
    const int clamped = std::max(-127, std::min(127, v));
    a[c] = static_cast<std::int8_t>(clamped);
    sum_a += clamped;
  }
  const std::uint32_t nt_n = N / 16U;
  const std::uint32_t nt_k = K / 16U;
  std::vector<std::int64_t> acc(N, 0);
  std::uint8_t q[256];
  for (std::uint32_t ti = 0; ti < nt_n; ++ti) {
    for (std::uint32_t tj = 0; tj < nt_k; ++tj) {
      const std::size_t tile_idx = static_cast<std::size_t>(ti) * nt_k + tj;
      DecodeTile(ci, streams + tile_idx * ci.W, q);
      for (std::uint32_t r = 0; r < 16U; ++r) {
        std::int64_t s = 0;
        for (std::uint32_t c = 0; c < 16U; ++c)
          s += static_cast<std::int64_t>(a[tj * 16U + c]) *
               static_cast<std::int64_t>(q[r * 16U + c]);
        acc[ti * 16U + r] += s;
      }
    }
  }
  for (std::uint32_t r = 0; r < N; ++r) {
    const double centered =
        static_cast<double>(acc[r]) -
        (static_cast<double>(ci.c256) / 256.0) * static_cast<double>(sum_a);
    y[r] = static_cast<float>(centered * static_cast<double>(act_scale) * unit *
                              static_cast<double>(HalfToFloat(s_row[r])));
  }
  if (rot_out > 1U) {
    FwhtBlocks(y, N, rot_out);
    for (std::uint32_t r = 0; r < N; ++r) {
      if (SignBit(sign_out, r))
        y[r] = -y[r];
    }
  }
}

}  // namespace gufo::fitq::detail
