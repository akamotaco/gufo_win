#include "fitq/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace gufo::ext::qwen38_flash_next_fitq {
namespace {

void QuantizeRowQ8_0(const float* x, std::uint8_t* out, std::size_t cols) {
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

void PermuteVectorBlocks(float* dst, const float* src, std::uint32_t len,
                         const std::vector<std::uint32_t>& blocks,
                         std::uint32_t block_size) {
  if (blocks.empty()) {
    if (dst != src)
      std::memcpy(dst, src, static_cast<std::size_t>(len) * sizeof(float));
    return;
  }
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    std::memcpy(dst + b * block_size, src + static_cast<std::size_t>(blocks[b]) * block_size,
                static_cast<std::size_t>(block_size) * sizeof(float));
  }
}

}  // namespace

void DecodePackedRotated(const FitqCodeInfo& ci, const std::uint32_t* streams,
                         double unit, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K, float* out) {
  const std::uint32_t nt_n = N / 16U;
  const std::uint32_t nt_k = K / 16U;
  std::uint8_t q[256];
  for (std::uint32_t ti = 0; ti < nt_n; ++ti) {
    for (std::uint32_t tj = 0; tj < nt_k; ++tj) {
      const std::size_t tile_idx =
          static_cast<std::size_t>(ti) * nt_k + tj;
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

void DecodePlain8Rotated(const std::uint8_t* u8, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K, float* out) {
  for (std::uint32_t r = 0; r < N; ++r) {
    const float sr = HalfToFloat(s_row[r]);
    const std::uint8_t* src = u8 + static_cast<std::size_t>(r) * K;
    float* dst = out + static_cast<std::size_t>(r) * K;
    for (std::uint32_t c = 0; c < K; ++c)
      dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
  }
}

void DecodeInt8Row(const std::uint8_t* u8, const std::uint16_t* scale,
                   std::uint32_t R, std::uint32_t d, float* out) {
  for (std::uint32_t r = 0; r < R; ++r) {
    const float sc = HalfToFloat(scale[r]);
    const std::uint8_t* src = u8 + static_cast<std::size_t>(r) * d;
    float* dst = out + static_cast<std::size_t>(r) * d;
    for (std::uint32_t c = 0; c < d; ++c)
      dst[c] = sc * static_cast<float>(static_cast<int>(src[c]) - 128);
  }
}

bool DecodePackedRow(const FitqCodeInfo& ci, const std::uint32_t* streams,
                     double unit, const std::uint16_t* scale,
                     std::uint32_t R, std::uint32_t d, float* out) {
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

void UnrotateMatrixF64(const float* w_tilde, std::uint32_t N, std::uint32_t K,
                       const std::uint32_t* sign_in, std::uint32_t rot_in,
                       const std::uint32_t* sign_out, std::uint32_t rot_out,
                       float* out) {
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

namespace {

void WriteRowF16(const float* x, std::uint8_t* out, std::size_t cols) {
  auto* dst = reinterpret_cast<std::uint16_t*>(out);
  for (std::size_t i = 0; i < cols; ++i)
    dst[i] = FloatToHalf(x[i]);
}

void ApplyLowRankDelta(float* row, std::uint32_t K, std::uint32_t dst_r,
                       const FitqAddLowRank* add_lr) {
  if (add_lr == nullptr || add_lr->rank == 0U || add_lr->a == nullptr ||
      add_lr->b == nullptr)
    return;
  const float* b_row =
      add_lr->b + static_cast<std::size_t>(dst_r) * add_lr->rank;
  for (std::uint32_t k = 0; k < add_lr->rank; ++k) {
    const float bk = b_row[k];
    if (bk == 0.0F)
      continue;
    const float* ak = add_lr->a + static_cast<std::size_t>(k) * K;
    for (std::uint32_t c = 0; c < K; ++c)
      row[c] += bk * ak[c];
  }
}

void UnrotatePlain8Impl(const std::uint8_t* u8, const std::uint16_t* s_row,
                        std::uint32_t N, std::uint32_t K,
                        const std::uint32_t* sign_in, std::uint32_t rot_in,
                        const std::uint32_t* sign_out, std::uint32_t rot_out,
                        const std::vector<std::uint32_t>& row_blocks,
                        std::uint32_t row_block_size,
                        const std::vector<std::uint32_t>& col_blocks,
                        std::uint32_t col_block_size,
                        std::uint8_t* dst_out, bool out_f16,
                        const float* left_ablate_vec,
                        float left_ablate_lam,
                        const FitqAddLowRank* add_low_rank) {
  // Process in independent chunks of `chunk_rows = max(rot_out, 1)` rows so
  // each worker thread runs with tiny L2-resident buffers and zero giant N*K
  // temporary FP32 allocation (unless left-side Householder projection is
  // requested on this matrix, which couples all N rows per column).
  const std::uint32_t chunk_rows = rot_out > 1U ? rot_out : 16U;
  const std::uint32_t n_chunks = N / chunk_rows;
  const std::size_t out_row_bytes =
      out_f16 ? static_cast<std::size_t>(K) * 2U : (K / 32U) * 34U;
  const bool do_left_ablate =
      left_ablate_vec != nullptr && left_ablate_lam != 0.0F && row_blocks.empty();

  // Map source row -> destination row (or UINT32_MAX if dropped by slice).
  std::vector<std::uint32_t> dst_of_src_row(N, UINT32_MAX);
  if (row_blocks.empty()) {
    for (std::uint32_t r = 0; r < N; ++r)
      dst_of_src_row[r] = r;
  } else {
    for (std::size_t b = 0; b < row_blocks.size(); ++b) {
      const std::uint32_t src_base = row_blocks[b] * row_block_size;
      const std::uint32_t dst_base = static_cast<std::uint32_t>(b) * row_block_size;
      for (std::uint32_t i = 0; i < row_block_size; ++i)
        dst_of_src_row[src_base + i] = dst_base + i;
    }
  }

  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const unsigned workers = std::min<unsigned>(hw, std::max(1U, n_chunks));

  if (do_left_ablate) {
    // Full-matrix FP32 path for left-side Householder projection:
    //   W' = (I - lam * v * v^T) * W  =>  W'[r, c] = W[r, c] - lam * v[r] * dot(v, W[:, c]).
    std::vector<float> full(static_cast<std::size_t>(N) * K);
    const float inv_sqrt_out =
        rot_out > 1U ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(rot_out)))
                     : 1.0F;

    auto run_parallel = [&](auto&& fn, unsigned n_threads) {
      if (n_threads <= 1U) {
        fn(0U);
      } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (unsigned w = 0; w < n_threads; ++w)
          threads.emplace_back(fn, w);
        for (auto& th : threads)
          th.join();
      }
    };

    // Pass 1: Unrotate into `full[N, K]`.
    run_parallel(
        [&](unsigned wid) {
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
              if (rot_in > 1U) {
                FwhtBlocks(dst, K, rot_in);
                for (std::uint32_t c = 0; c < K; ++c) {
                  if (SignBit(sign_in, c))
                    dst[c] = -dst[c];
                }
              }
            }
            if (rot_out > 1U) {
              for (std::uint32_t h = 1; h < rot_out; h <<= 1) {
                const std::uint32_t step = h << 1;
                for (std::uint32_t i = 0; i < rot_out; i += step) {
                  for (std::uint32_t j = 0; j < h; ++j) {
                    float* pa = blk + static_cast<std::size_t>(i + j) * K;
                    float* pb = blk + static_cast<std::size_t>(i + j + h) * K;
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
                float* row = blk + static_cast<std::size_t>(r) * K;
                for (std::uint32_t c = 0; c < K; ++c)
                  row[c] *= s;
              }
            }
          }
        },
        workers);

    // Pass 2: Cache-tiled left-side Householder projection across columns (64 cols/tile).
    constexpr std::uint32_t kColTile = 64U;
    const std::uint32_t n_ctiles = (K + kColTile - 1U) / kColTile;
    const unsigned col_workers = std::min<unsigned>(hw, std::max(1U, n_ctiles));
    run_parallel(
        [&](unsigned wid) {
          double dots[kColTile];
          for (std::uint32_t ct = wid; ct < n_ctiles; ct += col_workers) {
            const std::uint32_t c0 = ct * kColTile;
            const std::uint32_t cn = std::min(kColTile, K - c0);
            for (std::uint32_t j = 0; j < cn; ++j)
              dots[j] = 0.0;
            for (std::uint32_t r = 0; r < N; ++r) {
              const double vr = static_cast<double>(left_ablate_vec[r]);
              const float* row = full.data() + static_cast<std::size_t>(r) * K + c0;
              for (std::uint32_t j = 0; j < cn; ++j)
                dots[j] += vr * static_cast<double>(row[j]);
            }
            float scales[kColTile];
            for (std::uint32_t j = 0; j < cn; ++j)
              scales[j] = static_cast<float>(static_cast<double>(left_ablate_lam) * dots[j]);
            for (std::uint32_t r = 0; r < N; ++r) {
              const float vr = left_ablate_vec[r];
              float* row = full.data() + static_cast<std::size_t>(r) * K + c0;
              for (std::uint32_t j = 0; j < cn; ++j)
                row[j] -= vr * scales[j];
            }
          }
        },
        col_workers);

    // Pass 3: Optional column block permutation + Q8_0 quantization.
    const unsigned row_workers = std::min<unsigned>(hw, std::max(1U, N));
    run_parallel(
        [&](unsigned wid) {
          std::vector<float> perm_row(K);
          const std::uint32_t per = (N + row_workers - 1U) / row_workers;
          const std::uint32_t lo = wid * per;
          const std::uint32_t hi = std::min(N, lo + per);
          for (std::uint32_t r = lo; r < hi; ++r) {
            const float* src_row = full.data() + static_cast<std::size_t>(r) * K;
            const float* quant_src = src_row;
            if (!col_blocks.empty()) {
              PermuteVectorBlocks(perm_row.data(), src_row, K, col_blocks, col_block_size);
              quant_src = perm_row.data();
            }
            if (out_f16)
              WriteRowF16(quant_src, dst_out + static_cast<std::size_t>(r) * out_row_bytes, K);
            else
              QuantizeRowQ8_0(quant_src, dst_out + static_cast<std::size_t>(r) * out_row_bytes, K);
          }
        },
        row_workers);
    return;
  }

  auto worker = [&](unsigned wid) {
    std::vector<float> block(static_cast<std::size_t>(chunk_rows) * K);
    std::vector<float> perm_row(K);
    const float inv_sqrt_out =
        rot_out > 1U ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(rot_out)))
                     : 1.0F;

    for (std::uint32_t ch = wid; ch < n_chunks; ch += workers) {
      const std::uint32_t r0 = ch * chunk_rows;
      // Check if any row in this chunk is kept.
      bool keep_any = false;
      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        if (dst_of_src_row[r0 + r] != UINT32_MAX) {
          keep_any = true;
          break;
        }
      }
      if (!keep_any)
        continue;

      // 1. Dequantize plain8 chunk + input Hadamard + input signs.
      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        const std::uint32_t row = r0 + r;
        const float sr = HalfToFloat(s_row[row]);
        const std::uint8_t* src = u8 + static_cast<std::size_t>(row) * K;
        float* dst = block.data() + static_cast<std::size_t>(r) * K;
        for (std::uint32_t c = 0; c < K; ++c)
          dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
        if (rot_in > 1U) {
          FwhtBlocks(dst, K, rot_in);
          for (std::uint32_t c = 0; c < K; ++c) {
            if (SignBit(sign_in, c))
              dst[c] = -dst[c];
          }
        }
      }

      // 2. Output Hadamard along the `chunk_rows == rot_out` rows (vectorizable across K!).
      if (rot_out > 1U) {
        for (std::uint32_t h = 1; h < rot_out; h <<= 1) {
          const std::uint32_t step = h << 1;
          for (std::uint32_t i = 0; i < rot_out; i += step) {
            for (std::uint32_t j = 0; j < h; ++j) {
              float* pa = block.data() + static_cast<std::size_t>(i + j) * K;
              float* pb = block.data() + static_cast<std::size_t>(i + j + h) * K;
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
          float* row = block.data() + static_cast<std::size_t>(r) * K;
          for (std::uint32_t c = 0; c < K; ++c)
            row[c] *= s;
        }
      }

      // 3. Optional column block permutation, low-rank delta, and quantization.
      for (std::uint32_t r = 0; r < chunk_rows; ++r) {
        const std::uint32_t dst_r = dst_of_src_row[r0 + r];
        if (dst_r == UINT32_MAX)
          continue;
        float* src_row = block.data() + static_cast<std::size_t>(r) * K;
        float* quant_src = src_row;
        if (!col_blocks.empty()) {
          PermuteVectorBlocks(perm_row.data(), src_row, K, col_blocks, col_block_size);
          quant_src = perm_row.data();
        }
        if (add_low_rank != nullptr)
          ApplyLowRankDelta(quant_src, K, dst_r, add_low_rank);
        if (out_f16)
          WriteRowF16(quant_src, dst_out + static_cast<std::size_t>(dst_r) * out_row_bytes, K);
        else
          QuantizeRowQ8_0(quant_src, dst_out + static_cast<std::size_t>(dst_r) * out_row_bytes, K);
      }
    }
  };

  if (workers == 1U) {
    worker(0);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (unsigned w = 0; w < workers; ++w)
      threads.emplace_back(worker, w);
    for (auto& th : threads)
      th.join();
  }
}

}  // namespace

void UnrotatePlain8ToQ8_0(const std::uint8_t* u8, const std::uint16_t* s_row,
                          std::uint32_t N, std::uint32_t K,
                          const std::uint32_t* sign_in, std::uint32_t rot_in,
                          const std::uint32_t* sign_out, std::uint32_t rot_out,
                          const std::vector<std::uint32_t>& row_blocks,
                          std::uint32_t row_block_size,
                          const std::vector<std::uint32_t>& col_blocks,
                          std::uint32_t col_block_size,
                          std::uint8_t* q8_out,
                          const float* left_ablate_vec,
                          float left_ablate_lam,
                          const FitqAddLowRank* add_low_rank) {
  UnrotatePlain8Impl(u8, s_row, N, K, sign_in, rot_in, sign_out, rot_out,
                     row_blocks, row_block_size, col_blocks, col_block_size,
                     q8_out, /*out_f16=*/false, left_ablate_vec,
                     left_ablate_lam, add_low_rank);
}

void UnrotatePlain8ToF16(const std::uint8_t* u8, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K,
                         const std::uint32_t* sign_in, std::uint32_t rot_in,
                         const std::uint32_t* sign_out, std::uint32_t rot_out,
                         const std::vector<std::uint32_t>& row_blocks,
                         std::uint32_t row_block_size,
                         const std::vector<std::uint32_t>& col_blocks,
                         std::uint32_t col_block_size,
                         std::uint16_t* f16_out) {
  UnrotatePlain8Impl(u8, s_row, N, K, sign_in, rot_in, sign_out, rot_out,
                     row_blocks, row_block_size, col_blocks, col_block_size,
                     reinterpret_cast<std::uint8_t*>(f16_out), /*out_f16=*/true,
                     nullptr, 0.0F, nullptr);
}

void ReferencePackedLinearA8(const FitqCodeInfo& ci,
                             const std::uint32_t* streams, double unit,
                             const std::uint16_t* s_row,
                             const std::uint32_t* sign_in, std::uint32_t rot_in,
                             const std::uint32_t* sign_out,
                             std::uint32_t rot_out, std::uint32_t N,
                             std::uint32_t K, const float* x, float* y) {
  // 1. Rotate activation x -> x_rot = had_in(sign_in * x)
  std::vector<float> x_rot(x, x + K);
  if (rot_in > 1U) {
    for (std::uint32_t c = 0; c < K; ++c) {
      if (SignBit(sign_in, c))
        x_rot[c] = -x_rot[c];
    }
    FwhtBlocks(x_rot.data(), K, rot_in);
  }
  // 2. Dynamic per-token int8 quantization (§9.2)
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
  // 3. Exact integer dot product with decoded tiles (§9.3)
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
  // 4. Epilogue + inverse output rotation
  for (std::uint32_t r = 0; r < N; ++r) {
    const double centered =
        static_cast<double>(acc[r]) - (static_cast<double>(ci.c256) / 256.0) * static_cast<double>(sum_a);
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

}  // namespace gufo::ext::qwen38_flash_next_fitq
