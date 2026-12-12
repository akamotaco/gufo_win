#include "fitq/reference.hpp"

#include <fitq_common/reference_impl.hpp>

namespace gufo::ext::qwen38_flash_next_fitq {

void DecodePackedRotated(const FitqCodeInfo& ci, const std::uint32_t* streams,
                         double unit, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K, float* out) {
  ::gufo::fitq::detail::DecodePackedRotatedImpl(ci, streams, unit, s_row, N, K,
                                                out);
}

void DecodePlain8Rotated(const std::uint8_t* u8, const std::uint16_t* s_row,
                         std::uint32_t N, std::uint32_t K, float* out) {
  ::gufo::fitq::detail::DecodePlain8RotatedImpl(u8, s_row, N, K, out);
}

void DecodeInt8Row(const std::uint8_t* u8, const std::uint16_t* scale,
                   std::uint32_t R, std::uint32_t d, float* out) {
  ::gufo::fitq::detail::DecodeInt8RowImpl(u8, scale, R, d, out);
}

bool DecodePackedRow(const FitqCodeInfo& ci, const std::uint32_t* streams,
                     double unit, const std::uint16_t* scale,
                     std::uint32_t R, std::uint32_t d, float* out) {
  return ::gufo::fitq::detail::DecodePackedRowImpl(ci, streams, unit, scale, R,
                                                   d, out);
}

void UnrotateMatrixF64(const float* w_tilde, std::uint32_t N, std::uint32_t K,
                       const std::uint32_t* sign_in, std::uint32_t rot_in,
                       const std::uint32_t* sign_out, std::uint32_t rot_out,
                       float* out) {
  ::gufo::fitq::detail::UnrotateMatrixF64Impl(w_tilde, N, K, sign_in, rot_in,
                                              sign_out, rot_out, out);
}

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
  ::gufo::fitq::AddLowRankView lr_view{};
  const ::gufo::fitq::AddLowRankView* lr_ptr = nullptr;
  if (add_low_rank != nullptr) {
    lr_view.b = add_low_rank->b;
    lr_view.a = add_low_rank->a;
    lr_view.rank = add_low_rank->rank;
    lr_view.scale = 1.0F;
    lr_ptr = &lr_view;
  }
  ::gufo::fitq::detail::UnrotatePlain8Impl(
      u8, s_row, N, K, sign_in, rot_in, sign_out, rot_out, row_blocks,
      row_block_size, col_blocks, col_block_size, q8_out, /*out_f16=*/false,
      left_ablate_vec, left_ablate_lam, lr_ptr);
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
  ::gufo::fitq::detail::UnrotatePlain8Impl(
      u8, s_row, N, K, sign_in, rot_in, sign_out, rot_out, row_blocks,
      row_block_size, col_blocks, col_block_size,
      reinterpret_cast<std::uint8_t*>(f16_out), /*out_f16=*/true, nullptr, 0.0F,
      nullptr);
}

void ReferencePackedLinearA8(const FitqCodeInfo& ci,
                             const std::uint32_t* streams, double unit,
                             const std::uint16_t* s_row,
                             const std::uint32_t* sign_in, std::uint32_t rot_in,
                             const std::uint32_t* sign_out,
                             std::uint32_t rot_out, std::uint32_t N,
                             std::uint32_t K, const float* x, float* y) {
  ::gufo::fitq::detail::ReferencePackedLinearA8Impl(
      ci, streams, unit, s_row, sign_in, rot_in, sign_out, rot_out, N, K, x, y);
}

}  // namespace gufo::ext::qwen38_flash_next_fitq
