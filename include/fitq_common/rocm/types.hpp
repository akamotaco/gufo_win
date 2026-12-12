#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::fitq_rocm {

/// Per-expert device metadata for mixed-width FITQ routed expert stacks.
struct FitqExpertDesc {
  std::uint64_t stream_word_offset{0};  // u32 word offset into stack.streams
  float unit{0.0F};
  float c_shift{0.0F};   // c256_s8 / 256.0f
  std::uint8_t code{0};  // FitqCode (0..6: t2..t6)
  std::uint8_t xor80{0}; // 1 if q ^ 0x80808080 needed for signed sdot4
  std::uint16_t W{0};    // u32 words per 16x16 tile (16..48)
  std::uint32_t pad{0};
};

/// Resident device view of one FITQ routed expert stack (`gate_up` or `down`).
struct FitqExpertStack {
  const std::uint32_t* streams{nullptr};
  const __half* s_row{nullptr};             // [E][N]
  const std::uint32_t* out_signs{nullptr};  // [E][N/32] (null if rot_out == 1)
  const std::uint32_t* sign_in{nullptr};    // [1][K/32] if shared_sign_in, else [E][K/32]
  const FitqExpertDesc* descs{nullptr};     // [E]
  std::uint32_t N{0};                       // rows per expert
  std::uint32_t K{0};                       // cols per expert
  std::uint32_t experts{0};
  std::uint32_t rot_in{1};
  std::uint32_t rot_out{1};
  bool shared_sign_in{false};
  bool fused_gate_up{false};
};

/// Reusable device scratch for A8 rotated activations and decode expert groups.
struct FitqScratch {
  std::int8_t* act_i8{nullptr};               // [max_act_rows][max_K]
  float* act_scale{nullptr};                  // [max_act_rows]
  std::int32_t* act_sum{nullptr};             // [max_act_rows]
  std::uint64_t* decode_groups{nullptr};      // [max_act_rows] packed {e | (m<<16), start}
  std::uint32_t* decode_num_groups{nullptr};  // [1] active group count
  std::size_t act_i8_bytes{0};
  std::uint32_t max_act_rows{0};
};

/// Per-code tile ranges for bucketed `<Code, W>` specialized prefill launches.
struct FitqCodeBuckets {
  std::uint32_t offset[7]{};
  std::uint32_t count[7]{};
};

inline constexpr std::uint32_t kFitqPrefillTileRows = 64U;

}  // namespace gufo::fitq_rocm
