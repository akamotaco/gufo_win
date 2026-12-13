# fitq-common

Header-only shared [FITQ (Fewest-Instruction Trellis Quantization)](https://github.com/Morrowmake/fitq) loader and AMD RDNA3 (`gfx11` / `gfx1151` wave32) ROCm/HIP MoE kernel library consumed by [`qwen38-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/qwen38-fitq-ext) and [`gemma4-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-fitq-ext).

> **Attribution:** **FITQ** (format specification, trellis codes, GPU quantizer, and evaluation suite) is created and maintained by **Morrowmake** at [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) — **not** by the author of this repository. This branch is an unofficial third-party consumer/port for running `.fitq` checkpoints inside [Gufo](https://github.com/gufo-org/gufo) on AMD `gfx1151`.

## Contents

- `include/fitq_common/format.hpp` — FITQ trellis code types (`t2`–`t6`, `plain8`, `int8row`, exact), metadata descriptors, and validation helpers.
- `include/fitq_common/container.hpp`, `container_impl.hpp` — Streaming zero-DOM `.fitq` JSON header parser and SHA-256 verification.
- `include/fitq_common/reference.hpp`, `reference_impl.hpp` — Lookup-free CPU reference decoders and Walsh-Hadamard transforms.
- `include/fitq_common/rocm/types.hpp` — Shared ROCm/HIP parameter structs (`namespace gufo::fitq_rocm`).
- `include/fitq_common/rocm/trellis_gfx11.cuh` — Wave32 coalesced half-wave `__shfl` trellis tile decoders and register/LDS FWHT helpers.
- `include/fitq_common/rocm/rotate_quant.cuh` — Per-256-block rotated A8 dynamic activation quantization kernels.
- `include/fitq_common/rocm/moe_decode.cuh` — Wave32 `v_dot4_i32_i8` single-token and grouped speculative-verify MoE decode kernels.
- `include/fitq_common/rocm/moe_prefill.cuh` — Wave32 `v_wmma_i32_16x16x16_iu8_w32` bucketed MoE prefill kernels (`SwiGLU` / `GeGLU`).

## Usage

Check out this branch as a sibling directory named `fitq-common` next to `qwen38-fitq-ext` / `gemma4-fitq-ext`, or pass its path explicitly to CMake via `-DGUFO_FITQ_COMMON_DIR=<path>`.

## License

MIT
