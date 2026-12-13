# gemma4-fitq-ext

Unofficial standalone [Gufo](https://github.com/gufo-org/gufo) model extension adding native **[FITQ (Fewest-Instruction Trellis Quantization)](https://github.com/Morrowmake/fitq)** runtime support for **Gemma 4 26B-A4B (MoE)** and **Gemma 4 31B (Dense)** on AMD RDNA3 (`gfx1151` / Strix Halo) wave32 ROCm.

> **Attribution:** **FITQ** (the format specification, trellis encoding, GPU quantizer, and evaluation suite) is created and maintained entirely by **Morrowmake** at [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq), and the upstream Gemma 4 Gufo engine is by [`franzmoca/gemma4-gufo-extension`](https://github.com/franzmoca/gemma4-gufo-extension) on top of [`gufo-org/gufo`](https://github.com/gufo-org/gufo). FITQ is **not** my creation; this repository only provides an unofficial `gfx1151` Gufo runtime bridge for `.fitq` checkpoints quantized with `Morrowmake/fitq`.

## Overview

- **Gemma 4 26B-A4B (MoE)**: Keeps all 30 layers of routed MoE experts (`128` experts / `8` active per token) natively packed in FITQ format (`t2`–`t6`) on GPU with dedicated wave32 `v_dot4` decode/grouped-verify and `v_wmma_i32_16x16x16_iu8` prefill kernels, while dense projections unrotate to `Q8_0` at load time to reuse Gufo's fused attention, MTP, vision, and HIP-graph paths.
- **Gemma 4 31B (Dense)**: Keeps all 60 layers of dense attention (`q/k/v/o_proj`) and FFN (`gate/up/down_proj`) projections natively in FITQ format on GPU (`17.11 GiB` for 5.0 bpw) via the `ExternalDense` hook in [`gemma4-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-ext), with full MTP speculative decoding, BF16 vision, and 262K context support.
- **Optional load-time / runtime abliteration**:
  - `GUFO_GEMMA4_ABLITERATE`: Supports `G4AB` (26B MoE Householder + dense out_proj load-time baking) and `G4LR` (31B Dense low-rank `attn_o`/`mlp_down` delta via HIP-graph-safe `FitqAddLowRank`), with isolated prompt-cache identity.

## Architecture & Kernel Optimizations (`gfx1151` Wave32)

- **FITQ container & format (`fitq/format.hpp`, `fitq/container.{hpp,cpp}`, `fitq/reference.{hpp,cpp}`)**:
  - Streaming JSON header parser with SHA-256 verification and all 7 FITQ trellis code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) + `plain8` + `int8row` + exact tensors.
- **Dense 31B native GPU kernels (`fitq/rocm/gemma4_fitq.hip.cpp`, `gemma4/dense.cpp`)**:
  - **Per-256-block rotated A8 activation quantization**: Zero-LDS wave32 register FWHT for `rot_in ∈ {1, 64, 128, 256}` and LDS FWHT for `rot_in ∈ {512, 1024, 2048, 4096}` (`o_proj` `K=8192/16384`).
  - **Zero-LDS Split-K Decode & MTP Verify (`1 ≤ n ≤ 16`)**: Branchless 2-tile ping-pong pipelining, clamped batched `s_load_b128`, interleaved `v_dot4_i32_i8` (`MaxM ∈ {1, 8, 16}`), and zero-LDS 1-wave `UnrotateOut128Reg` + fused GeGLU reduction (`0 B` scratch spills, row-0 bit-exact across `n=1..16` for MTP).
  - **Two-pass `BM=128, BN=128` WMMA Prefill (`n > 16`)**: `<Code, W>` specialized `v_wmma_i32_16x16x16_iu8` kernels (fused `gate+up+R_out^-1+GeGLU` + standalone `FitqDensePrefill128Kernel`). Two-pass `a0`→`a1` scheduling with strict 2-buffer LDS ping-pong (`8 VGPRs` vs `24 VGPRs`) eliminates back-to-back `VALU_DEP_1` accumulator RAW stalls, shrinks `GateUpGeGluPrefill128` 7× to fit the 32 KiB L0 I-cache, and keeps every active code (`t3`, `t3p5`, `t4`, `t5`, `t6`, `plain8`) at **`176–188 VGPRs` (`scr = 0`, 8 waves/SIMD)**.
  - **Load-time GPU `plain8` block-tiled repack (`FitqRepackPlain8Tiles16x16`)**: Repacks raw row-major `plain8` `[N][K]` into `[N/128][K/16][128_rows][16_cols]` signed `int8` on GPU at load time (`< 40 ms`, `0 B` extra resident VRAM), eliminating power-of-2 L1D/DRAM bank conflicts on `o_proj` (`K=8192/16384`) and streaming 32 KiB linearly per 256-col block.

## Measured Performance (Windows 11, AMD Strix Halo `gfx1151`)

Platform: **AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 96 GiB VRAM carve-out / 128 GiB LPDDR5X-8000 unified memory)**, Windows 11, TheRock ROCm `10.1.0`, **262K context**, 1 session, BF16 vision projector, `cache-ram 2 GiB`, `temperature = 0`.

### 1. Gemma 4 26B-A4B (MoE) — FITQ vs GGUF Q8_0

| Model / Configuration | Load Time | Dedicated VRAM (262K ctx) | Prefill (`2.5K` / `10.5K` ctx) | Decode (short / `2.5K` / `10.5K` ctx) |
|---|---:|---:|---:|---:|
| [`gemma-4-26B-A4B-it-FITQ-4.0bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw) (AR) | `10.9 s` | **`23.53 GiB`** | **`3,239`** / `3,113 tok/s` | `46.1` / `44.5` / `43.7 tok/s` |
| [`gemma-4-26B-A4B-it-FITQ-4.0bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw) (+ MTP) | `11.2 s` | **`24.01 GiB`** | `3,148` / `3,072 tok/s` | **`111.0`** / **`86.1`** / **`76.4 tok/s`** (`55–68%` acc) |
| [`gemma-4-26B-A4B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-5.0bpw) (AR) | `12.3 s` | **`26.20 GiB`** | `3,159` / `3,071 tok/s` | `45.2` / `43.3` / `42.4 tok/s` |
| [`gemma-4-26B-A4B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-5.0bpw) (+ MTP) | `10.8 s` | **`26.68 GiB`** | `3,145` / `3,041 tok/s` | **`98.8`** / **`86.2`** / **`78.1 tok/s`** (`55–67%` acc) |
| *Reference: GGUF `Q8_0` (+ MTP)* | *`9.2 s`* | *`35.76 GiB`* | *`3,270` / `3,256 tok/s`* | *`98.4` / `62.2` / `61.3 tok/s` (`48–72%` acc)* |

### 2. Gemma 4 31B & G4-MeroMero-v2-31B (Dense) — Native GPU FITQ 5.0 bpw

| Model / Configuration | Load Time | Dedicated VRAM (262K ctx) | Prefill (`2.5K` / `10.5K` ctx) | Decode (short / `2.5K` / `10.5K` ctx) |
|---|---:|---:|---:|---:|
| [`gemma-4-31B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) (AR) | `10.1 s` | **`39.48 GiB`** | `434` / `449 tok/s` | `9.24` / `8.88` / `8.70 tok/s` |
| [`gemma-4-31B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) (+ MTP) | `10.7 s` | **`40.18 GiB`** | `458` / `444 tok/s` | **`26.70`** / **`27.75`** / **`30.18 tok/s`** (`46.6%` acc) |
| [`gemma-4-31B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) (+ G4LR + MTP) | `10.7 s` | **`40.13 GiB`** | `453` / `440 tok/s` | `25.61` / `24.74` / `25.60 tok/s` (`41.0%` acc) |
| [`G4-MeroMero-v2-31B-FITQ-5.0bpw`](https://huggingface.co/akamotaco/G4-MeroMero-v2-31B-FITQ-5.0bpw) (AR) | `10.7 s` | **`39.48 GiB`** | **`463`** / **`456 tok/s`** | `9.39` / `9.04` / `8.81 tok/s` |
| [`G4-MeroMero-v2-31B-FITQ-5.0bpw`](https://huggingface.co/akamotaco/G4-MeroMero-v2-31B-FITQ-5.0bpw) (+ MTP) | `11.3 s` | **`40.10 GiB`** | `450` / `448 tok/s` | **`30.22`** / **`24.15`** / **`25.09 tok/s`** (`42.1%` acc) |

### 3. Cold-Cache GPU Kernel Micro-Benchmarks (31B Dense Shapes, 640 MiB Rotating Pool)

| Kernel / Projection | Decode `n=1` | MTP Verify `n=8` | Prefill `n=2048` | VGPRs (`scr=0`) |
|---|---:|---:|---:|---:|
| `down_proj` (`5376×21504`, `plain8` block-tiled) | **`233.4 GB/s`** (`495 us`) | **`223.6 GB/s`** (`517 us`) | **`39.0 TOPS`** (`12.13 ms`) | `181` (8 w/SIMD) |
| `down_proj` (`5376×21504`, `t5` / `t6`) | `212.2` / `174.7 GB/s` | `188.6` / `163.9 GB/s` | **`36.0` / `37.2 TOPS`** | `188` (8 w/SIMD) |
| `gate+up+GeGLU` (`2×21504×5376`, `t5` / `t6`) | `200.0` / `209.5 GB/s` | `186.6` / `193.1 GB/s` | **`34.4` / `35.9 TOPS`** | `183` (8 w/SIMD) |
| `o_proj` sliding (`5376×8192`, `plain8` block-tiled) | **`216.6 GB/s`** (`203 us`) | **`208.8 GB/s`** (`211 us`) | `24.9 TOPS` (`n=512`) | `181` (8 w/SIMD) |
| `o_proj` global (`5376×16384`, `plain8` block-tiled) | **`223.0 GB/s`** (`395 us`) | **`210.0 GB/s`** (`419 us`) | `22.6 TOPS` (`n=512`) | `181` (8 w/SIMD) |

## Held-Out Quality Evaluation (`fitq eval`, 6 Domains, 48 Docs, FP32 Accum)

| Checkpoint | Disk / Text GPU | TP Compat | Eval Mode | Forward KL | Top-1 | Top-5 | ΔPPL vs BF16 |
|---|---:|---|---|---:|---:|---:|---:|
| [`gemma-4-26B-A4B-it-FITQ-4.0bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw) | `13.39` / `12.83 GiB` | `TP=1` | A8 (BF16 floor `0.4596`) | `0.6643` (`1.44×`) | `78.43%` | `92.76%` | `+0.51%` |
| [`gemma-4-26B-A4B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-5.0bpw) | `16.24` / `15.68 GiB` | `TP=1` | A8 (BF16 floor `0.4596`) | **`0.5341`** (`1.16×`) | **`81.04%`** | **`94.22%`** | **`-2.72%`** |
| [`gemma-4-31B-it-FITQ-4.0bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-4.0bpw) | `16.83` / `16.28 GiB` | `TP=1/2/4` | A8 / A16 | `0.3515` / `0.3431` | `86.09%` / `85.99%` | `96.67%` / `96.58%` | `+1.94%` / `+1.35%` |
| [`gemma-4-31B-it-FITQ-5.0bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) | `20.24` / `19.68 GiB` | `TP=1/2/4` | A8 / A16 | **`0.2678`** / **`0.1834`** | **`88.65%`** / **`90.49%`** | **`97.41%`** / **`98.24%`** | **`+0.86%`** / **`-0.22%`** |
| [`G4-MeroMero-v2-31B-FITQ-5.0bpw`](https://huggingface.co/akamotaco/G4-MeroMero-v2-31B-FITQ-5.0bpw) | `20.24` / `19.68 GiB` | `TP=1/2/4` | A8 / A16 | **`0.2685`** / **`0.2198`** | **`87.40%`** / **`88.70%`** | **`97.19%`** / **`97.83%`** | `+7.27%` / `+7.92%` |

- **Operator parity (`tests/fitq_ops_test.cpp`)**: Passes all 7 FITQ trellis codes (`t2`–`t6`) + `plain8` across both 26B MoE (`[DECODE]`, `[GROUPED]`, `[PREFILL]`) and 31B Dense (`rot_in=256/2048/4096`, MTP row-0 bit-exact across `n=1/5/13`, fused GeGLU, `G4LR`).

## Build & Usage

Requires [`fitq-common`](https://github.com/akamotaco/gufo_win/tree/fitq-common) checked out as a sibling directory `../fitq-common` (or passed via `-DGUFO_FITQ_COMMON_DIR=<path>`) and [`gemma4-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-ext) (with the `ExternalDense` hook) passed alongside `gemma4-fitq-ext` via `-DGUFO_EXTENSION_DIRS`:

```powershell
# Configure & build Gufo with Gemma 4 + Gemma 4 FITQ extensions (Windows example)
cmake --preset windows-release -DGUFO_EXTENSION_DIRS="C:/path/to/gemma4-ext;C:/path/to/gemma4-fitq-ext"
cmake --build --preset windows-release --target gufo gemma4_fitq_ops_test -j 8

# Serve Gemma 4 31B FITQ 5.0 bpw with MTP + BF16 vision
gufo.exe serve --host 127.0.0.1 --port 8081 --sessions 1 llm `
  --model C:\path\to\gemma-4-31B-it-FITQ-5.0bpw `
  --context 262144 --cache-ram-bytes 2147483648 `
  --mmproj C:\path\to\mmproj-BF16.gguf `
  --speculative mtp --mtp-model C:\path\to\mtp-gemma-4-31B-it-Q8_0.gguf

# Optional: load-time / runtime abliteration (G4AB for 26B, G4LR for 31B)
$env:GUFO_GEMMA4_ABLITERATE = "C:\path\to\gemma4-31b-abliterate.bin"
```

## License

MIT — model weights keep their respective upstream licenses (Apache 2.0 for Gemma 4 26B-A4B / 31B / G4-MeroMero-v2-31B).
