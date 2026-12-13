# qwen38-fitq-ext

Unofficial standalone [Gufo](https://github.com/gufo-org/gufo) model extension adding native **[FITQ (Fewest-Instruction Trellis Quantization)](https://github.com/Morrowmake/fitq)** runtime support for **Qwen3.8-Flash-Next** (`qwen4_exp`) on AMD RDNA3 (`gfx1151` / Strix Halo) wave32 ROCm.

> **Attribution:** **FITQ** (the format specification, trellis encoding, GPU quantizer, and evaluation suite) is created and maintained entirely by **Morrowmake** at [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq), and the underlying inference engine is [`gufo-org/gufo`](https://github.com/gufo-org/gufo). FITQ is **not** my creation; this repository only provides an unofficial `gfx1151` Gufo runtime bridge to run `.fitq` checkpoints produced with `Morrowmake/fitq`.

## What is FITQ?

**FITQ** (Fewest-Instruction Trellis Quantization) packs weight matrices into 16×16 trellis-coded tiles (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) combined with Walsh-Hadamard input/output rotations and dynamic per-row signed `int8` activations (**A8** route). Because tile decoding uses branchless lookup-free integer arithmetic and accumulates via standard `int8×int8 → int32` instructions (`v_dot4_i32_i8` / RDNA3 `v_wmma_i32_16x16x16_iu8_w32`), FITQ delivers high quantization fidelity and fast matrix-core prefill on GPUs without native FP4 hardware (such as AMD Strix Halo `gfx1151`).

## Tested Environment & Models

- **Platform**: Windows 11 (native Windows build), AMD Ryzen AI Max+ 395 / Strix Halo (`gfx1151`, 96 GiB dedicated VRAM / 128 GiB unified memory), TheRock ROCm `10.1.0`, CMake + Ninja + MSVC 2022 + `clang-cl`
- **Target checkpoint**: [`Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake) (rev `0cca81faa3c94599bcce7932b235909f8523fdad`) — single ~106 GiB `.fitq` container (`52.8 GiB` native FITQ `t3`–`t6` routed experts on GPU + `48.3 GiB` 128-shard `int8row` PLE n-gram table streamed from SSD)
- **DFlash2 speculative drafter**: [`Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake) loaded **natively from `.fitq`** (`583.4 MiB`, ~357 MB active `t6` linear weights + 254 MB exact `BF16` selector codebooks — zero GGUF conversion required; also compatible with standard `Qwen3.8-Flash-Next` DFlash2 GGUFs such as `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`)
- **Vision projector (optional)**: `mmproj-BF16.gguf` from `unsloth/Qwen3.8-Flash-Next-GGUF`
- **Core Gufo requirement**: Requires `NgramTable::OpenEncoded` with optional `NgramRowReader` ([gufo-org/gufo#1802](https://github.com/gufo-org/gufo/pull/1802), merged at `7e26ff1c`) for streaming the 128-shard split-part `int8row` PLE n-gram table through Gufo's row cache.

## Architecture & Optimizations

- **FITQ container & spec (`fitq/format.hpp`, `fitq/container.{hpp,cpp}`, `fitq/reference.{hpp,cpp}`)**:
  - Zero-DOM streaming JSON header parser (~130 ms for 75,645 tensors / 38.7 MB header) with SHA-256 signature & payload verification.
  - All 7 FITQ trellis code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`), §6.2–§6.3 lookup-free arithmetic decoders, and §7 Hadamard rotations.
- **Weight binding & streaming (`flash_next/bind.{hpp,cpp}`, `flash_next/weight_source.{hpp,cpp}`)**:
  - Routed MoE experts (`52.8 GiB`, mixed `t3`–`t6`) stay natively packed in FITQ format on GPU and upload in ascending file-offset order with batched metadata transfers (cold load `~36.5 s`, bit-exact).
  - Sharded 128-part `int8row` PLE n-gram table (`48.3 GiB`) streams on demand through Gufo's `NgramTable::OpenEncoded(..., read_row)` row cache.
  - Dense `plain8` projections (`3.95 GiB`) and `int8row` `embed_tokens` (`0.59 GiB`) unrotate & quantize in parallel to `Q8_0` during load (`~6.8 s`), reusing Gufo's fused dense/attention/GDN/HIP-graph kernels and enabling built-in **DFlash2** speculative decoding (`--speculative dflash2`). Sparse-attention `indexer_q`/`indexer_k` projections bind directly to `F16` to enable Gufo's single-launch `IndexerDecodeFused` path.
  - Optional zero-runtime-overhead **load-time Householder abliteration (`GUFO_FITQ_ABLITERATE`)**: when pointed to a `QFNV` v1 vector file, bakes `(I - lam * v * v^T)` directly into FP32 `attn_out`/`ssm_out` weights prior to `Q8_0` quantization (`+2.4 s` load time, `0 B` extra VRAM, `0 ms` decode/prefill overhead, isolated prompt-cache identity).
  - Optional zero-runtime-overhead **load-time `lm_head` low-rank delta (`GUFO_FITQ_LM_HEAD_LORA`)**: when pointed to a `QFNL` v1 low-rank file (e.g., multilingual Hanzi-leak suppression), bakes `strength * B @ A` directly into FP32 `lm_head.weight` rows prior to `Q8_0` quantization (`GUFO_FITQ_LM_HEAD_LORA_STRENGTH`, default `1.0`; `GUFO_FITQ_LM_HEAD_LORA_LATIN_SCALE`, default `0.0` to preserve English/code tokens with `0.00000` KLD; `< 0.3 s` load, `0 B` extra VRAM, `0 ms` runtime overhead, isolated prompt-cache identity).
- **ROCm/HIP wave32 kernels (`fitq/rocm/fitq.{hpp,hip.cpp}`, `flash_next/stages.{hpp,cpp}`)**:
  - Coalesced 1-load-per-word half-wave `__shfl` tile loading across all 7 code types.
  - **Prefill (`BN = 64`, `BK = 16`)**: Host-bucketed `<Code, W>` specialized RDNA3 matrix-core **`v_wmma_i32_16x16x16_iu8_w32`** kernels (`gate_up` `83 VGPR`, 256-row `down` `71–76 VGPR`, `0 B` scratch spill), 1-tile software pipelining, FP16 `s.gate` intermediate buffer with zero-LDS register-only `rot_in = 128` quantization, vectorized `half4` epilogue stores, and early `SharedExpert` side-stream overlap.
  - **Decode & DFlash2 verify**: `v_dot4_i32_i8` (`__builtin_amdgcn_sudot4`) + DPP register `Wht128`, 4/2-way K-splits, single-block device-side HIP-graph-safe `FitqBuildDecodeGroupsDirect` (`m <= 8` expert grouping with `m = 1, 2` unrolled fast paths and compact LDS), single-pass 640-thread `K = 2560` `rot_in = 512` quantizer (`28 VGPR`), and full `Stages::Linear` / `Stages::LinearGroup` support for `MoeBatch`.
  - **Native `.fitq` DFlash2 speculative drafter (`flash_next/dflash2_fitq.{hpp,cpp}`, `fitq/rocm/dflash2_fitq_ops.{hpp,hip.cpp}`)**:
    - Plugs into Gufo's `Dflash2::RegisterExternalLoader` hook so core Gufo keeps zero `fitq-common` dependency while `--dflash-model <dir-or-.fitq>` loads `.fitq` drafters natively (with SHA-256 cache fingerprinting and full `Dflash2::Propose` HIP-graph capture).
    - Batched RDNA3 Wave32 **`v_wmma_i32_16x16x16_iu8_w32`** `t6` GEMM with adaptive 4/8-wave K-split, overlapped weight + activation prefetch, and zero-extra-sync LDS-resident WHT512 (`K = 2560`, 4-wave; `K = 7680`, 30 KB LDS) / WHT4096 (`K = 4096`) A8 quantizers with coalesced `uint32_t` stores, plus exact `BF16` selector codebook row lookup (`GGML_TYPE_BF16`).
    - On controlled 6-case real-world greedy decode (`code_py`, `ko_novel`, `math_proof`, `json_ts`, `ko_tech`, `long_8k`; `6/6` bit-identical SHA-256 parity), native `FITQ-6.00bpw` (`54.89 tok/s`, `61.93%` accept) outperforms both converted `Q4_K_M` GGUF (`54.12 tok/s`, `61.80%`) and pure `Q6_K` GGUF (`53.72 tok/s`, `61.55%`), with `max_rel = 0.000000` operator parity against the CPU A8 reference.

## Measured Performance (Windows 11, `gfx1151` Strix Halo)

Target: `Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake` (+ converted `DFlash2-Q4_K_M` where indicated).

| Metric | AR | AR + DFlash2 (`Q4_K_M`) |
| --- | ---: | ---: |
| Model cold load time | **37.4 s** | **37.9 s** |
| Resident VRAM (weights only / 262K ctx + DFlash2 + vision) | **60.6 GiB** | **74.6 GiB** (dedicated) |
| `pp512` (`gufo bench -r 3`) | **1,366.9 tok/s** | **1,349.8 tok/s** |
| `pp2048` (`gufo bench -r 3`) | **1,752.8 tok/s** | **1,749.0 tok/s** |
| `pp4096` (`gufo bench -r 3`) | **1,803.6 tok/s** | **1,794.3 tok/s** |
| `tg128` / `tg256` (`gufo bench -r 3`) | **30.6 tok/s** | **156.0 tok/s** |
| Real-world 75-case HTTP decode (`gufo eval --greedy`, 228,671 tokens) | — | **75.45 tok/s** (71.1% accept, 4.27 tok/round) |

Prefill breakdown (`GUFO_FITQ_PROFILE=1`, `pp2048`, 48 layers): non-MoE `709.2 ms (60.1%)`, FITQ `gate_up+SwiGLU` `274.8 ms (23.3%)`, FITQ `down` `164.2 ms (13.9%)`, `rot_quant` + routing + epilogue `31.1 ms (2.6%)`.

## Quality Verification

- **Operator parity (`tests/fitq_ops_test.cpp`)**: All 7 FITQ code types (`t2`–`t6`) verified on `gfx1151` against the CPU A8 reference (`fitq/reference.cpp`) for `[DECODE]`, `[GRP-8]`, `[PREFILL]`, `[PREF16]`, `[BKT-F16]`, `[ROT2560]`, and `[DFLASH]` (`QKV`/`GU`/`O_4096`/`DOWN_7680`/`FC_12800`) (`max_rel = 0.000000` decode/`ROT2560`/`DFLASH`, `< 0.0081` F16 prefill).
- **AR vs DFlash2 greedy parity**: Bit-identical Korean multi-paragraph output across AR and `--speculative dflash2` at `temperature = 0`.
- **Official `gufo eval --greedy` (75 pinned Antirez DS4 capability questions, `--think off`, `-c 32768`, FITQ 3.90bpw + DFlash2)**:
  - **Overall**: **`58 / 75` (`77.3%`)** — `0` execution errors, `0` length finishes, `228,671` completion tokens generated in 51.6 min (`75.45 tok/s` weighted decode throughput)
  - **AIME2025**: **`19 / 25` (`76.0%`)**
  - **GPQA Diamond** (incl. 1 modified): **`18 / 25` (`72.0%`)**
  - **SuperGPQA**: **`21 / 25` (`84.0%`)**

## Build & Usage

Requires [`fitq-common`](https://github.com/akamotaco/gufo_win/tree/fitq-common) checked out as a sibling directory `../fitq-common` (or passed via `-DGUFO_FITQ_COMMON_DIR=<path>`). Pass this directory via `-DGUFO_EXTENSION_DIRS` when configuring Gufo:

```powershell
# Configure & build Gufo with this extension (Windows example)
cmake --preset windows-release -DGUFO_EXTENSION_DIRS="C:/path/to/qwen38-fitq-ext"
cmake --build --preset windows-release -j 8

# Autoregressive prompt
gufo.exe prompt -m path\to\Qwen3.8-Flash-Next-FITQ-3.90bpw -f prompt.txt

# Serve with native .fitq DFlash2 speculative decoding (zero GGUF conversion)
gufo.exe serve --model path\to\Qwen3.8-Flash-Next-FITQ-3.90bpw `
  --speculative dflash2 `
  --dflash-model path\to\Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake.fitq `
  --think off

# Optional: load-time QFNV Householder abliteration (0 runtime / VRAM overhead)
$env:GUFO_FITQ_ABLITERATE = "path\to\qfn-4.05bpw-abliterate.bin"

# Optional: load-time QFNL lm_head LoRA / HanziFix (0 runtime / VRAM overhead)
$env:GUFO_FITQ_LM_HEAD_LORA = "path\to\qfn-multilingual-fix.bin"
$env:GUFO_FITQ_LM_HEAD_LORA_STRENGTH = "0.5"
$env:GUFO_FITQ_LM_HEAD_LORA_LATIN_SCALE = "0.0"

# Optional per-stage GPU & loader profiler (stderr)
$env:GUFO_FITQ_PROFILE = "1"
gufo.exe bench -m path\to\Qwen3.8-Flash-Next-FITQ-3.90bpw -p 2048 -n 1
```

## Limitations

- Tested on Windows 11 (`gfx1151`, ROCm 10.1.0); Linux builds follow the same CMake/HIP path (`extension.cmake`) but have not yet been benchmarked on Linux by the maintainer.
- Target checkpoint `Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake` omits built-in MTP weights; use `--speculative dflash2` for speculative decoding.
- Model weights are subject to the upstream Qwen community license (`qwen-community-1.0`) and are not bundled here.

## License

MIT — see [LICENSE](LICENSE).
