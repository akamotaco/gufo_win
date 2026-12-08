# qwen38-fitq-ext

Standalone [Gufo](https://github.com/gufo-org/gufo) model extension adding native **FITQ (Fewest-Instruction Trellis Quantization)** support for **Qwen3.8-Flash-Next** (`qwen4_exp`) on AMD RDNA3 (`gfx1151` / Strix Halo) wave32 ROCm.

## Architecture

- **FITQ container & spec (`fitq/format.hpp`, `fitq/container.{hpp,cpp}`, `fitq/reference.{hpp,cpp}`)**:
  - Zero-DOM streaming JSON header parser (~25 ms for 75,645 tensors / 38.7 MB header) with SHA-256 signature & payload verification.
  - All 7 FITQ trellis code types (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`), §6.2–§6.3 lookup-free arithmetic decoders, and §7 Hadamard rotations.
- **Weight binding & streaming (`flash_next/bind.{hpp,cpp}`, `flash_next/weight_source.{hpp,cpp}`)**:
  - Routed MoE experts (`52.8 GiB`, mixed `t3`–`t6`) stay natively packed in FITQ format on GPU.
  - Sharded 128-part `int8row` PLE n-gram table (`48.3 GiB`) streams on demand through Gufo's `NgramTable::OpenCustom` row cache.
  - Dense `plain8` projections (`3.95 GiB`) and `int8row` `embed_tokens` (`0.59 GiB`) unrotate & quantize in parallel to `Q8_0` during load, reusing Gufo's fused dense/attention/GDN/HIP-graph kernels and enabling built-in **DFlash2** speculative decoding (`--speculative dflash2`).
- **ROCm/HIP wave32 kernels (`fitq/rocm/fitq.{hpp,hip.cpp}`, `flash_next/stages.{hpp,cpp}`)**:
  - Coalesced 1-load-per-word half-wave `__shfl` tile loading across all 7 code types.
  - Decode (`FitqMoeGateUpSwiGluDecodeKernel` 4-way K-split, `FitqMoeDownDecodeKernel` 2-way K-split) via `v_dot4_i32_i8` (`__builtin_amdgcn_sudot4`) + DPP register `Wht128`.
  - Prefill (`BN = 64`, `BK = 8`) via RDNA3 matrix-core **`v_wmma_i32_16x16x16_iu8_w32`** with 3-VGPR 1-tile software pipelining, zero register spills, zero-LDS register-only `rot_in = 128` quantization, and early `SharedExpert` side-stream overlap.
  - Full `Stages::Linear` / `Stages::LinearGroup` support for `MoeBatch` (multi-session serving & 64-token DFlash2 lookup verification).

## Build & Usage

Pass this directory via `-DGUFO_EXTENSION_DIRS` when configuring Gufo (already wired into `tool/gufo_update.ps1`).

```powershell
# Autoregressive
gufo.exe prompt -m path\to\Qwen3.8-Flash-Next-FITQ-3.90bpw -f prompt.txt

# With DFlash2 speculative decoding
gufo.exe prompt -m path\to\Qwen3.8-Flash-Next-FITQ-3.90bpw `
  --speculative dflash2 `
  --dflash-model path\to\Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf `
  -f prompt.txt

# Optional per-stage GPU profiler (stderr)
$env:GUFO_FITQ_PROFILE = "1"
gufo.exe bench -m path\to\Qwen3.8-Flash-Next-FITQ-3.90bpw -p 2048 -n 1
```

## Measured Performance (`gfx1151` Strix Halo, `Qwen3.8-Flash-Next-FITQ-3.90bpw`)

| Metric | AR | AR + DFlash2 (`Q4_K_M`) |
| --- | ---: | ---: |
| VRAM (loaded) | **60.6 GiB** | **61.5 GiB** |
| `pp512` (`gufo bench`) | **1,151.8 tok/s** | — |
| `pp2048` (`gufo bench`) | **1,581.9 tok/s** | — |
| `pp4096` (`gufo bench`) | **1,623.9 tok/s** | — |
| `tg128` / `tg256` (`gufo bench`) | **30.6 tok/s** | **151.0 tok/s** |
| Korean 1921-tok prompt + DFlash2 | — | **1,385.6 pp / 51.3 tg tok/s** |
