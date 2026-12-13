# Gufo: The ***Open Source*** Strix Halo AI engine

<p align="center">
  <img src="assets/gufo-logo.jpg" alt="Gufo logo" width="180">
</p>


## gufo_win: upstream's Windows build with the Gemma 4 extension

This repository runs Gufo **natively on Windows 11** (no WSL) on AMD Strix Halo
(`gfx1151`). Upstream Gufo builds and serves on Windows itself since v0.24
([#775](https://github.com/gufo-org/gufo/pull/775), see [BUILD-WINDOWS.md](BUILD-WINDOWS.md)),
so `main` here is an upstream release plus what upstream does not carry:

| Layer | Source | What it brings |
| --- | --- | --- |
| Engine and Windows build | [gufo-org/gufo](https://github.com/gufo-org/gufo) `main` (v0.42.0+, incl. `#1802` `OpenEncoded` row reader) | Gufo itself, the `windows-release` preset and its Windows platform code; optional `GUFO_API_KEYS` HTTP auth |
| Gemma 4 engine | [franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension) 0.3.0 + `ExternalDense` hook: branch [`gemma4-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-ext) of this repository, built with `-DGUFO_EXTENSION_DIRS` | Gemma 4 26B-A4B / 31B with MTP, vision, tool calls, and native GPU FITQ dense hook |
| Gemma 4 FITQ engine | Unofficial Gufo port of [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq): branch [`gemma4-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-fitq-ext) of this repository, built alongside `gemma4-ext` | Native GPU **FITQ** loader/kernels for Gemma 4 26B-A4B (MoE) and 31B / MeroMero-v2-31B (Dense) on `gfx1151` wave32, plus optional `G4AB`/`G4LR` abliteration |
| Qwen3.8-Flash-Next FITQ engine | Unofficial Gufo port of [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq): branch [`qwen38-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/qwen38-fitq-ext) of this repository, built with `-DGUFO_EXTENSION_DIRS` | Native GPU **FITQ** loader/kernels for Qwen3.8-Flash-Next (routed MoE `v_wmma`/`v_dot4`, 128-shard streamed PLE n-gram table, DFlash2 drafting, optional `QFNV`/`QFNL` load-time baking) |
| DeepSeek V4.1 Flash engine | [franzmoca/ds41-gufo-extension](https://github.com/franzmoca/ds41-gufo-extension) 0.5.1 with a Windows port: branch [`ds41-ext`](https://github.com/akamotaco/gufo_win/tree/ds41-ext) of this repository, built with `-DGUFO_EXTENSION_DIRS` | DeepSeek V4.1 Flash 1017 with DSpark drafting, vision and tool calls; routed experts streamed from the SSD (see [DeepSeek V4.1 Flash on Windows](#deepseek-v41-flash-on-windows)) |
| Fork-only fixes | this repository | See below |

> **Attribution / Disclaimer:** This is a personal hobbyist fork that benefits from upstream open-source work. **Gufo** is created and maintained by [`gufo-org/gufo`](https://github.com/gufo-org/gufo), the **Gemma 4 / DeepSeek extensions** by [`franzmoca`](https://github.com/franzmoca), and **FITQ (Fewest-Instruction Trellis Quantization)** — the format specification, GPU quantizer, and evaluation suite — is created and owned entirely by **Morrowmake** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)). FITQ is **not** my creation; the `*-fitq-ext` / `fitq-common` branches here are strictly unofficial third-party `gfx1151` Gufo runtime ports built to consume `.fitq` checkpoints produced with `Morrowmake/fitq`.

Fork-only changes:

- **Cross-segment cache coalescing fix (upstream PR [#2000](https://github.com/gufo-org/gufo/pull/2000)).** `CommittedBackingPool` now isolates `ComponentCaptureBuffer::allocation` and `Payload::Owner()` per registered segment instead of sharing the pool/state identity across adjacent `VirtualAlloc` + `hipHostRegister` segments, eliminating `hipErrorInvalidValue` cache copy failures past ~24K tokens on Windows even with stock 128 MiB segments (59K / 113K multi-segment capture and restore verified with 0 errors).
- **Gemma 4 extension on Windows** (branch `gemma4-ext`: franzmoca's extension `main`
  plus these changes, MIT like the original):
  - `extension.json` lists `windows` among its platforms; without it the build skips
    the extension on Windows.
  - The cache's gather copies use a pointer only where it is also the device address.
    Windows maps registered host memory at a different device address, so a gather
    kernel given the host pointer fails the first cache capture with
    "unspecified launch failure".
  - A failed cache copy clears the HIP error and logs `[gemma4] event=cache_copy_failed`
    with both pointers' attributes. Before, the stale error failed the next decode
    (`candidates.hip.cpp ... invalid argument`) instead of costing only a cache miss.
  - The vision encoder uploads its padded MLP weights with a 1D copy from a host
    buffer. The 2D copy from the mapped GGUF failed inside the Windows driver
    ("Failed PAL memory allocation", 27 times at every load) while reporting
    success, so Gemma 4 described images that were not there.
- **Streamed experts stay in video memory on Windows** (`src/core/hip/expert_stream`). The
  expert cache sized itself to free host RAM and allocated managed memory, which on Windows
  is system RAM, so a streamed model filled the 32 GB the OS sees while ~100 GB of carve-out
  stayed unused. Where device pages are not host memory, the cache budget is now the device
  heap's free bytes, capped by the adapter's dedicated video memory (DXGI; HIP's heap and the
  DXGI local budget also count shared memory, which WDDM pages to system RAM), and its chunks
  come from `hipMalloc`. It also keeps 8 GiB of Windows commit free, since video memory counts
  against the commit limit there (see the DeepSeek note below). Linux is unchanged.
- The per-request image budget is 256 MiB instead of 20 MiB (agents resend every image).
- `tools\windows\gufo_monitor.py` (a read-only web monitor) and `tools\windows\tdr_delay.bat`
  (GPU timeout).
- Upstream's GitHub workflows are renamed to `.yml.bak`.

Until v0.30 this repository merged the Gemma engine from franzmoca's `feat/gemma`
branch and also served the AtomicChat Flash-Next mix (IQ4_XS/IQ4_NL/Q5_0 experts).
Both are kept in history; the AtomicChat formats were not carried to v0.30's
extension layout until branch `q5_k_m` (below) re-ported them in November 2026. The original Windows port (until October 27, 2026) is tag
`win-old-port-20261027`.

### DeepSeek V4.1 Flash on Windows

Branch [`ds41-ext`](https://github.com/akamotaco/gufo_win/tree/ds41-ext) is franzmoca's
DeepSeek V4.1 extension (0.5.1, Linux-only upstream) plus a Windows port, MIT like the original:

- Shard files are Gufo `PlatformFile`s, so the expert store and the weight uploader take
  them as they are. `runtime/ds41_platform.{h,cpp}` maps a build's shards back to back in
  one range: `mmap` with `MAP_FIXED` on POSIX, a `VirtualAlloc2` placeholder split and
  replaced by `MapViewOfFile3` views on Windows (looked up in kernelbase.dll at run time).
  Reads go through `ReadFileAt`; the instance lock is Gufo's `FileLock`; the CMA check is
  Linux-only.
- Compile flags go through `GUFO_CLANG_OPTION` (`/clang:` under clang-cl keeps `-O3` and
  `-ffast-math` for the device compile), the text target links `gufo_ext_core` (OpenSSL
  headers), and three clang-cl errors (`M_PI`, `isatty`, an int-to-size_t narrowing) are fixed.
- The expert budget and the wide-prefill check use `CacheAvailableBytes` (above).

Build Gufo with both extension directories, e.g.
`-DGUFO_EXTENSION_DIRS="C:/path/gemma4-ext;C:/path/ds41-ext"`. Files (about 221 GiB), from
`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` and `Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF`:
`IQ1_M` shards 1-5 (112.4 GiB), `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (103 GiB, read from
the SSD every token, so keep it on the NVMe drive) hard-linked as shard 6 of 6
(`mklink /H ...-IQ1_M-00006-of-00006.gguf DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`; a hard link
needs no Developer Mode), `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` and
`DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf`. Serve with:

```
gufo serve --port 8083 --sessions 1 llm --model ...-IQ1_M-00001-of-00006.gguf --context 262144 ^
  --cache-ram-bytes 2147483648 --mmproj mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf ^
  --speculative dspark --dspark-model DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf --stream-experts
```

Measured November 27-28, 2026 (96 GB carve-out, Balance 120 W): loads in 26-30 s; the dense
weights (5.3 GiB), drafter (4.6 GiB) and projector stay resident and the expert cache takes
72.4 GiB of video memory (96-99% of routed experts served from it; 64 GiB with the launcher's
cap since November 29, 98-99%); host RAM holds only the prompt cache. Images, tool calls (buffered and streamed) and Korean answers work. Prefill 616
(7.3K) to 884 (27K) tok/s; decode with DSpark 17-23 tok/s, without a drafter (`gufo bench
tg256`) 16.2-16.5 tok/s, like Linux's streamed builds (16.5-18.7 tok/s AR in the extension's
DECODE.md); the decode kernels run at Linux's rates (`ds41_gemv_bench`, 203-236 GB/s). With
thinking off (`reasoning_effort: none`) `IQ1_M` sometimes repeats the prompt or slips into
Chinese; keep thinking on. Prompts up to 245K tokens have been served (262K context); the
verbatim copy test has not been run yet.

> [!NOTE]
> **Fixed: crash when the Windows commit limit ran out** (November 28-29, 2026).
>
> *What happened.* On this machine every video-memory allocation is also charged to the Windows
> commit limit (RAM plus page file: 31.6 + 96 = 127.6 GB here), and the streamed expert cache
> filled the dedicated memory to within 2 GiB. With DeepSeek at 93.4 GB of video memory, 8.9 GB
> of host memory and a few GB of other programs, commit sat at 122.9-124.6 of 128.7 GB for
> minutes. After a 100K-token prefill released and re-grew the cache, the driver failed to
> submit and finalize command buffers (`PAL failed to submit CMD! result:-7`,
> `... finalize a command buffer! result: -28`, 34 lines), the expert stage failed and the
> server stopped with `event=device_lost` (exit 75). Windows logged no GPU timeout (TDR) and no
> page writes. The commit limit was growing (128.7 → 131.7 GB): the page file (96 GB initial,
> 160 GB maximum) only expands once commit reaches the limit, and the driver's allocations
> failed in that moment.
>
> *How it is avoided.* The expert cache now also keeps commit room. `platform::QueryCommitAvailable`
> reads the commit left before the limit at its current size (`GlobalMemoryStatusEx`; none on
> Linux), and `expert_stream::CacheAvailableBytes` keeps 8 GiB of it free, both when the cache is
> sized at load and each time it grows again after a long prefill. The launcher also caps the
> cache at 64 GiB (`--expert-cache-bytes`) as a fixed backstop. The page file is unchanged.
>
> *Checked.* A 137,652-token prompt plus 2K-31K requests: with the 64 GiB cap, commit never had
> less than 11.9 GB free; without the cap the cache stopped by itself at 68.7 GiB (72.4 before)
> and commit kept at least 9.4 GB free. No driver errors in either run; 98-99% of routed experts
> still came from the cache.

### AtomicChat on the current engine: branch `q5_k_m`

Branch `q5_k_m` (from `win/gemma` at v0.35.0 + 2; upstream `main` v0.35.0 + 46 merged November 22) carries the Flash-Next
`AD-4.85bpw-Q5_K_M` expert mix again on the current engine: 36 layers run
IQ4_XS gate/up with IQ4_NL down, 12 run Q5_K gate/up with Q5_0 down, and the
Q4_1 n-gram table works. IQ4_XS blocks are repacked during upload into
Q4_K-shaped 144-byte device blocks (eight folded F16 scales, Q4_K nibble
order), so gate/up rides the paired 128-row WMMA kernel; IQ4_NL down tiles run
on the wide kernel too. Every converted tensor (the repack, Q5_0 → Q5_1, BF16
widening) streams disk → VRAM through `Uploader::StreamTransform`: unbuffered
`ReadAt` into two pinned slots and asynchronous copies, so the mapped shard
pages are never touched and host staging does not scale with the tensor.
Measured on gfx1151: prefill 1,654 t/s at 12K and 1,615 t/s at 55K
(+5.5-7.9% over the pre-optimization build); decode p50 ~50 t/s, dominated by
draft acceptance rather than kernels. Rollback: tag `q5km-known-good-20261118`
plus `tool\q5km_rollback.ps1`. The frozen pre-v0.30 build that served this
model since November 5 (`gufo-atomicchat\`, tag `win-backup-20261105-pre030`)
is retired and deleted as of November 19, 2026.

What the branch changes, in commit order:
- `04082839`: reads the AtomicChat tensor formats (IQ4_XS, IQ4_NL, Q5_0 experts, Q4_1 n-gram table).
- `e79b8bb7`: serves the Q5_0 down experts, and logs any pending HIP error before prefill.
- `57a46923`: uploads Q5_0 experts as Q5_1 (same values: the Q5_1 minimum is set to -16 x the block scale), so the
  12 Q5_K/Q5_0 layers use the existing Q5_1 WMMA prefill.
- `1bc4738a`: runs IQ4_XS/IQ4_NL experts on the routed F16 WMMA prefill (the 144-byte repack above).
- `1f751fc9`: fuses IQ4_XS gate/up and SwiGLU in the decode and MTP verify kernels.
- `61748f51`, `e7fce80d`, `3cbe5112`: the load-time probe accepts these formats, and IQ4_XS gate/up
  and IQ4_NL down get a split tile map next to the wide one.
- The old fork's fix for the Q8_0 hc-inject weights (expanded to F32 at upload) is in upstream
  now (`HcInjectUpload::kExpandQ8_0`), so the branch does not carry it.

Accuracy, checked November 23 on `4c1be0bf`: the Flash-Next kernel tests built with
`BUILD_TESTING=ON` pass (`iq_experts_ops` 12/12 with relative error about 0.004 against an F64
reference; `routed_wmma_ops` and `moe_epilogue_ops` exit 0), and the 40-identifier verbatim
copy test has 0/40 misses at 411, 75,620 and 179,692 prompt tokens.

Efficiency (`gufo bench --speculative none`, no MTP): one token reads 5,871 MiB of weights
(73% of it dense Q8_0) and uses 6.67 G active parameters. Prefill is 1,239 / 1,763 / 1,840 /
1,784 tok/s at 512 / 2K / 8K / 32K, about 28-43% of the GPU's 59.4 TFLOPS FP16. Decode is
29.5 tok/s, which reads 182 GB/s, 71% of the 256 GB/s memory bus. The server measures about
10% lower prefill than the bench: about 4% is the MTP draft head, 3-4% is prompt content
(the bench prompt is synthetic), and 1-3% is the server itself.

> [!NOTE]
> **Open item: `NMSE -nan` in a Q8_0 test line.** `qwen38_flash_next_routed_wmma_ops_test`
> exits 0, but its line `Q8_0 routed n=3000 used=1 E=64 m=2560 k=640` prints `MMQ NMSE -nan`
> while the worst-error columns are finite. All other formats print NMSE about 1.4e-05. The
> reference is finite, so the integer MMQ output (`qfn_mmq_q8_0_moe_raw`) likely has a NaN in
> some rows, and `std::max` hides it from the worst-error columns. The test case comes from
> upstream, and AtomicChat has no Q8_0 experts, so this does not affect this model. Not yet
> checked: whether it happens before the November 22 merge or on Linux, which rows are NaN,
> whether it depends on n or on k = 640 (not a multiple of 256), whether it goes away when the
> test's int8 codes exclude -128 (real quantizers do not emit -128), and whether any
> production path calls this kernel.

> [!WARNING]
> **Windows: raise the GPU timeout (TDR) before long runs.** Windows resets the GPU
> when submitted work takes longer than 2 seconds (`TdrDelay`). Under long prefills
> and agent sessions this shows up as `503 GPU context lost; restart required`
> (`device_lost`) and a "hardware problem" `LiveKernelEvent 141` in Windows, which is a
> timeout, not a hardware fault. Run `tools\windows\tdr_delay.bat set` (30 s, asks for
> administrator rights, then reboot; `restore` puts the old values back).
> Details: [docs/WINDOWS-TDR.md](docs/WINDOWS-TDR.md).

### Measured on Windows

One Strix Halo machine (Windows 11, 96 GB GPU carve-out), this build with TheRock
10.0.0, November 5, 2026. Server-reported rates, MTP with each model's drafter,
prompt cache defeated, one server at a time. A 40-identifier verbatim copy test
passed with no misses at temperature 0 and 0.7, at about 400 and 75K prompt tokens.
Gemma 4 26B greedy outputs on 8 fixed prompts match the earlier `feat/gemma` build
token for token.

Re-checked on v0.31.0 (November 6, 2026): Gemma 4 26B and 31B greedy outputs still
match `feat/gemma` on all 8 prompts, the copy test passes at 75K tokens on both,
tool calls (buffered and streamed), a 6-turn agent chat and image reading (shapes,
colors and text of a test image) work, and Gemma 4 26B
speeds are within 4% of the table below.

Re-checked on upstream `main` of November 7 (November 8): the same checks pass on
Gemma 4 26B and 31B (8/8 identical, copy test, tool calls, agent chat, images), and
Qwen3.8-Flash-Next Orca Q4Mix (1 session) passes the copy test, tool calls, agent chat
and images at 1,554-1,595 tok/s prefill and 38.4-41.7 tok/s decode with the fork's
then serial shared expert (upstream #1048 had made Windows decode 13-15% slower; since
#1107 upstream measures both layouts at load and keeps the faster one, so the fork
no longer carries that change).

Re-checked on v0.34.0 + 5 (November 12): extension API 0.3 requires a scheduling
profile, which the `gemma4-ext` branch declares. Gemma 4 26B: 8/8 identical, copy test
at 439 and 75,648 tokens, tool calls, agent chat and images pass; prefill/decode
3,183/55.2 tok/s at 2K, 2,809/52.9 at 31K, 1,400/39.8 at 160K. Flash-Next was not
re-measured on this version.

Re-checked on upstream `main` of November 13 (#1209 MTP Q4_K draft head, #1186/#1204
XRT NPU runtime): Gemma 4 26B and Qwen3.8-Flash-Next Orca Q4Mix load and pass tool
calls, images and the copy test; `gufo diagnose` finds the NPU through the driver's
XRT. Speeds were not re-measured.

Re-checked on v0.35.0 + 2 (November 17; #1215 fixes clang-cl dropping the fast-math and
unrolling flags of the Flash-Next kernels on Windows): Gemma 4 26B 8/8 identical, tool
calls, images and copy test pass. Qwen3.8-Flash-Next Orca Q4Mix, 1 x 262,144: prefill
1,651 (2.1K), 1,693 (8.5K), 1,700 (31.8K), 1,611 (160K) tok/s; decode 39.0-54.9 tok/s
with MTP (41.0 short); tool calls, images and copy test pass.

Re-checked on v0.35.0 + 46 (November 22-23; #1321 Flash-Next wave32 MoE and Q8_0 WMMA decode,
#1265 14K-row lone prefill passes) with Gemma 4 extension 0.2.1, on branch `q5_k_m`:
- Gemma 4 26B: 8/8 identical, tool calls, images, copy test at 439 and 75,648 tokens pass.
  Prefill 2,824-2,976 (2.1K), 3,047-3,159 (8.5K), 2,610-2,647 (31.8K), 1,378-1,385 (160K)
  tok/s, 5-10% below November 12 up to 31K, likely because extension 0.2 now ends each
  prefill step at the engine's chunk so the host can schedule between chunks (not bisected).
- Orca Q4Mix, 1 x 262,144: same draft acceptance as November 17 (identical outputs); prefill
  1,618-1,629 / 1,652-1,657 / 1,674-1,680 / 1,590-1,594 tok/s (2.1K / 8.5K / 31.8K / 160K),
  decode 38.5-55.3 tok/s, i.e. within about 2% of November 17: no visible gain on this setup.
- AtomicChat Q5_K_M, 1 x 262,144: prefill 1,600-1,607 / 1,636-1,649 / 1,652-1,666 /
  1,568-1,576 tok/s, decode 39.9-58.3 tok/s; tool calls, images and copy test pass.

Re-checked on v0.36.0 + 18 (November 24; #1366 HTTP server on tokio/hyper, #1364/#1372
Flash-Next stages and weight sources, #1318 MoE weight streaming) with Gemma 4 extension 0.2.2,
which now carries this fork's Windows fixes (franzmoca/gemma4-gufo-extension#9). Branch
`q5_k_m` had one conflict, in `qwen38_flash_next/kernels/rocm/device_model.cpp`: the AtomicChat
upload helpers stay, and anything they do not convert goes through upstream's `Projection()`.
Same power setting as before (Balance, 120 W):
- Gemma 4 26B: 8/8 identical, tool calls, images, copy test at 439 and 75,648 tokens pass.
  Prefill 2,996 / 3,187 / 2,620 / 1,312 tok/s (2.1K / 8.5K / 31.8K / 160K), decode 50-53
  (37.8 at 160K).
- Orca Q4Mix and AtomicChat Q5_K_M: same draft acceptance as November 22-23 (identical outputs);
  tool calls, images and copy test at 411 and 75,620 tokens pass.
- Speed: measured after the tests above, the server and `gufo bench` showed 3-7% lower
  Flash-Next prefill than November 22-23. Interleaved runs with a 60 s idle before each found
  no such regression: on Orca Q4Mix (`--speculative none`, two rounds) upstream before and
  after the merge gives pp2048 1,754 / 1,755, pp8192 1,738-1,831 / 1,803-1,811 and tg128
  29.1-29.4 / 29.1-29.2 tok/s, and this branch before and after the merge 1,759 / 1,726-1,733,
  1,806-1,829 / 1,789-1,820 and 29.1-29.4 / 29.2-29.4. The earlier gap came from heat and run
  order: one build measured 1,621 to 1,754 tok/s at pp2048 depending on what ran before it.

Re-checked on v0.37.0 + 5 (November 26; chat requests, responses, tool-call parsing and PNG
encoding moved to Rust, #1397 one-row Q4_K draft head rounding) with Gemma 4 extension 0.2.2.
The merge conflicted once more in `device_model.cpp` only (allocation error messages, #1396);
the 256 MiB request image budget still applies, since chat request decoding reads images
through the same `ImageReadBudget`:
- Gemma 4 26B: 8/8 identical, tool calls (buffered and streamed), images, copy test at 439 and
  75,648 tokens pass.
- Orca Q4Mix: 8/8 chat outputs identical to v0.36.0 + 18, same draft acceptance; tool calls,
  images and copy test at 411 and 75,620 tokens pass. Prefill 1,624 / 1,654 / 1,673 / 1,591 tok/s
  (2.1K / 8.5K / 31.8K / 160K) measured right after load, decode 38-54.
- AtomicChat Q5_K_M: same draft acceptance as November 23; tool calls, images and copy test
  pass. Prefill 1,561 / 1,606 / 1,651 / 1,566 tok/s, decode 39-57.

| Model | Sessions x context | Prompt | Prefill (tok/s) | Decode, MTP (tok/s) |
| --- | --- | --- | ---: | ---: |
| Gemma 4 26B-A4B Q8_0 (MeroMero) | 1 x 262,144 | short, 512 generated | | 53.5 |
| | | 2.1K | 3,189 | 56.9 |
| | | 8.5K | 3,287 | 52.9 |
| | | 31.8K | 2,755 | 51.9 |
| | | 160K | 1,356 | 35.3 |
| Qwen3.8-Flash-Next Orca Q4Mix + vision | 2 x 262,144 | short, 512 generated | | 34.4 |
| | | 2.1K | 1,300 | 38.7 |
| | | 8.5K | 1,601 | 36.6 |
| | | 31.8K | 1,630 | 37.7 |
| | | 160K | 1,546 | 46.6 |

- Decode with MTP varies with the draft acceptance (48–70% here).
- Flash-Next MTP uses Unsloth's `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`; Gufo
  rejects the `shared-Q4_K_M` drafter and the F16 vision projector (use `mmproj-BF16.gguf`).

### FITQ Benchmarks on Windows (AMD Strix Halo / `gfx1151`)

Measured December 2026 on the same machine (**Windows 11, AMD Ryzen AI Max+ 395 / `gfx1151`, 96 GiB VRAM carve-out, TheRock ROCm `10.1.0`**) with the standalone [`qwen38-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/qwen38-fitq-ext) and [`gemma4-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-fitq-ext) extensions.

#### Qwen3.8-Flash-Next FITQ 3.90 bpw (`qwen38-fitq-ext`)

Checkpoint: [`Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake) (`52.8 GiB` native FITQ `t3`–`t6` routed experts on GPU + `48.3 GiB` 128-shard `int8row` PLE n-gram table streamed from SSD) with converted `DFlash2-Q4_K_M` drafter (`334.9 MiB`) and BF16 vision projector.

| Metric | AR | AR + DFlash2 (`Q4_K_M`) |
| --- | ---: | ---: |
| Model cold load time | `37.4 s` | `37.9 s` |
| Dedicated VRAM (weights only / 262K ctx + DFlash2 + vision) | `60.6 GiB` | **`74.6 GiB`** |
| `pp512` (`gufo bench -r 3`) | **`1,366.9 tok/s`** | `1,349.8 tok/s` |
| `pp2048` (`gufo bench -r 3`) | **`1,752.8 tok/s`** | `1,749.0 tok/s` |
| `pp4096` (`gufo bench -r 3`) | **`1,803.6 tok/s`** | `1,794.3 tok/s` |
| `tg128` / `tg256` (`gufo bench -r 3`) | `30.6 tok/s` | **`156.0 tok/s`** |
| Real-world 75-case HTTP decode (`gufo eval --greedy`, 228,671 tokens) | — | **`75.45 tok/s`** (`71.1%` acc, `4.27` tok/round) |
| Official `gufo eval --greedy` (75 Antirez DS4 cases, `--think off`, `-c 32768`) | — | **`58 / 75` (`77.3%`)** (AIME2025 `19/25`, GPQA `18/25`, SuperGPQA `21/25`) |

- Supports zero-runtime-overhead load-time `QFNV` Householder abliteration (`GUFO_FITQ_ABLITERATE`) and `QFNL` `lm_head` low-rank HanziFix (`GUFO_FITQ_LM_HEAD_LORA`). Full kernel details in [`qwen38-fitq-ext/README.md`](https://github.com/akamotaco/gufo_win/blob/qwen38-fitq-ext/README.md).

#### Gemma 4 26B-A4B & 31B FITQ (`gemma4-fitq-ext`)

Server benchmarks at **1 × 262,144 context**, BF16 vision projector, `cache-ram 2 GiB`, `temperature = 0`, optional Q8_0 MTP drafter:

| Model / Configuration | Load | Dedicated VRAM (262K ctx) | Prefill (`2.5K` / `10.5K`) | Decode (short / `2.5K` / `10.5K`) |
| --- | ---: | ---: | ---: | ---: |
| [`Gemma 4 26B-A4B FITQ 4.0 bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw) (AR) | `10.9 s` | **`23.53 GiB`** | **`3,239`** / `3,113 tok/s` | `46.1` / `44.5` / `43.7 tok/s` |
| [`Gemma 4 26B-A4B FITQ 4.0 bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw) (+ MTP) | `11.2 s` | **`24.01 GiB`** | `3,148` / `3,072 tok/s` | **`111.0`** / **`86.1`** / **`76.4 tok/s`** (`55–68%` acc) |
| [`Gemma 4 26B-A4B FITQ 5.0 bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-5.0bpw) (AR) | `12.3 s` | **`26.20 GiB`** | `3,159` / `3,071 tok/s` | `45.2` / `43.3` / `42.4 tok/s` |
| [`Gemma 4 26B-A4B FITQ 5.0 bpw`](https://huggingface.co/akamotaco/gemma-4-26B-A4B-it-FITQ-5.0bpw) (+ MTP) | `10.8 s` | **`26.68 GiB`** | `3,145` / `3,041 tok/s` | **`98.8`** / **`86.2`** / **`78.1 tok/s`** (`55–67%` acc) |
| [`Gemma 4 31B-it FITQ 5.0 bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) (AR) | `10.1 s` | **`39.48 GiB`** | `434` / `449 tok/s` | `9.24` / `8.88` / `8.70 tok/s` |
| [`Gemma 4 31B-it FITQ 5.0 bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) (+ MTP) | `10.7 s` | **`40.18 GiB`** | `458` / `444 tok/s` | **`26.70`** / **`27.75`** / **`30.18 tok/s`** (`46.6%` acc) |
| [`Gemma 4 31B-it FITQ 5.0 bpw`](https://huggingface.co/akamotaco/gemma-4-31B-it-FITQ-5.0bpw) (+ G4LR + MTP) | `10.7 s` | **`40.13 GiB`** | `453` / `440 tok/s` | `25.61` / `24.74` / `25.60 tok/s` (`41.0%` acc) |
| [`G4-MeroMero-v2-31B FITQ 5.0 bpw`](https://huggingface.co/akamotaco/G4-MeroMero-v2-31B-FITQ-5.0bpw) (AR) | `10.7 s` | **`39.48 GiB`** | **`463`** / **`456 tok/s`** | `9.39` / `9.04` / `8.81 tok/s` |
| [`G4-MeroMero-v2-31B FITQ 5.0 bpw`](https://huggingface.co/akamotaco/G4-MeroMero-v2-31B-FITQ-5.0bpw) (+ MTP) | `11.3 s` | **`40.10 GiB`** | `450` / `448 tok/s` | **`30.22`** / **`24.15`** / **`25.09 tok/s`** (`42.1%` acc) |

- 31B Dense native GPU kernels reach **200–233 GB/s** cold-cache DRAM bandwidth on decode/verify (91% of Strix Halo's 256 GB/s LPDDR5X bus) and **34–39 TOPS** on two-pass INT8 WMMA prefill (`176–188 VGPRs`, `0 B` scratch spill, 8 waves/SIMD). Full details and `fitq eval` quality tables in [`gemma4-fitq-ext/README.md`](https://github.com/akamotaco/gufo_win/blob/gemma4-fitq-ext/README.md).

### Memory setup on a 128 GB machine

- **GPU timeout (TDR): 30 s** with `tools\windows\tdr_delay.bat set`, then reboot.
- **GPU carve-out (Variable Graphics Memory): 96 GB, no more.** Windows then sees about
  32 GB of RAM, and its shared-GPU-memory limit is half of that, ~16 GB.
- **Stay inside the carve-out.** Past it the display driver moves buffers into system
  memory and Windows writes to the page file. Flash-Next UD-Q4_K_XL fits 1 session x
  262K + MTP + vision (~91 GB); the Orca Q4Mix file fits 2 sessions x 262K
  (95.5 GB at idle). Check what other programs hold before loading.
- **Keep a large page file** (96 GB initial, 160 GB maximum here): Windows charges GPU
  allocations to the commit limit. It is reserved, not written.
- **Pass `--cache-ram-bytes`** (4 GiB for Flash-Next, 2 GiB per Gemma server); the
  automatic budget pins half of the free RAM.
- An `mmproj-BF16.gguf` beside the model (or in its parent folder) is loaded
  automatically. Keep it in a subfolder and pass `--mmproj` to choose vision.

### Build on Windows

Follow [BUILD-WINDOWS.md](BUILD-WINDOWS.md) with **TheRock 10.0.0**. Built the same
way, TheRock 10.2 produced correct output but decoded about 30x slower here
(Gemma 4 26B: 15 tok/s prefill, 2 tok/s decode), as upstream warns. Two things
this machine also needed:

- **Rust 1.88** (upstream's PNG decoder, #913): rustup reads `rust-toolchain.toml`; a
  rustup install with `RUSTUP_HOME`/`CARGO_HOME` in a tools folder works without
  changing the system PATH.
- **XRT Windows SDK 2.21** (#1186/#1204, BUILD-WINDOWS.md step 1): unpacked anywhere
  and passed as `-DXRT_DIR=<dir>/xrt_sdk/xrt/share/cmake/XRT` instead of `C:\xrt`
  works. At run time Gufo uses the NPU driver's XRT.
- **CMake 4.3 or newer** (4.4.4 here): Visual Studio's CMake 3.31 fails to detect
  the HIP compiler through `clang-cl` ("MSVC compiler version not detected properly").
- **On a non-UTF-8 code page (Korean cp949 here)** vcpkg cannot extract the pkgconf
  and flac sources, whose tests contain emoji paths (`Invalid empty pathname`).
  Extracting those archives with Python instead works.

To build with Gemma 4, check out the `gemma4-ext` branch beside this checkout and
point CMake at it (a forward-slash absolute path):

```powershell
git clone -b main https://github.com/akamotaco/gufo_win gufo
git clone -b gemma4-ext https://github.com/akamotaco/gufo_win gemma4-ext
cd gufo
cmake --preset windows-release -DGUFO_EXTENSION_DIRS=C:/path/to/gemma4-ext
cmake --build --preset windows-release
build\windows-release\gufo.exe --version   # lists "gemma4 ... (../gemma4-ext)"
```

Use this repository's `gemma4-ext` branch: upstream Gufo is on extension API 0.3
(#1175), and that branch adds the scheduling profile 0.3 requires. Without `-DGUFO_EXTENSION_DIRS` the build serves upstream's models only.

After building, copy TheRock's `.kpack` folder to `build\.kpack`: rocBLAS loads its
kernels from `..\.kpack` beside its DLL, and the preset does not stage it.

Serve a model with a fixed prompt-cache budget:

```powershell
build\windows-release\gufo.exe serve --host 127.0.0.1 --port 8093 llm `
  --model G4-26B-A4B-Q8_0.gguf --speculative mtp --mtp-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf `
  --context 65536 --cache-ram-bytes 2147483648
```

To watch the servers, `python tools\windows\gufo_monitor.py --servers 8093 --logs <log folder>`
serves a page on http://127.0.0.1:8090: each session's phase (prefill progress or
decode rate), the last requests with cache misses marked, GPU use, GPU and system
memory, and page-file writes. It only reads, and shows a red banner while the
Windows GPU timeout is still 2 s.

![gufo monitor with Qwen3.8-Flash-Next on port 8080](assets/windows-monitor.png)


### Troubleshooting

- **`413 payload_too_large` after reading a few images.** Request bodies are capped
  at 8 MiB by default, and agents such as pi resend every image of the conversation
  with each turn. Start the server with `--max-request-bytes 134217728` (128 MiB).
- **`503 device_lost` / "GPU context lost; restart required".** The Windows GPU timeout
  (TDR, 2 s by default) reset the driver during a long kernel. Raise it to 30 s and
  reboot: [docs/WINDOWS-TDR.md](docs/WINDOWS-TDR.md).
- **`logit distribution contains no finite values` followed by `routed F16 gate/up
  GEMM failed`.** Seen on a Beelink GTR9 Pro with BIOS GTRPR05 (AGESA 1.0.0.0c) right
  after RAM prompt-cache restores, once while another PyTorch ROCm program used the
  GPU. Upstream [#599](https://github.com/gufo-org/gufo/issues/599) reports the same
  pair on the same board and BIOS, fixed by the GTRPRPI1001C (AGESA 1.0.0.1c) update.
  Restarting the server clears it.

---

## Upstream Gufo README

<p align="center">
  <a href="https://github.com/gufo-org/gufo/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/gufo-org/gufo?label=release&amp;logo=github&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="https://gufo.blog/docs"><img alt="Documentation" src="https://img.shields.io/badge/docs-gufo.blog-2f5d3a?logo=readthedocs&amp;logoColor=white&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="docs/extension-api.md#versions"><img alt="Extension API series" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fgufo-org%2Fgufo%2Fmain%2Finclude%2Fgufo%2Fext%2Fapi-series.json&amp;query=%24.minor&amp;prefix=0.&amp;label=extension%20API&amp;logo=cplusplus&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/github/license/gufo-org/gufo?logo=opensourceinitiative&amp;logoColor=white&amp;style=flat&amp;labelColor=141714&amp;color=2f5d3a"></a>
</p>

<p align="center">
  <a href="https://gufo.blog/blog"><img alt="Blog" src="https://img.shields.io/badge/blog-gufo.blog-2f5d3a?logo=rss&amp;logoColor=white&amp;style=flat&amp;labelColor=141714"></a>
  <a href="https://huggingface.co/gufo-org"><img alt="Hugging Face" src="https://img.shields.io/badge/hugging%20face-gufo--org-2f5d3a?logo=huggingface&amp;style=flat&amp;labelColor=141714"></a>
  <a href="https://x.com/gufoengine"><img alt="Follow on X" src="https://img.shields.io/badge/follow-%40gufoengine-2f5d3a?logo=x&amp;logoColor=white&amp;style=flat&amp;labelColor=141714"></a>
</p>

Gufo is an open-source inference engine for one machine: AMD Strix Halo, the
Ryzen AI MAX+ 395 with its Radeon 8060S (`gfx1151`) and up to 128 GiB of
unified memory. It serves text, embedding, speech, image and video models over
OpenAI-compatible APIs, from a single binary with kernels tuned for that chip.
It runs on Linux, where releases are built and tested, and natively on
Windows.

Gufo supports one model per use case, the best that fits, and checks each one
against the original before optimizing it. Its cache is built for coding agents
that resend long conversations, and extensions let you bring your own model.

## Models

| Model | What it does | Weights license |
| --- | --- | --- |
| [Qwen3.8 Flash-Next](docs/models/qwen3.8-flash-next.md) | Text and images | [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) |
| [Qwen3.8 27B](docs/models/qwen3.8-27b.md) | Text and images | Apache 2.0 |
| [Qwen4 35B-A3B](docs/models/qwen4-35b-a3b.md) | Text and images | Apache 2.0 |
| [DeepSeek V4.1 Flash](docs/models/deepseek-v4.1-flash.md) | Text and images, experts streamed from SSD | MIT |
| [Inkling 2 Mini](docs/models/inkling-2-mini.md) | Text and images | Apache 2.0 |
| [EmbeddingGemma 2](docs/models/embeddinggemma-2.md) | Embeddings for text, images, audio and video | Apache 2.0 |
| [Qwen3-Reranker 0.6B](docs/models/qwen3-reranker-0.6b.md) | Reranking search results | Apache 2.0 |
| [Qwen3-ASR 1.7B](docs/models/qwen3-asr.md) | Speech to text | Apache 2.0 |
| [Qwen3-TTS 1.7B](docs/models/qwen3-tts.md) | Text to speech and voice cloning | Apache 2.0 |
| [Qwen-Image-2.1](docs/models/qwen-image-2.1.md) | Image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), non-commercial |
| [Qwen-Image-2.1-Turbo](docs/models/qwen-image-2.1.md#qwen-image-21-turbo) | Eight-step image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE), non-commercial |
| [MiniMax H3](docs/models/minimax-h3.md) | Video with sound | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| [Loom packages](docs/models/loom.md) | Every [loom-fun](https://huggingface.co/loom-fun) text package on AMD Loom kernels | Each model's own |

Each model page lists the files to download, the modes and the measured speed.
Gufo's own code is MIT; the weights keep their publishers' terms.

Extensions add more models without changing Gufo. With `gufo` set up as in the
[quickstart](#quickstart), install a reviewed one from the
[extension registry](https://github.com/gufo-org/gufo-extension):

```sh
gufo extension install lfm3
```

[Extensions](docs/extensions.md) explains what that runs and how to trust it;
the [catalogue](https://gufo.blog/extensions) lists the official and community
extensions.

## Quickstart

Download Qwen3.8 Flash-Next and its DFlash2 draft model:

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision d96201194f103c906994f283f504209dc8d2a10c \
  --include "UD-Q4_K_XL/*" \
  --local-dir models/flash-next
hf download incoai/Qwen3.8-Flash-Next-DFlash2-GGUF \
  --revision 4f5a39be8f0a9e9a573ac9824251830a8f4096d9 \
  --include "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf" \
  --local-dir models/flash-next
```

Define `gufo` to run in the container, with the GPU and the models folder:

```sh
gufo() {
  podman run --rm -it --network host \
    --userns=keep-id:uid=1000,gid=1000 --group-add keep-groups \
    --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
    --ulimit memlock=-1 \
    -v ./models:/models:ro \
    -v gufo-extensions:/home/gufo/.local/share/gufo/extensions \
    ghcr.io/gufo-org/toolboxes/gufo-runtime:latest gufo "$@"
}
```

Serve the model, then ask it something from another terminal:

```sh
gufo serve llm --served-model-name flash-next \
  --model /models/flash-next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative dflash2 --dflash-model /models/flash-next/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf

curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Say something"}]}'
```

Any OpenAI client works with the base URL `http://localhost:8080/v1`: Open
WebUI, the OpenAI SDKs, Codex and other agents. If the GPU isn't found, see
[troubleshooting](docs/troubleshooting.md#the-gpu-isnt-found). For the Debian
or Arch Linux package, Nix, a source build or Windows, see
[install](docs/install.md).

## Documentation

The documentation is on [gufo.blog/docs](https://gufo.blog/docs), one version
per release, and in [`docs/`](docs/README.md) for the development version.

- **Get started:** [install](docs/install.md), [models](docs/models/README.md),
  [command line](docs/cli.md), [server API](docs/server.md).
- **Run it well:** [cache](docs/cache.md),
  [troubleshooting](docs/troubleshooting.md), [benchmarks](docs/benchmarks.md),
  [versions](docs/versions.md).
- **Extend it:** [extensions](docs/extensions.md),
  [writing an extension](docs/writing-extensions.md),
  [extension API](docs/extension-api.md).

The [changelog](CHANGELOG.md) and [releases](https://github.com/gufo-org/gufo/releases)
list what changed.

## Principles

- **One machine.** Every kernel is tuned for Strix Halo with 128 GiB. Smaller
  memory configurations work for the models that fit.
- **The best model per use case.** Fewer models means less code to maintain and
  more time to optimize and test each one. Each model keeps its own kernels, so
  a change to one can't break another.
- **Quality before speed.** Every model has a quality report that compares it
  with an independent reference; an optimization that changes the output isn't
  one.
- **Real workloads.** Concurrent requests, cancellation and long conversations
  are first-class, not afterthoughts.
- **Small production footprint.** Few runtime dependencies; development and
  reference tools stay out of the package.

## Contributing

Contributions are welcome: Gufo needs the Strix Halo community to keep
improving. [CONTRIBUTING.md](CONTRIBUTING.md) explains what belongs in Gufo
and what belongs in an extension. To add a model without changing Gufo,
[write an extension](docs/writing-extensions.md).

Community projects built on Gufo include
[Gufo RDMA for Dual Strix Halo](https://github.com/neuhaus/gufo), which runs
models across two machines and isn't merged yet.

## License

Gufo's original code is [MIT licensed](LICENSE). Its design builds on other
open-source engines, listed in [reference projects](docs/reference-projects.md). Adapted code and dependencies
keep their own notices in [NOTICE](NOTICE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`, installed
under `share/licenses/gufo`. Model weights aren't bundled and keep their
publishers' terms.
