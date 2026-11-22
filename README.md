# ROCmKernels

[![License](https://img.shields.io/github/license/SecondNewtonLaw/ROCmKernels)](LICENSE)

### Background Knowledge

The project started on the RX 6700. That card is Navi 22, gfx1031, and ROCm does not officially support it on Windows. Getting it to work means a pip ROCm build with the gfx1031 device libraries and a matching PyTorch build. That setup runs, but every kernel experiment ends up tangled in Python packaging, JIT wrappers and torch's extension build.

This repository exists to get that out of the way. Kernels are written in plain HIP, compiled by the Clang that ships with ROCm, and checked by a C++ test binary.

The second target is the RX 9060 XT 16 GB: Navi 44, gfx1200, RDNA4. The build detects the installed card with `amdgpu-arch` and compiles for it; `ROCMKERNELS_GPU_TARGET` overrides the choice. RDNA4 adds wave32 WMMA, so the fp16 linear family has a matrix-instruction variant (`LinearWmma`) next to the `v_dot2` one, and `Arch.hpp` reports the running device's family to host code.

### State of Development

The kernels from the embedding training project are imported: SwiGLU, residual add plus LayerNorm, rotary, cross entropy, embedding-gradient conversion, Muon and two attention widths. Each family has a Catch2 reference test and benchmark cases.

The test binary is a normal executable. The build copies the HIP runtime DLLs from the selected ROCm next to it, so it starts without a prepared `PATH`, even when a different HIP SDK is installed.

### Why there is no CMake HIP language

CMake's HIP language support wants the `hip-lang` CMake package. The ROCm builds that drive this card do not ship it, and without it CMake silently borrows an unrelated HIP SDK for includes and libraries.

Instead, `.hip` files are marked as C++ and compiled with `clang++ -x hip --offload-arch=<target>`, pointing at the device libraries of the selected ROCm. Host code and kernels use one compiler, one runtime and one ABI. The target comes from `ROCMKERNELS_GPU_TARGET` (auto-detected when unset), and a gfx12 target also defines `ROCMKERNELS_ARCH_RDNA4` for the host side.

The HIP translation units are compiled with `-D_HAS_CXX23=0`. MSVC 14.50 makes the C++23 `<cmath>` predicates `constexpr`, which Clang's HIP front-end then treats as host+device and refuses to overload with its own device versions. The kernels use no C++23 library types, so the C++20 library surface avoids the collision.

### Kernels

| Family | Source | Contents |
| --- | --- | --- |
| Elementwise | `Elementwise/Vector.hip`, `Copy.hip` | `VectorAdd` and `Copy` for float, plus double `VectorAdd` |
| Activation | `Activation/SwiGLU.hip` | Fused SiLU gate, forward and backward |
| Norm | `Norm/AddNorm.hip` | Residual add and 384-wide LayerNorm, with fused backward |
| Positional | `Positional/Rotary.hip` | 32-wide rotary embedding, forward and backward |
| Loss | `Loss/CrossEntropy.hip` | Fused softmax cross entropy, statistics and gradient |
| Embedding | `Embedding/EmbeddingGrad.hip` | Sorted sparse row list to dense gradient matrix, scalar and float4 |
| Optimizer | `Optimizer/Muon.hip` | Momentum, Gram matrix, Newton-Schulz multiply and parameter update; the split-K Gram mirrors upper tiles and needs each split to cover whole 8-row steps |
| Attention | `Attention/Attention.hip`, `Attention64.hip` | 32- and 64-wide FP32 attention, simple and tiled, with masks and local radius |
| Generic linear | `Generic/Linear/LinearWmma.hip` | RDNA4 fp16 and bf16 WMMA GEMM with bias and SiLU, both weight layouts |
| Quantized linear | `Generic/Quantized/LinearInt8Wmma.hip`, `LinearFp8Wmma.hip`, `LinearInt4Wmma.hip` | RDNA4 int8, FP8 E4M3/E5M2 and int4 WMMA GEMM with raw or dequantized output |

The C entry points keep the names the training code already loads, and each header adds a namespaced wrapper that throws on a HIP error. Kernels compile with `-ffp-contract=off`, matching how they were validated.

### Adding a kernel

1. Put the kernel and a launcher in `ROCmKernels.Kernels/src`.
2. Declare the launcher in `ROCmKernels.Kernels/include/ROCmKernels/Kernels`.
3. Add the source to `ROCMKERNELS_KERNEL_SOURCES` in `CMakeLists.txt`.
4. Add a test in `ROCmKernels.Tests`.
5. Add a benchmark case in `ROCmKernels.Benchmark/src`.

### Benchmarking

`ROCmKernels.Benchmark` times every registered kernel with HIP events. Each case warms up until the clocks settle, then measures batches until the sample is long enough, and reports median, minimum and p95 time per launch. Bandwidth and compute throughput come from the bytes and operations the case declares.

```powershell
./build/local-release/ROCmKernels.Benchmark.exe
./build/local-release/ROCmKernels.Benchmark.exe --filter VectorAdd --csv results.csv
```

A 256 MiB memset runs between samples to evict the caches; `--no-flush` keeps them warm. `--list` shows the registered cases, `--help` the remaining flags. CSV rows carry a UTC `run_id` and the header is written once, so appended runs stay distinguishable; a zero from the GPU event timer is retried and dropped rather than recorded as a zero-time sample.

The header prints streaming copy ceilings at three working sets: 32 MiB and 96 MiB, which sit inside or at the edge of the Infinity Cache, and 512 MiB, which is HBM. The RX 6700 has 80 MB of Infinity Cache (the XT has 96 MB) and the RX 9060 XT has 32 MB, so the middle number is the one to watch. On the RX 9060 XT the 512 MiB set streams at about 300 GB/s. Kernels whose footprint fits the cache can legitimately exceed the 512 MiB ceiling.

Each row reports the unique footprint and the issued traffic separately. `Unique MiB` is the data a launch touches once. `Traffic MiB` counts every load and store, including re-reads served by cache, and `GB/s` divides that traffic by the median time. A kernel with a small footprint and large traffic is not HBM-bound; it is spending time on loads and instructions.

Attention makes the distinction visible: the simple 32-wide kernel re-reads K/V for each four-query block and issues 1542 MiB for a 12 MiB footprint, while the tiled kernel re-reads per sixteen queries and issues 390 MiB. Both fit the cache. The tiled kernel wins because it issues fewer loads and instructions, not because it uses less DRAM bandwidth. It also declares four FLOPs per key, query and feature forward and eight backward, which shows the compute side: roughly 2.3 TFLOP/s tiled against 0.8 simple.

The flash kernel in `src/Attention/AttentionFlash32.h` is the measured result of the profiling loop. It keeps the transposed lane-per-key mapping, hoists the tensor base pointers out of the key loop, uses 32-key shared tiles instead of the imported kernel's reference-order bookkeeping, and replaces `expf` with `__expf` in the online softmax. On the same 12 MiB workload it runs at **0.96 ms / 3.36 TFLOP/s** against **1.36 ms / 2.37 TFLOP/s** for the tiled entry, a 29% improvement. RGP measures the compute submit at 115 µs against 158 µs, the same direction and magnitude. The sweep that produced it is exposed as `attention_fp32_forward_flash_tuned`, variants 0 through 18; `AttentionForwardFlash` is variant 13, sixteen warps by four queries with 32-key tiles. Vectorising the weight broadcast was the main regression: it raised the kernel to 127 VGPRs and spilled to scratch.

Cases live next to the harness in `ROCmKernels.Benchmark/src`. Register a case, set `bytesMoved`, `bytesTouched` and `operations`, and the columns follow.

### Calling the kernels from Python

`BUILD_SHARED_KERNELS` is on by default and builds `ROCmKernels.Kernels.Shared.dll`
next to the benchmark executable, with the same `extern "C"` entry points as the
static library. A training loop can bind them with `ctypes` and call them on its
own torch tensors, which is how the step benchmarks in `docs/torch-gemm-reference.md`
were run. `tools/TorchCompare/compare_ops.py` is the binding pattern: every
function takes raw pointers, row/column counts, a `DType` byte and a stream.

The exported surface covers the optimizer (`muon_fp32_prepare`, `muon_fp32_gram`,
`muon_fp32_make_b`, `muon_fp32_multiply`, `muon_fp32_apply`, `adamw_multi`), the
norms (`layernorm_scale_add_forward/backward`, `rms_norm_forward`), the losses
(`cross_entropy_fp32_forward/backward`, `softmax_forward`), the linear family
(`linear_act_fast`, `linear_fast`, `linear_act_nt`, `linear_nt`), the RDNA4 WMMA variants
(`linear_act_wmma`, `linear_wmma`, `linear_act_wmma_nt`, `linear_wmma_nt`, `linear_wmma_fp32_out`,
`linear_wmma_supported`, the `linear_*_bf16_wmma*` family, the `linear_int8_wmma*` and
`linear_int4_wmma*` families, and the `linear_fp8_wmma*` family including the `_ex` mixed-format entries),
the fused FFN
(`ffn_up_silu_down`) and the attention and embedding kernels.

### Generic kernels

`ROCmKernels.Kernels/src/Generic` holds dtype-generic kernels. Storage is selected at runtime with `ROCmKernels::Kernels::DType` (`Float32` or `Float16`); every kernel accumulates in fp32 and writes the selected type. `DType.hpp` provides the scalar and pair loads/stores. New files in `src/Generic`, `Tests/Generic` and `Benchmark/src/Generic` are globbed by CMake, so a kernel package is four files: header, `.hip`, test, benchmark.

The first group is `LayerNormScaleAdd` (fused residual, LayerScale and LayerNorm, forward and backward), `AdamW` (one launch for a descriptor array of tensors), `LinearAct` (16x16 tiled GEMM with bias and SiLU fused into the epilogue, plus standalone SiLU), and `AttentionGeneric` (head widths 16, 32 and 64 with a windowed online softmax).

The second group is ported from llama.cpp `ggml-cuda` (MIT, see `THIRD_PARTY_NOTICES.md`): `RMSNorm` (residual add and scale fused into one pass), `Rope` (Normal and NeoX, in-place safe), `TopK` (k up to 8 over 55k classes), `LinearActVec` (batch-1 GEMV with bias and SiLU) and `Softmax` (optional mask, scale, fully masked rows).

The RDNA4 matrix family (`LinearWmma` for fp16/bf16, `LinearInt8Wmma`, `LinearFp8Wmma`) is described in the next section.

| kernel | case | result |
| --- | --- | --- |
| `LayerNormScaleAdd` | fp32 fwd 4096x1024 | 658 GB/s |
| `RMSNorm` | fp32 fwd 4096x1024, residual+scale | 866 GB/s |
| `SiLU` | fp32 / fp16 4M | 688 / 479 GB/s |
| `Softmax` | fp32 r4096 c1024 | 374 GB/s |
| `Rope` | fp32 normal b2 h12 t1024 d128 | 215 GB/s |
| `LinearActVec` | fp32 c4096 k4096 | 557 GB/s, 0.12 ms |
| `AdamW` | fp32 / fp16 8M elements | 191 / 238 GB/s |
| `TopK` | fp32 r512 c55765 k8 | 0.77 ms |
| `AttentionGeneric` | 16/32/64, fp32/fp16 | 1.0 to 1.5 TFLOP/s |
| `LinearAct` | fp32 4096x4096x1024 | 1.4 TFLOP/s |

`LinearAct` is the weak point: the tiled GEMM reloads both tiles from global memory and has no fp16 vector path. The next port is the RDNA2 quantized-matmul configuration from llama.cpp `mmq-config-rdna2.cuh` plus `vecdotq.cuh`, which is where the FFN cost actually goes at inference time.

### RDNA4 WMMA linear

`Generic/Linear/LinearWmma.hip` is a separate fp16 and bf16 GEMM for gfx12. Each block covers a 64x64 output tile with eight wave32 warps; a warp owns 16 rows and 32 columns, held in two `v_wmma_f32_16x16x16_f16` accumulators. Both weight layouts are supported: `linear_*_wmma` takes `weight[k][column]` and `linear_*_wmma_nt` takes `weight[column][k]`, the torch layout. On a non-RDNA4 build the fp16 symbols forward to the `v_dot2` kernels, so callers only need one code path.

Two details matter on this instruction. RDNA4 fragments are 8 halves per lane (four VGPRs) rather than the 16 halves of RDNA3, and the 32 lanes split K by lane group. The kernel therefore stages 64-wide K tiles in LDS and reads each fragment as one `ds_load_b128`. The second is the barrier: `__syncthreads()` also emits `global_inv` on gfx12, and with K in the thousands that invalidates the caches twice per tile. `TileBarrier` waits on the data-store counter and issues the bare `s_barrier`.

Measured on the RX 9060 XT against the `v_dot2` path, 20 samples, median:

| case | `LinearActFast` fp16 | `LinearActWmma` fp16 | speedup |
| --- | --- | --- | --- |
| 4096x4096x1024, K-major | 2.118 ms / 16.2 TFLOP/s | 0.993 ms / 34.6 TFLOP/s | 2.1x |
| FFN up 8192x8192x128, K-major | 1.316 ms / 13.1 TFLOP/s | 0.785 ms / 21.9 TFLOP/s | 1.7x |
| FFN down 8192x128x8192, K-major | 2.264 ms / 7.6 TFLOP/s | 2.195 ms / 7.8 TFLOP/s | 1.0x |
| FFN down 8192x128x8192, NT | 4.508 ms / 3.8 TFLOP/s | 1.732 ms / 9.9 TFLOP/s | 2.6x |
| QKV 8192x384x128, K-major | 0.0647 ms / 12.5 TFLOP/s | 0.0375 ms / 21.4 TFLOP/s | 1.7x |
| O 8192x128x128, K-major | 0.0262 ms / 10.2 TFLOP/s | 0.0139 ms / 19.3 TFLOP/s | 1.9x |

The down projection is the remaining weak case. It has only 128 output tiles, so a 64x64 block leaves eight blocks per CU and every K tile waits on its global loads. A 64x128 tile raises occupancy pressure (132 VGPRs, one block per CU) and made it worse, as did a 128-wide K tile; split-K is the next thing to try there.

### BF16, INT8 and FP8 WMMA

The same kernel body serves bf16 through a traits struct: the fragment type becomes `v8short`, the MMA is `wmma_f32_16x16x16_bf16_w32_gfx12`, and only the bias read and the output narrowing differ. Int8 and fp8 share a second staging header, `Generic/Quantized/WmmaByteTile.h`, because both are one-byte operands with an eight-byte per-lane fragment; int4 has its own packed-nibble staging in `WmmaNibbleTile.h`.

| family | instruction | accumulator | epilogue |
| --- | --- | --- | --- |
| bf16 | `v_wmma_f32_16x16x16_bf16` | fp32 | optional SiLU, bf16 or fp32 out |
| int8 | `v_wmma_i32_16x16x16_iu8` | int32 | raw int32, or alpha/bias/SiLU to fp16 or fp32 |
| fp8 | `v_wmma_f32_16x16x16_fp8_fp8` (E4M3, plus E5M2 and mixed forms) | fp32 | alpha/bias/SiLU to fp16 or fp32 |
| int4 | `v_wmma_i32_16x16x32_iu4` (packed nibbles) | int32 | raw int32, or alpha/bias/SiLU to fp16 or fp32 |

The quantized epilogues take a per-tensor `alpha` and an optional fp32 bias. Per-row or per-channel scales are not wired yet. The int8, int4 and fp8 entries report `hipErrorNotSupported` on a non-RDNA4 build and their `*_supported()` functions return 0, because there is no vector fallback for those formats; bf16 falls back the same way.

The fp8 tests decode OCP E4M3 (exponent bias 7) and E5M2 (bias 15) and match the hardware, which pins the formats; the FNUZ encoding would disagree by a factor of two at the same code. The mixed forms are reachable through `linear_fp8_wmma_ex` / `_ex_nt` with `ROCMKERNELS_FP8_E4M3` or `ROCMKERNELS_FP8_E5M2` per operand.

Int4 is packed two per byte, low nibble first, and uses the K=32 instruction for twice the work per call. It reaches 23.3 TOPS on the down projection (0.74 ms), ahead of int8's 18.8, but only 21 to 23 TOPS on the wide shapes because the K-major weight gather extracts nibbles one at a time; the N-major layout, which reads them as eight-byte chunks, is the fast one.

Medians on the RX 9060 XT, same shapes and a quiet run (the card also drives the display, so reruns move by 5 to 10%):

| case | fp16 | bf16 | int8 | fp8 |
| --- | --- | --- | --- | --- |
| 4096x4096x1024 | 34.3 | 34.1 | 49.3 TOPS | 48.8 TOPS |
| FFN up 8192x8192x128 | 21.9 | 21.0 | 30.7 TOPS | 31.0 TOPS |
| FFN down 8192x128x8192 | 7.8 | 7.9 | 18.8 TOPS | 18.8 TOPS |
| QKV 8192x384x128 | 21.4 | 20.6 | 28.9 TOPS | 28.7 TOPS |
| O 8192x128x128 | 19.3 | 18.6 | 28.5 TOPS | 25.9 TOPS |

Values are TFLOP/s unless marked. Int8 and fp8 land at about 1.4x the fp16 rate, not the 2x the instruction table suggests, because the staging and epilogue cost is unchanged while the MMA time halves. The one-byte formats also cut the operand traffic in half, which is why the down projection gains the most.

The epilogue is not what limits the fp16 tile: the `no epilogue` benchmark cases land within run-to-run noise of the bias+SiLU rows. A stock hipBLAS bf16 matmul at 4096 cubed measured 54 TFLOP/s on this card through the pip ROCm 7.13 runtime, against about 32 TFLOP/s here, so the 64x64 single-buffered tile reaches roughly 60% of a tuned library. That gap is tiling and K-tile pipelining, not the output pass.

Two structural attempts at the gap are in the source but not dispatched. Ping-ponging the K tile through registers overlaps the next tile's loads with the current multiply, but it raised the kernel from 87 to 217 VGPRs, which drops it to one block per CU and wiped out the overlap. The wider tiles are covered below.

One smaller change did stick. For the N-major deep-K case, output tiles are handed to blocks in groups of eight rows, following AMD's block-order step, so the two column tiles share the same A strips. Best of several interleaved runs was 9% faster on the down projection; the other rounds were within 1%, and the same order measurably hurt the shallow-K up projection, so it is only used when N is at most 128 and K at least 1024. With that, the down projection runs at 8.9 TFLOP/s (K-major) and 12.4 TFLOP/s (N-major) medians on an idle card, up from 7.5 and 9.9.

The wider tiles were re-measured on an idle GPU and both lost clearly. A 64x128 tile with sixteen waves of 16x32 was 27% slower on the K-major layout and 3.6x slower on the N-major one; a 64x128 tile with four waves of 32x64 compiled to 241 VGPRs and ran 5x slower. CU wave mode (`-mcumode`, the `ROCMKERNELS_CU_MODE` option, default off) was also measured on the idle card and lost on all five shapes, for example 2.35 ms against 1.83 ms on the K-major down projection and 1.09 ms against 0.94 ms at 4096 squared, so the 8-wave block stays in WGP mode. The down projection is now understood rather than pending. An N=64 control (one column tile, A necessarily read once) costs only 8% less than N=128, so A is already read once; the kernel moves about 132 MB in 1.39 ms, or 90 GB/s against a 300 GB/s copy roof. The limiter is the shape of the A stream: each K step reads 64 rows of 128 bytes, 16 KB apart. A 128-wide tile, split-K, a K=128 tile and two A-prefetch variants were all measured and all lost: the 64-row double buffer costs a block at 64 KB of LDS per CU, and the 32-row variant that keeps two blocks was within 10% on NT and 2.6x worse on K-major. gfx12 has no global-to-LDS copy, so prefetching cannot bypass registers. That row is hard-limited on this chip at 12.3 TFLOP/s NT against torch's 20.9.

### Profiling

`ROCmKernels.Assembly` writes assembly for the configured target for every kernel, and `ROCmKernels.InstructionMix` counts instructions per kernel, split into VALU, SALU, VMEM, LDS, branches and other. That is the static side of attributing time to instructions.

```powershell
cmake --build --preset release --target ROCmKernels.InstructionMix
```

Dynamic per-instruction timing is still possible. RGP cannot trace the pip HIP runtime, but the HIP code object itself is portable: compile the kernel with the HIP front-end, extract the target's hsaco, load it with `clCreateProgramWithBinary`, and dispatch it through the OpenCL runtime while RGP captures. The instruction stream is the production HIP code; only the launcher is OpenCL.

That path is verified on this card. A HIP kernel dispatched through the OpenCL runtime produced correct results, and RGP captured it with instruction tracing into a `.rgp` that contains the HIP kernel symbol. The attention kernels use a profiling-only shim that takes plain pointers and reconstructs `Input`, because the OpenCL runtime cannot patch `cl_mem` handles inside a by-value struct. `scripts/ExtractHsaco.ps1 -Define ROCMKERNELS_PROFILE_SHIM` builds that variant, and the probe dispatches `attention_flash_profile` or `attention_tiled_profile` at the same shape for an A/B capture. The full workflow, the argument rules and the current limits are in the project skill at `.opencode/skills/profile-kernel/SKILL.md`.

The captures can be inspected without the GUI: `rgp-analyzer inspect <file>.rgp` reports each queue event's GPU duration, the code objects and the SQTT byte count; `resource-summary` reports VGPR and SGPR counts. That is enough to compare two variants from the same capture conditions. If the RGP panel stalls after `Capture API initialized` or reports `Failed to create router`, kill the stale panel process and reset the driver; a failed trace leaves the capture API wedged.

RGP itself lives at `F:\Tools\RadeonDeveloperToolSuite-2026-10-02-1872` on the development machine; `RGP_CLI` must be pointed at `RadeonDeveloperPanelCLI.exe` there. That suite ships no analyzer CLI. The third-party reader is [taowen/rgp-analyzer-cli](https://github.com/taowen/rgp-analyzer-cli) (GPL-2.0, Python); it targets Linux/RADV captures and needs its native SQTT helper, so on these Windows OpenCL captures the instruction-level reading still goes through the RGP GUI. The container magic is `B00P`, not a zip.

Direct HIP capture still crashes the process, and `HSA_OVERRIDE_GFX_VERSION` does not change that. The 7.1 runtime does not detect gfx1031 at all, and a binary compiled for another target is rejected with an invalid kernel image.

### Instruction-level work

`scripts/Disassemble.ps1` compiles one translation unit to assembly (its `-Architecture` parameter defaults to gfx1031), and `ROCmKernels.IsaBench` measures individual instructions on the card with `s_memtime`.

```powershell
pwsh scripts/Disassemble.ps1 -Source ROCmKernels.Kernels/src/Generic/Linear/LinearActFast.hip -Output build/isa/LinearActFast.s
cmake --build --preset release --target ROCmKernels.IsaBench
build/release/ROCmKernels.IsaBench.exe
```

The measured set on this card covers the vector, MUFU, integer, dot-product, LDS and global paths. Every VALU instruction issues at ~1.75 cycles per wave (two cycles at the real clock) with a ~6.1-cycle latency, and the encoding width does not matter: `v_fma_f32` and `v_add_f32` cost the same. MUFU and `v_mul_lo_u32` are half rate at ~4.6 cycles, with ~10.8 cycles of latency. LDS reads have a 34-cycle load-to-use latency and are conflict-free at every stride tested, including all 32 lanes in one bank; LDS writes are banked and a 32-way conflict costs 4.4x. `ds_read_b128` moves four times the data for 1.9x the issue cost of `ds_read_b32`. Global loads measure 116 cycles from a 4 KB working set, 283 from 1 MB and ~470 from 8 MB upward. `s_memtime` calibrates to 2.64 GHz. The full ISA reference, the complete opcode list from AMD's machine-readable RDNA2 spec, the hazard rules and the inline-assembly guide are in the project skill at `.opencode/skills/write-isa/SKILL.md`.

The reference for the training shapes is `docs/torch-gemm-reference.md`: the exact `rocblas_gemm_ex` calls torch makes, the Tensile kernels it selects (128x128x16 for the up projection, 128x256x16 for the down projection) and how they compare with `LinearActFast`.

The worked example is the fp16 GEMM: the compiler's fp32 path is LDS-bound at 5.25 TFLOP/s, and a hand-written `v_dot2_f32_f16` path with K-contiguous half tiles reaches 11.3 TFLOP/s on the square case and 9.6 TFLOP/s on the 8192x8192x128 FFN shape. The same instruction on the wrong layout is slower, so every hand-written sequence is benchmarked against the compiler's.

The measurements then fed back into the ported kernels. `Softmax` and `RMSNorm` re-read the row from global memory for every pass; staging the row in shared memory once and reading it from LDS cut `Softmax` to 0.090 ms (fp32) and 0.082 ms (fp16) from 0.115 and 0.135, and `RMSNorm` fp32 to 0.084 ms from 0.098. The `LayerNormScaleAdd` forward stages the fused `x + scale*z` value and gains 7-11%. The same knowledge predicted a regression before it was committed: widening the fp16 GEMM's shared reads to `ds_read2_b64` needed a 16-byte tile pitch, which turned the transposed B stores 32-way conflicted and dropped the kernel from 8.52 to 4.99 TFLOP/s. It was reverted, and the write-bank rule is now part of the skill.

### Disclaimer

Not affiliated with AMD. Neither card is a guaranteed ROCm target on Windows, so driver and runtime behaviour can change between versions. Nothing here is guaranteed to work on another GPU or another ROCm build. MIT licensed, no warranty.

### Credits

Built on AMD's ROCm, Clang and HIP runtime. Tests use [Catch2](https://github.com/catchorg/Catch2).

#### Usage of AI

Fully done using AI.

### License

MIT, see [LICENSE](LICENSE).

### Building

#### Requirements

- CMake 3.31 or newer, Ninja
- ROCm with Clang, the HIP runtime and the device libraries for the card: gfx1031 for the RX 6700, gfx1200 for the RX 9060 XT. Both the AMD HIP SDK and the pip `_rocm_sdk_core` bundle work
- One of the supported cards to run the tests

#### Configure and build

```powershell
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Without presets:

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The target is detected from the installed card through `amdgpu-arch` and validated against the device libraries in the selected ROCm. Cross-compile with:

```powershell
cmake --preset release -DROCMKERNELS_GPU_TARGET=gfx1031
```

#### Device assembly

```powershell
cmake --build --preset release --target ROCmKernels.Assembly
```

writes `build/release/assembly/<kernel>.s` for the configured target for every `.hip` file, ready for disassembly or a diff after an optimisation change. `ROCmKernels.InstructionMix` runs the per-kernel instruction counts over that output.

#### Selecting ROCm

CMake picks the installation in this order:

1. the `ROCM_PATH` cache variable
2. the `ROCM_PATH` environment variable
3. an active Python environment (`VIRTUAL_ENV`, `CONDA_PREFIX`) holding the pip ROCm wheels
4. the `HIP_PATH` environment variable
5. `hipconfig --path` from `PATH`
6. the default AMD HIP SDK directories

With more than one installation, set it yourself:

```powershell
$env:ROCM_PATH = "C:/Program Files/AMD/ROCm/7.1"
cmake --preset release
```

For the pip wheels, either activate the virtual environment or point at it:

```powershell
$env:ROCM_PATH = "F:/rocm-test/venv/Lib/site-packages/_rocm_sdk_core"
```

`CMakeUserPresets.json` is gitignored, so a local install can live there instead of in the environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local-release",
      "inherits": "release",
      "cacheVariables": { "ROCM_PATH": "<path/to/_rocm_sdk_core>" }
    }
  ]
}
```

The toolchain resolves before `project()`, so changing `ROCM_PATH` needs a fresh build directory.

#### Runtime libraries

The build copies the HIP runtime DLLs from the selected installation next to each executable, and `ctest` puts that installation's `bin` first on `PATH`. A different HIP SDK on `PATH` therefore cannot be loaded by accident. Turn the copy off with `-DROCMKERNELS_COPY_HIP_RUNTIME=OFF`.

An installation can compile the target's code and still fail to detect the card. The device test reports that as a failure, not a skip.

#### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `ROCMKERNELS_COPY_HIP_RUNTIME` | `ON` | Copy HIP runtime DLLs next to executables |
| `USE_CCACHE` | `ON` | Use ccache as the compiler launcher when available |
| `ALLOW_NON_STANDARD_MATH` | `OFF` | Enable `-ffast-math` for host and device code |
| `DEBUG_INFORMATION_EXTENSIVE` | `ON` | Emit `-g3` debug information |
| `DEBUG_NO_INLINING` | `ON` | Disable inlining in Debug builds |
| `BUILD_TESTING` | `ON` | Build the Catch2 test binary |
| `BUILD_BENCHMARKS` | `ON` | Build the benchmark executable |
| `BUILD_PROFILING_TOOLS` | `OFF` | Build `OpenClProbe` for the profiling skill |
| `BUILD_ISA_BENCH` | `ON` | Build the instruction microbenchmark |
| `ROCMKERNELS_EMIT_ASSEMBLY` | `ON` | Provide the `ROCmKernels.Assembly` target |




