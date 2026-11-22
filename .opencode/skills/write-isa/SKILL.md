---
name: write-isa
description: Write and tune gfx1031 (RDNA2) and gfx1200 (RDNA4) kernel code at the instruction level. Use when a kernel is issue-, LDS-, or latency-bound and C++ or HIP intrinsics cannot express the instruction you need, or when comparing hand-written VALU/VMEM/LDS sequences against the compiler's schedule. Covers disassembly, the gfx1031 execution model, RDNA4 WMMA, inline GCN assembly, hazard rules, measured instruction costs and the verification loop.
---

# Write ISA

The compiler is good at the common cases. Reach for inline assembly only when the disassembly shows
a specific instruction the compiler cannot select, or when a measured experiment says a different
sequence is faster. Every hand-written path keeps the scalar C++ reference and is verified by the
same tests and benchmark as the compiler path.

Full references:

- `references/rdna2-isa.md` - execution model, encodings, instruction families, hazards, measured
  costs, gfx1031 specifics.
- `references/opcodes.md` - all 1153 RDNA2 instructions from AMD's machine-readable spec, grouped by
  functional unit, with encodings, opcodes and operands.

## RDNA4 (gfx12) differences

The RX 9060 XT is gfx1200. The execution model carries over, but the matrix path, several mnemonics
and the barrier cost do not:

- **WMMA replaces dot2 for fp16 GEMM.** `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v8half a,
  v8half b, v8float c)` computes a 16x16x16 tile per wave32. RDNA4 fragments are 8 halves (four
  VGPRs) per lane, not the 16 halves of RDNA3, and the 32 lanes split K: A's row is `lane % 16`,
  its k is `8 * (lane / 16) + e`; the accumulator element is `row = 8 * (lane / 16) + g`,
  `column = lane % 16`. Builtin names carry the `_gfx12` suffix and only exist for gfx12, so guard
  them with `#if defined(ROCMKERNELS_ARCH_RDNA4)` from the project's `Arch.hpp`.
- **FP8 WMMA exists.** `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` takes two packed
  `v2int` operands; INT8/INT4 forms accumulate in `v8int`. The throughput table in AMD's RDNA4
  builtin reference lists 8192 ops per 16 cycles for f16/bf16 and 8 cycles for fp8/iu8.
- **bf16, int8 and fp8 reuse the fp16 tile.** bf16 takes `v8short` fragments, and int8/fp8 take
  `v2int` (eight bytes per lane instead of sixteen); the lane-to-row/column map is unchanged. The
  project keeps the 16-byte staging in `LinearWmma.hip` and the one-byte staging in
  `Generic/Quantized/WmmaByteTile.h`, with the same 64x64 tile and `TileBarrier`.
- **Int4 is packed two per byte, low nibble first.** The K=32 `v_wmma_i32_16x16x32_iu4` form takes
  `v2int` operands, i.e. sixteen nibbles per lane, with lane group 0 covering K 0-15 and group 1
  covering K 16-31; the K=16 form is half the work per instruction and no faster than int8. Stage
  whole bytes, never nibbles: two threads writing the two halves of one byte race.
- **`__syncthreads()` is expensive here.** It emits `s_barrier_signal`/`s_barrier_wait` plus
  `global_inv`, which invalidates the non-coherent caches at every tile. A hot K loop wants
  `s_wait_dscnt 0` (wait for the LDS stores) followed by the bare `__builtin_amdgcn_s_barrier()`.
  The fp16 WMMA GEMM gained a factor of two on deep-K shapes from that alone.
- **LDS became `ds_load_*`.** The assembler still accepts `ds_read_b32/b64/b128` as aliases, but
  disassembly prints `ds_load`. Store completion is tracked by `s_wait_dscnt`.
- **`v_dot4c_i32_i8` is gone.** Use `v_dot4_i32_iu8 dst, a, b, acc` (or `v_dot8_i32_iu4`). Dot2 is
  still present and still the right instruction when there is no matrix tile to fill.
- **`global_load_tr_b128_v8f16` transposes while it loads**: 8 rows by 32 columns per call, two
  calls per 16x16 tile. It turns a K-major B tile into WMMA-ready fragments without the scalar
  transpose loop.
- **Counts.** 32 CUs (HIP reports 16 compute units), 64 KB shared memory per block and 128 KB per
  CU, 32 MB Infinity Cache and about 300 GB/s at 512 MiB on the 16 GB card.

## Workflow

### 1. Establish the baseline

Run the kernel's test and benchmark case before touching the ISA.

```powershell
ctest --preset local-release
build/local-release/ROCmKernels.Benchmark.exe --filter "<kernel>" --samples 10 --warmup 5 --min-sample-ms 50
```

A change is only interesting if it moves the median and the test still passes.

### 2. Disassemble and find the hot loop

```powershell
pwsh scripts/Disassemble.ps1 -Source ROCmKernels.Kernels/src/Generic/Linear/LinearActFast.hip -Output build/isa/LinearActFast.s
```

Or use the project target that writes every kernel:

```powershell
cmake --build --preset local-release --target ROCmKernels.Assembly
```

Find the function symbol, then the backward branch that closes the main loop. Count only the loop
body. Check:

- VALU:SALU ratio; excessive SALU is address arithmetic that could be hoisted or scalarized.
- `ds_read2_b32` / `ds_read_b128`; scalar LDS reads where a vector read fits.
- `s_waitcnt` inside the loop; an unnecessary wait is a stall.
- `.amdhsa_next_free_vgpr` and `scratch_*`; spills invalidate the schedule.
- MUFU instructions (`v_exp_f32`, `v_rcp_f32`) on the critical path.

`cmake --build --preset local-release --target ROCmKernels.InstructionMix` prints VALU, SALU, VMEM,
LDS and branch counts per kernel.

### 3. Decide whether the ISA is the answer

Use C++/HIP first. The compiler already selects `v_dot2_f32_f16` for fp16 dot products and
`v_dot4c_i32_i8` for int8 dots when the data layout allows it. An inline-asm path is justified when:

- the instruction exists but the compiler does not select it, for example a packed dot that needs a
  particular register layout;
- a dependent chain is latency-bound and you can supply independent accumulators the compiler
  cannot infer;
- a shared-memory layout needs a specific `ds_read_b128`/`ds_read2` pattern;
- the compiler inserts a wait or a move that a hand-written sequence removes.

Do not rewrite a kernel that is already bandwidth-bound. Measure first.

### 4. Write the asm

Inline assembly uses the standard GCC-style constraints:

| constraint | operand |
| --- | --- |
| `"v"` | VGPR |
| `"s"` | SGPR |
| `"a"` | SGPR or inline constant |
| `"I"`, `"J"`, `"K"` | immediate ranges |
| `"+v"` | read-write VGPR |
| `"=v"` | write-only VGPR |
| `"=s"` | write-only SGPR |

`asm volatile` prevents deletion and reordering. A few rules learned on gfx1031:

- `v_readlane_b32` writes an **SGPR**, so use `"=s"` for the destination. `"=v"` assembles in the
  `.s` file but fails the final device link.
- The lane-select operand of `v_readlane_b32` must be an SGPR, not a literal. Make it come from a
  runtime value, not a compile-time constant.
- `v_dot2_f32_f16` is `dst = src0.x*src1.x + src0.y*src1.y + dst`. Use `"+v"` for the accumulator.
- `v_dot4c_i32_i8` has three operands and accumulates into the destination: `"+v"`.
- Do not split a dependent chain across several `asm` statements and expect the compiler to
  schedule it. Put the whole unrolled block in one `asm`, or use independent `"+v"` accumulators.
- The compiler does not insert `s_waitcnt` for values produced inside an asm block. Add it yourself
  when the next instruction consumes a memory result.

Two working examples from this repository:

```cpp
// LinearActFast fp16: two MACs per instruction, fp32 accumulate.
__device__ __forceinline__ float dot2(const __half2 a, const __half2 b, const float accumulator) {
    const unsigned aBits = *reinterpret_cast<const unsigned *>(&a);
    const unsigned bBits = *reinterpret_cast<const unsigned *>(&b);
    float result = accumulator;
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(result) : "v"(aBits), "v"(bBits));
    return result;
}
```

```cpp
// Q8_0: four int8 products per instruction, int32 accumulate.
asm volatile("v_dot4c_i32_i8 %0, %1, %2" : "+v"(accumulator) : "v"(aBits), "v"(bBits));
```

### 5. Verify and measure

```powershell
cmake --build --preset local-release
ctest --preset local-release
build/local-release/ROCmKernels.Benchmark.exe --filter "<kernel>" --samples 10 --warmup 5 --min-sample-ms 50
```

Then capture the kernel with the `profile-kernel` skill if the change is large or the result is
surprising. Instruction tracing shows whether the hand-written sequence actually removed the stall.

### 6. Keep the fallback

Leave the C++/compiler path in place behind a variant or a separate entry point until the new path
has passed the full test suite and the benchmark on more than one shape. The annotation kernel in
`AttentionFlash32.h` keeps both: `attention_fp32_forward_flash_tuned` selects the variant, and the
default entry point is the measured winner.

## Microbenchmark

`tools/IsaBench` measures latency and throughput of individual instructions with `s_memtime` on one
wave.

```powershell
cmake --build --preset local-release --target ROCmKernels.IsaBench
build/local-release/ROCmKernels.IsaBench.exe
```

Current results are in `references/rdna2-isa.md`. The harness is deliberately small; add a kernel
for each instruction you need. Keep one wave for latency and use independent chains for
throughput. The absolute numbers are less important than the comparison between two sequences.

The headline numbers that change decisions:

- Every VALU instruction issues at ~1.75 cycles per wave, latency ~6.1. Encoding width does not
  matter; `v_fma_f32` (VOP3) and `v_add_f32` (VOP2) cost the same.
- MUFU (`v_exp_f32`, `v_rcp_f32`, ...) and `v_mul_lo_u32` are half rate: ~4.6 cycles issue, ~10.8
  latency. Keep them off the critical path.
- LDS reads are conflict-free at every stride tested, including all lanes in one bank. LDS writes
  are banked and a 32-way conflict costs 4.4x.
- `ds_read_b128` moves 4x the data for 1.9x the issue cost of `ds_read_b32`; `ds_read_b64` is free
  over `b32`. Tile loads should use the widest read the layout allows.
- A load, wait, compute loop is additive. Software-pipeline the next tile's loads before the
  current tile's math.
- SALU does not hide under VALU: 32 scalar adds added ~3 cycles per vector op in the mix test.

## Pitfalls

- **The runtime reports 18 compute units, but the card has 36 CUs.** `multiProcessorCount` is the
  WGP count. Peak fp32 uses 36 CUs.
- **Wave32 issue is two cycles per instruction per SIMD16.** One wave cannot saturate a CU; use at
  least two waves per SIMD. More waves do not improve the per-wave issue interval; they only hide
  memory and MUFU latency.
- **LDS read padding is usually wasted; LDS write padding is not.** Reads showed no bank penalty at
  stride 1, 2, 4, 8, 16 or 32 on this card. Stores showed a 4.4x penalty at stride 32. Pad arrays
  that are written by scattered lanes, not ones that are only read. The fp16 GEMM lost 40% when a
  wider read forced a pitch change that turned its transposed stores 32-way conflicted.
- **Inline asm must declare implicit flag writes.** `s_add_u32` needs an `"scc"` clobber. Without
  it the scheduler moved a loop compare across the asm and the loop ran once.
- **Vectorizing shared reads is not always faster.** A K-contiguous `float4` layout on the fp32
  GEMM raised VGPRs to 117 and regressed from 5.25 to 3.2 TFLOP/s because the compiler still emitted
  `ds_read2` and occupancy dropped. Measure.
- **Instruction-level fusion has a register cost.** The same lesson as the attention kernel: the
  fp16 dot2 path won because it lowered both the instruction count and the shared-memory footprint.
- **Do not trust sub-microsecond benchmark cases.** The harness divides a batched event window by
  the iteration count; a kernel that runs in 0.1 us is dominated by launch gaps. Use a larger shape
  before concluding anything.

## Files

- `scripts/Disassemble.ps1` compiles one translation unit to assembly for the configured target
  (`-Architecture` defaults to gfx1031).
- `scripts/InstructionMix.ps1` counts instruction classes per kernel.
- `tools/IsaBench/IsaBench.hip` measures instruction latency and throughput.
- `references/rdna2-isa.md` is the architecture and measured-cost reference.
- `references/opcodes.md` is the complete RDNA2 opcode list.
- `.opencode/skills/profile-kernel/SKILL.md` captures real kernels with RGP.
