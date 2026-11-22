#include <ROCmKernels/Kernels/Generic/LinearBf16Wmma.hpp>
#include <ROCmKernels/Kernels/Generic/LinearWmma.hpp>

#include <ROCmKernels/Kernels/Generic/LinearActFast.hpp>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if ROCMKERNELS_HAS_WMMA

namespace {
    // A block computes a BlockRows x BlockColumns output tile. The block shape is
    // a template parameter:
    //   64x64  with eight warps  for the wide output projections;
    //   64x128 with sixteen warps when N is narrow and K is deep, so the whole
    //          A panel is read once instead of once per column tile.
    //
    // The K loop is double buffered. Each thread loads the next K tile into
    // registers before the current tile is multiplied, then writes those
    // registers into the other shared buffer after the multiply. That overlaps
    // the global load latency with the WMMA work and costs one barrier per
    // tile instead of two.
    //
    // RDNA4 WMMA is a wave32 instruction with 8-element per-lane fragments:
    //   A fragment: row = lane % 16, k = 8 * (lane / 16) + e
    //   B fragment: column = lane % 16, same k
    //   accumulator: row = 8 * (lane / 16) + g, column = lane % 16
    // The two lane groups split K, which is why the K tile is two WMMA steps.
    // fp16 and bf16 share every line of this; only the fragment type and the
    // MMA builtin differ, so they are selected by the traits below.
    constexpr int kKTile = 64;
    // 16-byte aligned pitch: the fragment reads are 128-bit LDS loads, and a
    // 144-byte row keeps neighbouring rows on different bank groups.
    constexpr int kPitch = kKTile + 8;
    constexpr int kChunks = kKTile / 8;

    // A wave owns a WaveRows x WaveCols patch of the output, i.e. a grid of
    // wmma tiles. More accumulators per wave means fewer waves and fewer
    // registers, at the cost of less parallelism per block. The default
    // 16x32/64x64 shape gives two accumulators; 32x64/64x128 gives eight in
    // four waves, and reads the A panel once when N is 128.
    template<int BlockRows, int BlockColumns, int WaveRows, int WaveCols>
    struct TileShape {
        static constexpr int kAccRows = WaveRows / 16;
        static constexpr int kAccColumns = WaveCols / 16;
        static constexpr int kAccumulators = kAccRows * kAccColumns;
        static constexpr int kRowWarps = BlockRows / WaveRows;
        static constexpr int kColumnWarps = BlockColumns / WaveCols;
        static constexpr int kWarps = kRowWarps * kColumnWarps;
        static constexpr int kThreads = kWarps * 32;
        static constexpr int kMinBlocksPerCu = kThreads <= 128 ? 4 : (kThreads <= 256 ? 2 : 1);
    };

    template<int BlockRows, int BlockColumns, int WaveRows, int WaveCols>
    constexpr int kThreadsOf = TileShape<BlockRows, BlockColumns, WaveRows, WaveCols>::kThreads;
    template<int BlockRows, int BlockColumns, int WaveRows, int WaveCols>
    constexpr int kMinBlocksOf = TileShape<BlockRows, BlockColumns, WaveRows, WaveCols>::kMinBlocksPerCu;

    typedef _Float16 Half8 __attribute__((ext_vector_type(8)));
    typedef short Short8 __attribute__((ext_vector_type(8)));
    typedef float Float8 __attribute__((ext_vector_type(8)));

    struct Fp16Traits {
        using Element = _Float16;
        using Fragment = Half8;

        static __device__ __forceinline__ Float8 Mma(const Fragment a, const Fragment b, const Float8 accumulator) {
            return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, accumulator);
        }

        static __device__ __forceinline__ float ToFloat(const Element value) { return static_cast<float>(value); }
        static __device__ __forceinline__ Element FromFloat(const float value) { return static_cast<Element>(value); }
    };

    struct Bf16Traits {
        // bf16 is stored as the high half of the fp32 pattern, which is also
        // what the v8short operand of the instruction expects.
        using Element = unsigned short;
        using Fragment = Short8;

        static __device__ __forceinline__ Float8 Mma(const Fragment a, const Fragment b, const Float8 accumulator) {
            return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accumulator);
        }

        static __device__ __forceinline__ float ToFloat(const Element value) {
            return __uint_as_float(static_cast<std::uint32_t>(value) << 16);
        }

        static __device__ __forceinline__ Element FromFloat(const float value) {
            std::uint32_t bits = __float_as_uint(value);
            // Round to nearest even on the discarded 16 bits.
            bits += 0x7fffu + ((bits >> 16) & 1u);
            return static_cast<Element>(bits >> 16);
        }
    };

    __device__ __forceinline__ float silu(const float value) {
        return value / (1.0f + __expf(-value));
    }

    __device__ __forceinline__ bool Vectorizable(const void *pointer, const int stride) {
        const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(pointer);
        return (address & 15) == 0 && stride % 8 == 0;
    }

    // __syncthreads() also invalidates the non-coherent caches on gfx12, which
    // costs more than the K loop itself once K gets long. The block only needs
    // the LDS stores to complete and every wave to arrive, so wait on the data
    // store counter and use the bare execution barrier.
    __device__ __forceinline__ void TileBarrier() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier();
    }

    struct TileOrigin {
        int row;
        int column;
    };

    // Group output tiles into batches of eight rows, as AMD's GEMM guidance
    // does. Consecutively scheduled blocks then cover a tall region, so their
    // A and B strips overlap in L2 instead of a whole grid row competing for
    // the same column strips. The K-major loader streams a scalar transpose
    // per block and benefits from the plain row order, where concurrent
    // blocks share one B panel, so only the N-major path is grouped.
    __device__ __forceinline__ TileOrigin MapOutputTile(const int block, const int tilesM, const int tilesN) {
        constexpr int kGroupRows = 8;
        const int indexN = block % tilesN;
        const int indexM = block / tilesN;
        const int tail = tilesM % kGroupRows;
        const int groupRows = indexM < tilesM - tail ? kGroupRows : tail;
        const int group = indexM / kGroupRows;
        const int local = indexN + (indexM % kGroupRows) * tilesN;
        return TileOrigin{local % groupRows + group * kGroupRows, local / groupRows};
    }

    __device__ __forceinline__ TileOrigin RowMajorTile(const int block, const int tilesN) {
        return TileOrigin{block / tilesN, block % tilesN};
    }

    // Eight elements, either held as a 128-bit vector or addressed one at a
    // time while the bounds are checked.
    template<typename Element>
    union TilePack {
        uint4 vector;
        Element elements[8];
    };

    // Row-major source, [row][k]: one thread owns whole 16-byte chunks.
    template<typename Element, int TileRows, int Threads>
    struct RowMajorLoader {
        using Pack = TilePack<Element>;
        static constexpr int kSlots = TileRows * kChunks;
        static_assert(kSlots % Threads == 0, "the tile has to split evenly across the block");
        static constexpr int kPerThread = kSlots / Threads;

        __device__ static void Load(Pack (&registers)[kPerThread], const Element *source, const int rowBase, const int kBase,
                const int rows, const int inner, const bool vectorized, const int tid) {
#pragma unroll
            for (int step = 0; step < kPerThread; ++step) {
                const int index = tid + step * Threads;
                const int row = index / kChunks;
                const int chunk = index % kChunks;
                const int globalRow = rowBase + row;
                const int k = kBase + chunk * 8;

                if (vectorized && globalRow < rows && k + 8 <= inner) {
                    registers[step].vector = *reinterpret_cast<const uint4 *>(source + static_cast<std::size_t>(globalRow) * inner + k);
                    continue;
                }

#pragma unroll
                for (int element = 0; element < 8; ++element) {
                    const bool valid = globalRow < rows && k + element < inner;
                    registers[step].elements[element] = valid
                            ? source[static_cast<std::size_t>(globalRow) * inner + k + element]
                            : Element(0);
                }
            }
        }

        __device__ static void Store(Element (*tile)[kPitch], const Pack (&registers)[kPerThread], const int tid) {
#pragma unroll
            for (int step = 0; step < kPerThread; ++step) {
                const int index = tid + step * Threads;
                const int row = index / kChunks;
                const int chunk = index % kChunks;
                *reinterpret_cast<uint4 *>(&tile[row][chunk * 8]) = registers[step].vector;
            }
        }
    };

    // Weight stored K-major, weight[k][column]: a thread owns one column and
    // eight consecutive k. The eight reads stay coalesced across the warp in
    // the column direction and the shared store is one 128-bit write.
    template<typename Element, int BlockColumns, int Threads>
    struct ColumnMajorLoader {
        using Pack = TilePack<Element>;
        static constexpr int kSlots = BlockColumns * kChunks;
        static_assert(kSlots % Threads == 0, "the tile has to split evenly across the block");
        static constexpr int kPerThread = kSlots / Threads;

        __device__ static void Load(Pack (&registers)[kPerThread], const Element *weight, const int columnBase, const int kBase,
                const int columns, const int inner, const bool /*vectorized*/, const int tid) {
#pragma unroll
            for (int step = 0; step < kPerThread; ++step) {
                const int index = tid + step * Threads;
                const int column = index % BlockColumns;
                const int kStart = (index / BlockColumns) * 8;
                const int globalColumn = columnBase + column;

                if (globalColumn < columns && kBase + kStart + 8 <= inner) {
                    const Element *source = weight + static_cast<std::size_t>(kBase + kStart) * columns + globalColumn;
#pragma unroll
                    for (int element = 0; element < 8; ++element) {
                        registers[step].elements[element] = source[static_cast<std::size_t>(element) * columns];
                    }
                } else {
#pragma unroll
                    for (int element = 0; element < 8; ++element) {
                        const int k = kBase + kStart + element;
                        registers[step].elements[element] = globalColumn < columns && k < inner
                                ? weight[static_cast<std::size_t>(k) * columns + globalColumn]
                                : Element(0);
                    }
                }
            }
        }

        __device__ static void Store(Element (*tile)[kPitch], const Pack (&registers)[kPerThread], const int tid) {
#pragma unroll
            for (int step = 0; step < kPerThread; ++step) {
                const int index = tid + step * Threads;
                const int column = index % BlockColumns;
                const int kStart = (index / BlockColumns) * 8;
                *reinterpret_cast<uint4 *>(&tile[column][kStart]) = registers[step].vector;
            }
        }
    };

    template<typename Traits, bool Activate, bool Transposed, bool FloatOut, int BlockRows, int BlockColumns, int WaveRows, int WaveCols,
            bool GroupTiles, bool PrefetchA>
    __global__ __launch_bounds__((kThreadsOf<BlockRows, BlockColumns, WaveRows, WaveCols>),
            (kMinBlocksOf<BlockRows, BlockColumns, WaveRows, WaveCols>))
    void linear_wmma_kernel(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner) {
        using Element = typename Traits::Element;
        using Fragment = typename Traits::Fragment;
        using Shape = TileShape<BlockRows, BlockColumns, WaveRows, WaveCols>;
        constexpr int kThreads = Shape::kThreads;
        using ALoader = RowMajorLoader<Element, BlockRows, kThreads>;
        using BLoader = std::conditional_t<Transposed,
                RowMajorLoader<Element, BlockColumns, kThreads>,
                ColumnMajorLoader<Element, BlockColumns, kThreads>>;

        __shared__ __align__(16) Element tileA[PrefetchA ? 2 : 1][BlockRows][kPitch];
        __shared__ __align__(16) Element tileB[BlockColumns][kPitch];

        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warpRow = (warp / Shape::kColumnWarps) * WaveRows;
        const int warpColumn = (warp % Shape::kColumnWarps) * WaveCols;

        const Element *sourceInput = static_cast<const Element *>(input);
        const Element *sourceWeight = static_cast<const Element *>(weight);
        const Element *sourceBias = static_cast<const Element *>(bias);

        const int tilesM = (rows + BlockRows - 1) / BlockRows;
        const int tilesN = (columns + BlockColumns - 1) / BlockColumns;
        const TileOrigin origin = GroupTiles ? MapOutputTile(blockIdx.x, tilesM, tilesN) : RowMajorTile(blockIdx.x, tilesN);
        const int rowBase = origin.row * BlockRows;
        const int columnBase = origin.column * BlockColumns;
        const bool vectorizedInput = Vectorizable(input, inner);
        const bool vectorizedWeight = Vectorizable(weight, Transposed ? inner : columns);

        Float8 accumulators[Shape::kAccRows][Shape::kAccColumns] = {};

        const auto multiply = [&](const int buffer) {
#pragma unroll
            for (int ki = 0; ki < kKTile; ki += 16) {
                const int kOffset = ki + 8 * (lane >> 4);
#pragma unroll
                for (int accumulatorRow = 0; accumulatorRow < Shape::kAccRows; ++accumulatorRow) {
                    const int fragmentRow = warpRow + accumulatorRow * 16 + (lane & 15);
                    const Fragment a = *reinterpret_cast<const Fragment *>(&tileA[buffer][fragmentRow][kOffset]);
#pragma unroll
                    for (int accumulatorColumn = 0; accumulatorColumn < Shape::kAccColumns; ++accumulatorColumn) {
                        const int fragmentColumn = warpColumn + accumulatorColumn * 16 + (lane & 15);
                        const Fragment b = *reinterpret_cast<const Fragment *>(&tileB[fragmentColumn][kOffset]);
                        accumulators[accumulatorRow][accumulatorColumn] =
                                Traits::Mma(a, b, accumulators[accumulatorRow][accumulatorColumn]);
                    }
                }
            }
        };

        if constexpr (PrefetchA) {
            {
                typename ALoader::Pack aRegisters[ALoader::kPerThread];
                ALoader::Load(aRegisters, sourceInput, rowBase, 0, rows, inner, vectorizedInput, tid);
                ALoader::Store(tileA[0], aRegisters, tid);

                typename BLoader::Pack bRegisters[BLoader::kPerThread];
                BLoader::Load(bRegisters, sourceWeight, columnBase, 0, columns, inner, vectorizedWeight, tid);
                BLoader::Store(tileB, bRegisters, tid);
            }
            TileBarrier();

            int aBuffer = 0;
            for (int kBase = 0; kBase < inner; kBase += kKTile) {
                const int nextBase = kBase + kKTile;
                const bool hasNext = nextBase < inner;

                typename ALoader::Pack aRegisters[ALoader::kPerThread];
                if (hasNext) {
                    ALoader::Load(aRegisters, sourceInput, rowBase, nextBase, rows, inner, vectorizedInput, tid);
                    asm volatile("" ::: "memory");
                }

                multiply(aBuffer);
                TileBarrier();

                if (hasNext) {
                    typename BLoader::Pack bRegisters[BLoader::kPerThread];
                    ALoader::Store(tileA[aBuffer ^ 1], aRegisters, tid);
                    BLoader::Load(bRegisters, sourceWeight, columnBase, nextBase, columns, inner, vectorizedWeight, tid);
                    BLoader::Store(tileB, bRegisters, tid);
                }
                TileBarrier();
                aBuffer ^= 1;
            }
        } else {
            for (int kBase = 0; kBase < inner; kBase += kKTile) {
                typename ALoader::Pack aRegisters[ALoader::kPerThread];
                typename BLoader::Pack bRegisters[BLoader::kPerThread];

                ALoader::Load(aRegisters, sourceInput, rowBase, kBase, rows, inner, vectorizedInput, tid);
                BLoader::Load(bRegisters, sourceWeight, columnBase, kBase, columns, inner, vectorizedWeight, tid);
                ALoader::Store(tileA[0], aRegisters, tid);
                BLoader::Store(tileB, bRegisters, tid);
                TileBarrier();

                multiply(0);
                TileBarrier();
            }
        }

        const int laneColumn = lane & 15;
        const int laneRow = (lane >> 4) * 8;
        Element *elementOutput = static_cast<Element *>(output);
        float *floatOutput = static_cast<float *>(output);

#pragma unroll
        for (int accumulatorRow = 0; accumulatorRow < Shape::kAccRows; ++accumulatorRow) {
#pragma unroll
            for (int accumulatorColumn = 0; accumulatorColumn < Shape::kAccColumns; ++accumulatorColumn) {
                const int column = columnBase + warpColumn + accumulatorColumn * 16 + laneColumn;
                if (column >= columns) continue;
                const float biasValue = bias != nullptr ? Traits::ToFloat(sourceBias[column]) : 0.0f;

#pragma unroll
                for (int element = 0; element < 8; ++element) {
                    const int row = rowBase + warpRow + accumulatorRow * 16 + laneRow + element;
                    if (row >= rows) continue;
                    const float value = accumulators[accumulatorRow][accumulatorColumn][element] + biasValue;
                    const float result = Activate ? silu(value) : value;
                    const std::size_t index = static_cast<std::size_t>(row) * columns + column;
                    if constexpr (FloatOut) floatOutput[index] = result;
                    else elementOutput[index] = Traits::FromFloat(result);
                }
            }
        }
    }

    template<typename Traits, bool Activate, bool Transposed, bool FloatOut, int BlockRows, int BlockColumns, int WaveRows, int WaveCols,
            bool GroupTiles, bool PrefetchA>
    int Launch(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns, const int inner,
            const hipStream_t stream) {
        constexpr int kThreads = kThreadsOf<BlockRows, BlockColumns, WaveRows, WaveCols>;
        const int tilesM = (rows + BlockRows - 1) / BlockRows;
        const int tilesN = (columns + BlockColumns - 1) / BlockColumns;
        const dim3 grid(tilesM * tilesN);
        hipLaunchKernelGGL(
                (linear_wmma_kernel<Traits, Activate, Transposed, FloatOut, BlockRows, BlockColumns, WaveRows, WaveCols, GroupTiles, PrefetchA>), grid,
                dim3(kThreads), 0, stream, input, weight, bias, output, rows, columns, inner);
        return hipGetLastError();
    }

    // Grouping output tiles helps the N-major deep-K projection, where the A
    // strips are reused across the two column tiles. On shallow K the plain
    // row order keeps one A strip shared by every concurrent block instead,
    // and measured faster, so the mapping is chosen per shape.
    //
    // Two wider tiles were measured on an idle GPU and both lost: 64x128 with
    // sixteen waves of 16x32 was 27% slower on the K-major layout and 3.6x on
    // the N-major one, and 64x128 with four waves of 32x64 compiled to 241
    // VGPRs and ran 5x slower. The 64x64 tile with eight waves of 16x32 stays.
    template<typename Traits, bool Activate, bool Transposed, bool FloatOut>
    int LaunchBest(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, const hipStream_t stream) {
        // The 32-row A-prefetch variant was measured at N=64: two blocks per
        // CU, same LDS as this tile, but it was within 10% on NT and 2.6x
        // worse on K-major, so prefetching does not pay on this ISA.
        if constexpr (Transposed) {
            if (columns <= 128 && inner >= 1024) {
                return Launch<Traits, Activate, Transposed, FloatOut, 64, 64, 16, 32, true, false>(input, weight, bias, output, rows,
                        columns, inner, stream);
            }
        }
        return Launch<Traits, Activate, Transposed, FloatOut, 64, 64, 16, 32, false, false>(input, weight, bias, output, rows, columns,
                inner, stream);
    }

    bool Valid(const void *input, const void *weight, const void *output, const int rows, const int columns, const int inner) {
        return input != nullptr && weight != nullptr && output != nullptr && rows > 0 && columns > 0 && inner > 0;
    }
} // namespace

extern "C" ROCMKERNELS_EXPORT int linear_act_wmma(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Fp16Traits, true, false, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Fp16Traits, false, false, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_act_wmma_nt(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Fp16Traits, true, true, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma_nt(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Fp16Traits, false, true, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma_fp32_out(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Fp16Traits, false, false, true>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_supported() { return ROCmKernels::Kernels::IsRdna4() ? 1 : 0; }

extern "C" ROCMKERNELS_EXPORT int linear_act_bf16_wmma(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Bf16Traits, true, false, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Bf16Traits, false, false, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_act_bf16_wmma_nt(const void *input, const void *weight, const void *bias, void *output,
        const int rows, const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Bf16Traits, true, true, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_nt(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Bf16Traits, false, true, false>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_fp32_out(const void *input, const void *weight, const void *bias, void *output,
        const int rows, const int columns, const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return LaunchBest<Bf16Traits, false, false, true>(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma_supported() { return ROCmKernels::Kernels::IsRdna4() ? 1 : 0; }

#else

// Builds for gfx10 keep the same exported surface by forwarding to the vector
// kernels, so a caller can switch the symbol at runtime, not at compile time.
extern "C" ROCMKERNELS_EXPORT int linear_act_wmma(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    return linear_act_fast(input, weight, bias, output, rows, columns, inner, ROCmKernels::Kernels::DType::Float16, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    return linear_fast(input, weight, bias, output, rows, columns, inner, ROCmKernels::Kernels::DType::Float16, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_act_wmma_nt(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    return linear_act_nt(input, weight, bias, output, rows, columns, inner, ROCmKernels::Kernels::DType::Float16, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma_nt(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    return linear_nt(input, weight, bias, output, rows, columns, inner, ROCmKernels::Kernels::DType::Float16, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma_fp32_out(const void *input, const void *weight, const void *bias, void *output, const int rows,
        const int columns, const int inner, const hipStream_t stream) {
    return linear_fast_fp32_out(input, weight, bias, output, rows, columns, inner, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_supported() { return 0; }

extern "C" ROCMKERNELS_EXPORT int linear_act_bf16_wmma(const void *, const void *, const void *, void *, const int, const int, const int,
        const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma(const void *, const void *, const void *, void *, const int, const int, const int,
        const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_act_bf16_wmma_nt(const void *, const void *, const void *, void *, const int, const int, const int,
        const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_nt(const void *, const void *, const void *, void *, const int, const int, const int,
        const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_fp32_out(const void *, const void *, const void *, void *, const int, const int,
        const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_wmma_supported() { return 0; }

#endif
