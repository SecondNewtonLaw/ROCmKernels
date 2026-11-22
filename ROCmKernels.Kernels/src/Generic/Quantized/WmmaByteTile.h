#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Shared staging for the one-byte WMMA operands (int8 and fp8). Both formats
// use the same 16x16x16 shape on RDNA4: eight elements per lane, which is two
// VGPRs and one 8-byte LDS load. The tile geometry matches the fp16 kernel so
// the three families stay comparable.
namespace ROCmKernels::Kernels::WmmaByteTile {
    constexpr int kBlockRows = 64;
    constexpr int kBlockColumns = 64;
    constexpr int kKTile = 64;
    constexpr int kThreads = 256;
    constexpr int kWarpRows = 16;
    constexpr int kWarpColumns = 32;
    constexpr int kAccumulators = kWarpColumns / 16;
    // 80-byte pitch: row starts stay 16-byte aligned for the vector copies,
    // and 8-byte fragment loads stay aligned too.
    constexpr int kPitch = kKTile + 16;
    constexpr int kVectorElements = 16;
    constexpr int kChunksPerRow = kKTile / kVectorElements;

    __device__ __forceinline__ bool Vectorizable(const void *pointer, const int stride) {
        const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(pointer);
        return (address & 15) == 0 && stride % kVectorElements == 0;
    }

    // Execution-only barrier with the LDS store wait. __syncthreads() also
    // invalidates the non-coherent caches on gfx12, which dominates the K loop.
    __device__ __forceinline__ void Barrier() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier();
    }

    // Row-major tile: source[row][k]. One thread copies one 16-byte chunk.
    template<int TileRows>
    __device__ __forceinline__ void LoadRowMajorTile(std::uint8_t (*tile)[kPitch], const std::uint8_t *source, const int rowBase,
            const int kBase, const int rows, const int inner, const bool vectorized, const int tid) {
        if (vectorized) {
            for (int index = tid; index < TileRows * kChunksPerRow; index += kThreads) {
                const int row = index / kChunksPerRow;
                const int chunk = index % kChunksPerRow;
                const int globalRow = rowBase + row;
                const int k = kBase + chunk * kVectorElements;

                if (globalRow < rows && k + kVectorElements <= inner) {
                    *reinterpret_cast<uint4 *>(&tile[row][chunk * kVectorElements]) =
                            *reinterpret_cast<const uint4 *>(source + static_cast<std::size_t>(globalRow) * inner + k);
                    continue;
                }

#pragma unroll
                for (int element = 0; element < kVectorElements; ++element) {
                    const bool valid = globalRow < rows && k + element < inner;
                    tile[row][chunk * kVectorElements + element] = valid
                            ? source[static_cast<std::size_t>(globalRow) * inner + k + element]
                            : std::uint8_t(0);
                }
            }
            return;
        }

        for (int index = tid; index < TileRows * kKTile; index += kThreads) {
            const int row = index / kKTile;
            const int kOffset = index % kKTile;
            const int globalRow = rowBase + row;
            const int k = kBase + kOffset;
            tile[row][kOffset] = globalRow < rows && k < inner
                    ? source[static_cast<std::size_t>(globalRow) * inner + k]
                    : std::uint8_t(0);
        }
    }

    // Weight stored K-major: weight[k][column]. A thread owns one column and
    // eight consecutive k so the shared store is one 8-byte write.
    __device__ __forceinline__ void LoadColumnMajorTile(std::uint8_t (*tile)[kPitch], const std::uint8_t *weight, const int columnBase,
            const int kBase, const int columns, const int inner, const int tid) {
        for (int index = tid; index < kBlockColumns * (kKTile / 8); index += kThreads) {
            const int column = index % kBlockColumns;
            const int kStart = (index / kBlockColumns) * 8;
            const int globalColumn = columnBase + column;

            union {
                uint2 vector;
                std::uint8_t bytes[8];
            } packed{};

            if (globalColumn < columns && kBase + kStart + 8 <= inner) {
                const std::uint8_t *source = weight + static_cast<std::size_t>(kBase + kStart) * columns + globalColumn;
#pragma unroll
                for (int element = 0; element < 8; ++element) packed.bytes[element] = source[static_cast<std::size_t>(element) * columns];
            } else {
#pragma unroll
                for (int element = 0; element < 8; ++element) {
                    const int k = kBase + kStart + element;
                    packed.bytes[element] = globalColumn < columns && k < inner
                            ? weight[static_cast<std::size_t>(k) * columns + globalColumn]
                            : std::uint8_t(0);
                }
            }
            *reinterpret_cast<uint2 *>(&tile[column][kStart]) = packed.vector;
        }
    }
} // namespace ROCmKernels::Kernels::WmmaByteTile
