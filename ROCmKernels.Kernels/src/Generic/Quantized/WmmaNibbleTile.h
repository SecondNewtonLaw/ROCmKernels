#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Staging for packed int4 WMMA operands. Elements are packed two per byte along
// the fastest dimension, low nibble first. A 16x16x16 iu4 fragment is eight
// nibbles per lane, four bytes.
namespace ROCmKernels::Kernels::WmmaNibbleTile {
    constexpr int kBlockRows = 64;
    constexpr int kBlockColumns = 64;
    constexpr int kKTile = 64;
    constexpr int kThreads = 256;
    constexpr int kWarpRows = 16;
    constexpr int kWarpColumns = 32;
    constexpr int kAccumulators = kWarpColumns / 16;
    constexpr int kBytesPerRow = kKTile / 2;
    // 40-byte pitch: rows stay four-byte aligned for the fragment loads.
    constexpr int kPitch = kBytesPerRow + 8;
    constexpr int kVectorBytes = 8;
    constexpr int kChunks = kBytesPerRow / kVectorBytes;
    constexpr int kNibblesPerChunk = kVectorBytes * 2;

    __device__ __forceinline__ bool Vectorizable(const void *pointer, const int stride) {
        const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(pointer);
        return (address & (kVectorBytes - 1)) == 0 && stride % kNibblesPerChunk == 0;
    }

    __device__ __forceinline__ void Barrier() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier();
    }

    __device__ __forceinline__ std::uint8_t GetNibble(const std::uint8_t *source, const std::size_t element) {
        return static_cast<std::uint8_t>((source[element >> 1] >> ((element & 1) * 4)) & 0xF);
    }

    __device__ __forceinline__ void SetNibble(std::uint8_t *destination, const int element, const std::uint8_t value) {
        const int shift = (element & 1) * 4;
        std::uint8_t &byte = destination[element >> 1];
        byte = static_cast<std::uint8_t>((byte & (0xF << (4 - shift))) | ((value & 0xF) << shift));
    }

    // Row-major packed source, [row][k] with two elements per byte. `inner` is
    // in elements and must be even.
    template<int TileRows>
    __device__ __forceinline__ void LoadRowMajorTile(std::uint8_t (*tile)[kPitch], const std::uint8_t *source, const int rowBase,
            const int kBase, const int rows, const int inner, const bool vectorized, const int tid) {
        if (vectorized) {
            for (int index = tid; index < TileRows * kChunks; index += kThreads) {
                const int row = index / kChunks;
                const int chunk = index % kChunks;
                const int globalRow = rowBase + row;
                const int k = kBase + chunk * kNibblesPerChunk;

                if (globalRow < rows && k + kNibblesPerChunk <= inner) {
                    const std::uint8_t *sourceRow = source + static_cast<std::size_t>(globalRow) * (inner / 2) + k / 2;
                    *reinterpret_cast<uint2 *>(&tile[row][chunk * kVectorBytes]) = *reinterpret_cast<const uint2 *>(sourceRow);
                } else {
#pragma unroll
                    for (int element = 0; element < kNibblesPerChunk; ++element) {
                        const bool valid = globalRow < rows && k + element < inner;
                        const std::uint8_t value = valid
                                ? GetNibble(source + static_cast<std::size_t>(globalRow) * (inner / 2), k + element)
                                : 0;
                        SetNibble(&tile[row][0], chunk * kNibblesPerChunk + element, value);
                    }
                }
            }
            return;
        }

        // Bytes, not nibbles: two adjacent elements share a byte, and writing
        // them separately would let two threads read-modify-write the same byte.
        constexpr int kBytesPerTileRow = kKTile / 2;
        for (int index = tid; index < TileRows * kBytesPerTileRow; index += kThreads) {
            const int row = index / kBytesPerTileRow;
            const int byteIndex = index % kBytesPerTileRow;
            const int globalRow = rowBase + row;
            const std::uint8_t *sourceRow = source + static_cast<std::size_t>(globalRow) * (inner / 2);

            std::uint8_t packed = 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = kBase + byteIndex * 2 + half;
                const std::uint8_t value = globalRow < rows && k < inner ? GetNibble(sourceRow, k) : 0;
                packed = static_cast<std::uint8_t>(packed | (value << (half * 4)));
            }
            tile[row][byteIndex] = packed;
        }
    }

    // Weight stored K-major, weight[k][column] with columns packed along k per
    // row. One thread owns a column and eight consecutive k; the eight nibbles
    // live in four different rows, so they are gathered one at a time.
    __device__ __forceinline__ void LoadColumnMajorTile(std::uint8_t (*tile)[kPitch], const std::uint8_t *weight, const int columnBase,
            const int kBase, const int columns, const int inner, const int tid) {
        for (int index = tid; index < kBlockColumns * (kKTile / 8); index += kThreads) {
            const int column = index % kBlockColumns;
            const int kStart = (index / kBlockColumns) * 8;
            const int globalColumn = columnBase + column;

            std::uint8_t packed[4] = {};
#pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int k = kBase + kStart + element;
                const std::uint8_t value = globalColumn < columns && k < inner
                        ? GetNibble(weight + static_cast<std::size_t>(k) * (columns / 2), globalColumn)
                        : 0;
                if ((element & 1) == 0) packed[element >> 1] = value;
                else packed[element >> 1] = static_cast<std::uint8_t>(packed[element >> 1] | (value << 4));
            }
            *reinterpret_cast<std::uint32_t *>(&tile[column][kStart / 2]) = *reinterpret_cast<const std::uint32_t *>(packed);
        }
    }
} // namespace ROCmKernels::Kernels::WmmaNibbleTile
