#include <ROCmKernels/Kernels/Generic/LinearInt4Wmma.hpp>

#include "WmmaNibbleTile.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#if ROCMKERNELS_HAS_WMMA

namespace {
    using ROCmKernels::Kernels::DType;
    using ROCmKernels::Kernels::WmmaNibbleTile::Barrier;
    using ROCmKernels::Kernels::WmmaNibbleTile::kAccumulators;
    using ROCmKernels::Kernels::WmmaNibbleTile::kBlockColumns;
    using ROCmKernels::Kernels::WmmaNibbleTile::kBlockRows;
    using ROCmKernels::Kernels::WmmaNibbleTile::kKTile;
    using ROCmKernels::Kernels::WmmaNibbleTile::kPitch;
    using ROCmKernels::Kernels::WmmaNibbleTile::kThreads;
    using ROCmKernels::Kernels::WmmaNibbleTile::kWarpColumns;
    using ROCmKernels::Kernels::WmmaNibbleTile::kWarpRows;
    using ROCmKernels::Kernels::WmmaNibbleTile::LoadColumnMajorTile;
    using ROCmKernels::Kernels::WmmaNibbleTile::LoadRowMajorTile;
    using ROCmKernels::Kernels::WmmaNibbleTile::Vectorizable;

    typedef int Int2 __attribute__((ext_vector_type(2)));
    typedef int Int8Vector __attribute__((ext_vector_type(8)));

    __device__ __forceinline__ float silu(const float value) {
        return value / (1.0f + __expf(-value));
    }

    // Signed int4 times signed int4 over a K=32 strip, int32 accumulator, no
    // clamping. Each lane holds sixteen nibbles, so the K=32 form does twice
    // the work of the K=16 one per instruction.
    __device__ __forceinline__ Int8Vector WmmaInt4(const Int2 a, const Int2 b, const Int8Vector accumulator) {
        return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, accumulator, false);
    }

    template<bool Transposed, bool Dequant, bool FloatOut, bool Activate>
    __global__ __launch_bounds__(kThreads, 2) void linear_int4_wmma_kernel(const std::uint8_t *input, const std::uint8_t *weight,
            const float *bias, void *output, const int rows, const int columns, const int inner, const float alpha) {
        __shared__ __align__(16) std::uint8_t tileA[kBlockRows][kPitch];
        __shared__ __align__(16) std::uint8_t tileB[kBlockColumns][kPitch];

        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warpRow = (warp / 2) * kWarpRows;
        const int warpColumn = (warp % 2) * kWarpColumns;

        const int rowBase = blockIdx.y * kBlockRows;
        const int columnBase = blockIdx.x * kBlockColumns;
        const bool vectorizedInput = Vectorizable(input, inner);
        const bool vectorizedWeight = Vectorizable(weight, Transposed ? inner : columns);

        Int8Vector accumulators[kAccumulators] = {};

        for (int kBase = 0; kBase < inner; kBase += kKTile) {
            LoadRowMajorTile<kBlockRows>(tileA, input, rowBase, kBase, rows, inner, vectorizedInput, tid);
            if constexpr (Transposed) {
                LoadRowMajorTile<kBlockColumns>(tileB, weight, columnBase, kBase, columns, inner, vectorizedWeight, tid);
            } else {
                LoadColumnMajorTile(tileB, weight, columnBase, kBase, columns, inner, tid);
            }
            Barrier();

            const int fragmentRow = warpRow + (lane & 15);
#pragma unroll
            for (int ki = 0; ki < kKTile; ki += 32) {
                const int kOffset = ki + 16 * (lane >> 4);
                const Int2 a = *reinterpret_cast<const Int2 *>(&tileA[fragmentRow][kOffset / 2]);
#pragma unroll
                for (int accumulator = 0; accumulator < kAccumulators; ++accumulator) {
                    const int fragmentColumn = warpColumn + accumulator * 16 + (lane & 15);
                    const Int2 b = *reinterpret_cast<const Int2 *>(&tileB[fragmentColumn][kOffset / 2]);
                    accumulators[accumulator] = WmmaInt4(a, b, accumulators[accumulator]);
                }
            }
            Barrier();
        }

        const int laneColumn = lane & 15;
        const int laneRow = (lane >> 4) * 8;
        std::int32_t *intOutput = static_cast<std::int32_t *>(output);
        float *floatOutput = static_cast<float *>(output);
        __half *halfOutput = reinterpret_cast<__half *>(output);

#pragma unroll
        for (int accumulator = 0; accumulator < kAccumulators; ++accumulator) {
            const int column = columnBase + warpColumn + accumulator * 16 + laneColumn;
            if (column >= columns) continue;
            const float biasValue = Dequant && bias != nullptr ? bias[column] : 0.0f;

#pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int row = rowBase + warpRow + laneRow + element;
                if (row >= rows) continue;
                const std::size_t index = static_cast<std::size_t>(row) * columns + column;
                const std::int32_t value = accumulators[accumulator][element];

                if constexpr (Dequant) {
                    const float scaled = alpha * static_cast<float>(value) + biasValue;
                    const float result = Activate ? silu(scaled) : scaled;
                    if constexpr (FloatOut) floatOutput[index] = result;
                    else halfOutput[index] = __float2half_rn(result);
                } else {
                    intOutput[index] = value;
                }
            }
        }
    }

    template<bool Transposed, bool Dequant, bool FloatOut, bool Activate>
    int Launch(const void *input, const void *weight, const float *bias, void *output, const int rows, const int columns, const int inner,
            const float alpha, const hipStream_t stream) {
        const dim3 grid((columns + kBlockColumns - 1) / kBlockColumns, (rows + kBlockRows - 1) / kBlockRows);
        hipLaunchKernelGGL((linear_int4_wmma_kernel<Transposed, Dequant, FloatOut, Activate>), grid, dim3(kThreads), 0, stream,
                static_cast<const std::uint8_t *>(input), static_cast<const std::uint8_t *>(weight), bias, output, rows, columns, inner,
                alpha);
        return hipGetLastError();
    }

    bool Valid(const void *input, const void *weight, const void *output, const int rows, const int columns, const int inner) {
        if (input == nullptr || weight == nullptr || output == nullptr || rows <= 0 || columns <= 0 || inner <= 0) return false;
        // Nibbles are packed along the fastest dimension.
        return inner % 2 == 0;
    }

    template<bool Transposed>
    int LaunchDequant(const void *input, const void *weight, const float *bias, void *output, const int rows, const int columns,
            const int inner, const float alpha, const DType outputDtype, const bool activate, const hipStream_t stream) {
        if (outputDtype == DType::Float32) {
            return activate ? Launch<Transposed, true, true, true>(input, weight, bias, output, rows, columns, inner, alpha, stream)
                            : Launch<Transposed, true, true, false>(input, weight, bias, output, rows, columns, inner, alpha, stream);
        }
        return activate ? Launch<Transposed, true, false, true>(input, weight, bias, output, rows, columns, inner, alpha, stream)
                        : Launch<Transposed, true, false, false>(input, weight, bias, output, rows, columns, inner, alpha, stream);
    }
} // namespace

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma(const void *input, const void *weight, void *output, const int rows, const int columns,
        const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner) || columns % 2 != 0) return hipErrorInvalidValue;
    return Launch<false, false, false, false>(input, weight, nullptr, output, rows, columns, inner, 1.0f, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_nt(const void *input, const void *weight, void *output, const int rows, const int columns,
        const int inner, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    return Launch<true, false, false, false>(input, weight, nullptr, output, rows, columns, inner, 1.0f, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_dequant(const void *input, const void *weight, const float *bias, void *output,
        const int rows, const int columns, const int inner, const float alpha, const DType outputDtype, const int activate,
        const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner) || columns % 2 != 0) return hipErrorInvalidValue;
    if (outputDtype != DType::Float32 && outputDtype != DType::Float16) return hipErrorInvalidValue;
    return LaunchDequant<false>(input, weight, bias, output, rows, columns, inner, alpha, outputDtype, activate != 0, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_dequant_nt(const void *input, const void *weight, const float *bias, void *output,
        const int rows, const int columns, const int inner, const float alpha, const DType outputDtype, const int activate,
        const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    if (outputDtype != DType::Float32 && outputDtype != DType::Float16) return hipErrorInvalidValue;
    return LaunchDequant<true>(input, weight, bias, output, rows, columns, inner, alpha, outputDtype, activate != 0, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_supported() { return ROCmKernels::Kernels::IsRdna4() ? 1 : 0; }

#else

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma(const void *, const void *, void *, const int, const int, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_nt(const void *, const void *, void *, const int, const int, const int,
        const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_dequant(const void *, const void *, const float *, void *, const int, const int,
        const int, const float, const ROCmKernels::Kernels::DType, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_dequant_nt(const void *, const void *, const float *, void *, const int, const int,
        const int, const float, const ROCmKernels::Kernels::DType, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_supported() { return 0; }

#endif
