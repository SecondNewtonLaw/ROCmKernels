#include <ROCmKernels/Kernels/Generic/LinearFp8Wmma.hpp>

#include "WmmaByteTile.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#if ROCMKERNELS_HAS_WMMA

namespace {
    using ROCmKernels::Kernels::DType;
    using ROCmKernels::Kernels::WmmaByteTile::Barrier;
    using ROCmKernels::Kernels::WmmaByteTile::kAccumulators;
    using ROCmKernels::Kernels::WmmaByteTile::kBlockColumns;
    using ROCmKernels::Kernels::WmmaByteTile::kBlockRows;
    using ROCmKernels::Kernels::WmmaByteTile::kKTile;
    using ROCmKernels::Kernels::WmmaByteTile::kPitch;
    using ROCmKernels::Kernels::WmmaByteTile::kThreads;
    using ROCmKernels::Kernels::WmmaByteTile::kWarpColumns;
    using ROCmKernels::Kernels::WmmaByteTile::kWarpRows;
    using ROCmKernels::Kernels::WmmaByteTile::LoadColumnMajorTile;
    using ROCmKernels::Kernels::WmmaByteTile::LoadRowMajorTile;
    using ROCmKernels::Kernels::WmmaByteTile::Vectorizable;

    typedef int Int2 __attribute__((ext_vector_type(2)));
    typedef float Float8 __attribute__((ext_vector_type(8)));

    __device__ __forceinline__ float silu(const float value) {
        return value / (1.0f + __expf(-value));
    }

    // The ISA has four FP8 MMA forms; the two operand formats are selected at
    // compile time from the host-side format codes.
    template<int InputFormat, int WeightFormat>
    __device__ __forceinline__ Float8 WmmaFp8(const Int2 a, const Int2 b, const Float8 accumulator) {
        if constexpr (InputFormat == 0 && WeightFormat == 0) {
            return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, accumulator);
        } else if constexpr (InputFormat == 0 && WeightFormat == 1) {
            return __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(a, b, accumulator);
        } else if constexpr (InputFormat == 1 && WeightFormat == 0) {
            return __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(a, b, accumulator);
        } else {
            return __builtin_amdgcn_wmma_f32_16x16x16_bf8_bf8_w32_gfx12(a, b, accumulator);
        }
    }

    template<bool Transposed, bool FloatOut, bool Activate, int InputFormat, int WeightFormat>
    __global__ __launch_bounds__(kThreads, 2) void linear_fp8_wmma_kernel(const std::uint8_t *input, const std::uint8_t *weight,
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

        Float8 accumulators[kAccumulators] = {};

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
            for (int ki = 0; ki < kKTile; ki += 16) {
                const int kOffset = ki + 8 * (lane >> 4);
                const Int2 a = *reinterpret_cast<const Int2 *>(&tileA[fragmentRow][kOffset]);
#pragma unroll
                for (int accumulator = 0; accumulator < kAccumulators; ++accumulator) {
                    const int fragmentColumn = warpColumn + accumulator * 16 + (lane & 15);
                    const Int2 b = *reinterpret_cast<const Int2 *>(&tileB[fragmentColumn][kOffset]);
                    accumulators[accumulator] = WmmaFp8<InputFormat, WeightFormat>(a, b, accumulators[accumulator]);
                }
            }
            Barrier();
        }

        const int laneColumn = lane & 15;
        const int laneRow = (lane >> 4) * 8;
        float *floatOutput = static_cast<float *>(output);
        __half *halfOutput = reinterpret_cast<__half *>(output);

#pragma unroll
        for (int accumulator = 0; accumulator < kAccumulators; ++accumulator) {
            const int column = columnBase + warpColumn + accumulator * 16 + laneColumn;
            if (column >= columns) continue;
            const float biasValue = bias != nullptr ? bias[column] : 0.0f;

#pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int row = rowBase + warpRow + laneRow + element;
                if (row >= rows) continue;
                const float scaled = alpha * accumulators[accumulator][element] + biasValue;
                const float result = Activate ? silu(scaled) : scaled;
                const std::size_t index = static_cast<std::size_t>(row) * columns + column;
                if constexpr (FloatOut) floatOutput[index] = result;
                else halfOutput[index] = __float2half_rn(result);
            }
        }
    }

    template<bool Transposed, bool FloatOut, bool Activate, int InputFormat, int WeightFormat>
    int Launch(const void *input, const void *weight, const float *bias, void *output, const int rows, const int columns, const int inner,
            const float alpha, const hipStream_t stream) {
        const dim3 grid((columns + kBlockColumns - 1) / kBlockColumns, (rows + kBlockRows - 1) / kBlockRows);
        hipLaunchKernelGGL((linear_fp8_wmma_kernel<Transposed, FloatOut, Activate, InputFormat, WeightFormat>), grid, dim3(kThreads), 0,
                stream, static_cast<const std::uint8_t *>(input), static_cast<const std::uint8_t *>(weight), bias, output, rows, columns,
                inner, alpha);
        return hipGetLastError();
    }

    bool Valid(const void *input, const void *weight, const void *output, const int rows, const int columns, const int inner) {
        return input != nullptr && weight != nullptr && output != nullptr && rows > 0 && columns > 0 && inner > 0;
    }

    bool ValidFormats(const int inputFormat, const int weightFormat) {
        return (inputFormat == ROCMKERNELS_FP8_E4M3 || inputFormat == ROCMKERNELS_FP8_E5M2) &&
               (weightFormat == ROCMKERNELS_FP8_E4M3 || weightFormat == ROCMKERNELS_FP8_E5M2);
    }

    template<bool Transposed, bool FloatOut, bool Activate>
    int LaunchFormats(const int inputFormat, const int weightFormat, const void *input, const void *weight, const float *bias, void *output,
            const int rows, const int columns, const int inner, const float alpha, const hipStream_t stream) {
        if (inputFormat == ROCMKERNELS_FP8_E4M3) {
            if (weightFormat == ROCMKERNELS_FP8_E4M3) {
                return Launch<Transposed, FloatOut, Activate, 0, 0>(input, weight, bias, output, rows, columns, inner, alpha, stream);
            }
            return Launch<Transposed, FloatOut, Activate, 0, 1>(input, weight, bias, output, rows, columns, inner, alpha, stream);
        }
        if (weightFormat == ROCMKERNELS_FP8_E4M3) {
            return Launch<Transposed, FloatOut, Activate, 1, 0>(input, weight, bias, output, rows, columns, inner, alpha, stream);
        }
        return Launch<Transposed, FloatOut, Activate, 1, 1>(input, weight, bias, output, rows, columns, inner, alpha, stream);
    }

    template<bool Transposed>
    int LaunchDequant(const int inputFormat, const int weightFormat, const void *input, const void *weight, const float *bias, void *output,
            const int rows, const int columns, const int inner, const float alpha, const DType outputDtype, const bool activate,
            const hipStream_t stream) {
        if (outputDtype == DType::Float32) {
            return activate
                    ? LaunchFormats<Transposed, true, true>(inputFormat, weightFormat, input, weight, bias, output, rows, columns, inner,
                              alpha, stream)
                    : LaunchFormats<Transposed, true, false>(inputFormat, weightFormat, input, weight, bias, output, rows, columns, inner,
                              alpha, stream);
        }
        return activate
                ? LaunchFormats<Transposed, false, true>(inputFormat, weightFormat, input, weight, bias, output, rows, columns, inner, alpha,
                          stream)
                : LaunchFormats<Transposed, false, false>(inputFormat, weightFormat, input, weight, bias, output, rows, columns, inner, alpha,
                          stream);
    }
} // namespace

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma(const void *input, const void *weight, const float *bias, void *output, const int rows,
        const int columns, const int inner, const float alpha, const DType outputDtype, const int activate, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    if (outputDtype != DType::Float32 && outputDtype != DType::Float16) return hipErrorInvalidValue;
    return LaunchDequant<false>(ROCMKERNELS_FP8_E4M3, ROCMKERNELS_FP8_E4M3, input, weight, bias, output, rows, columns, inner, alpha,
            outputDtype, activate != 0, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_nt(const void *input, const void *weight, const float *bias, void *output,
        const int rows, const int columns, const int inner, const float alpha, const DType outputDtype, const int activate,
        const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner)) return hipErrorInvalidValue;
    if (outputDtype != DType::Float32 && outputDtype != DType::Float16) return hipErrorInvalidValue;
    return LaunchDequant<true>(ROCMKERNELS_FP8_E4M3, ROCMKERNELS_FP8_E4M3, input, weight, bias, output, rows, columns, inner, alpha,
            outputDtype, activate != 0, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_ex(const void *input, const void *weight, const float *bias, void *output, const int rows,
        const int columns, const int inner, const float alpha, const DType outputDtype, const int activate, const int inputFormat,
        const int weightFormat, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner) || !ValidFormats(inputFormat, weightFormat)) return hipErrorInvalidValue;
    if (outputDtype != DType::Float32 && outputDtype != DType::Float16) return hipErrorInvalidValue;
    return LaunchDequant<false>(inputFormat, weightFormat, input, weight, bias, output, rows, columns, inner, alpha, outputDtype,
            activate != 0, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_ex_nt(const void *input, const void *weight, const float *bias, void *output,
        const int rows, const int columns, const int inner, const float alpha, const DType outputDtype, const int activate,
        const int inputFormat, const int weightFormat, const hipStream_t stream) {
    if (!Valid(input, weight, output, rows, columns, inner) || !ValidFormats(inputFormat, weightFormat)) return hipErrorInvalidValue;
    if (outputDtype != DType::Float32 && outputDtype != DType::Float16) return hipErrorInvalidValue;
    return LaunchDequant<true>(inputFormat, weightFormat, input, weight, bias, output, rows, columns, inner, alpha, outputDtype,
            activate != 0, stream);
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_supported() { return ROCmKernels::Kernels::IsRdna4() ? 1 : 0; }

#else

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma(const void *, const void *, const float *, void *, const int, const int, const int,
        const float, const ROCmKernels::Kernels::DType, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_nt(const void *, const void *, const float *, void *, const int, const int, const int,
        const float, const ROCmKernels::Kernels::DType, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_ex(const void *, const void *, const float *, void *, const int, const int, const int,
        const float, const ROCmKernels::Kernels::DType, const int, const int, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_ex_nt(const void *, const void *, const float *, void *, const int, const int, const int,
        const float, const ROCmKernels::Kernels::DType, const int, const int, const int, const hipStream_t) {
    return hipErrorNotSupported;
}

extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_supported() { return 0; }

#endif
