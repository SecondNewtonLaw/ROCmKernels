#pragma once

#include <ROCmKernels/Common/Error.hpp>
#include <ROCmKernels/Common/Export.hpp>
#include <ROCmKernels/Kernels/Arch.hpp>
#include <ROCmKernels/Kernels/DType.hpp>

#include <hip/hip_runtime.h>

// Signed int8 GEMM on the RDNA4 wave32 WMMA instruction. Inputs and weights are
// int8, the accumulator is int32. Two epilogues are provided: the raw int32
// result, and a dequantized one that applies a per-tensor alpha and an optional
// fp32 bias, with optional SiLU, writing fp16 or fp32.
//
// The plain names take weight[k][column]; the _nt names take weight[column][k]
// (torch.nn.Linear). On a build that is not RDNA4 every entry point returns
// hipErrorNotSupported and linear_int8_wmma_supported() returns 0.
extern "C" ROCMKERNELS_EXPORT int linear_int8_wmma(const void *input, const void *weight, void *output, int rows, int columns, int inner,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_int8_wmma_nt(const void *input, const void *weight, void *output, int rows, int columns, int inner,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_int8_wmma_dequant(const void *input, const void *weight, const float *bias, void *output, int rows,
        int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_int8_wmma_dequant_nt(const void *input, const void *weight, const float *bias, void *output,
        int rows, int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, hipStream_t stream);

/// 1 when this build can run the int8 WMMA kernels on the current device.
extern "C" ROCMKERNELS_EXPORT int linear_int8_wmma_supported();

namespace ROCmKernels::Kernels {
    /// True when the int8 WMMA path is usable right now.
    [[nodiscard]] inline bool LinearInt8WmmaSupported() { return linear_int8_wmma_supported() != 0; }

    /// output[r][c] = sum_k int8(input[r][k]) * int8(weight[k][c]), written as int32.
    inline void LinearInt8Wmma(const void *input, const void *weight, void *output, const int rows, const int columns, const int inner,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int8_wmma(input, weight, output, rows, columns, inner, stream));
    }

    /// Same with weight[column][k], the torch.nn.Linear layout.
    inline void LinearInt8WmmaNT(const void *input, const void *weight, void *output, const int rows, const int columns, const int inner,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int8_wmma_nt(input, weight, output, rows, columns, inner, stream));
    }

    /// output = silu(outputDtype(alpha * accumulator + bias[c])) when activate is set.
    inline void LinearInt8WmmaDequant(const void *input, const void *weight, const float *bias, void *output, const int rows,
            const int columns, const int inner, const float alpha, const DType outputDtype, const bool activate,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int8_wmma_dequant(input, weight, bias, output, rows, columns, inner, alpha, outputDtype,
                activate ? 1 : 0, stream));
    }

    /// Same with weight[column][k].
    inline void LinearInt8WmmaDequantNT(const void *input, const void *weight, const float *bias, void *output, const int rows,
            const int columns, const int inner, const float alpha, const DType outputDtype, const bool activate,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int8_wmma_dequant_nt(input, weight, bias, output, rows, columns, inner, alpha, outputDtype,
                activate ? 1 : 0, stream));
    }
} // namespace ROCmKernels::Kernels
