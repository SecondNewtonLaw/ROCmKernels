#pragma once

#include <ROCmKernels/Common/Error.hpp>
#include <ROCmKernels/Common/Export.hpp>
#include <ROCmKernels/Kernels/Arch.hpp>
#include <ROCmKernels/Kernels/DType.hpp>

#include <hip/hip_runtime.h>

// Operand formats accepted by the extended FP8 entry points.
#define ROCMKERNELS_FP8_E4M3 0
#define ROCMKERNELS_FP8_E5M2 1

// FP8 GEMM on the RDNA4 wave32 WMMA instruction. Inputs and weights are one
// byte per element; the accumulator is fp32. The epilogue applies a per-tensor
// alpha, an optional fp32 bias and optional SiLU, and writes fp16 or fp32.
//
// The plain names take weight[k][column] and E4M3 for both operands; the _nt
// names take weight[column][k] (torch.nn.Linear). The _ex names select each
// operand's format independently (E4M3 or E5M2) and cover the four MMA forms
// the ISA provides. On a build that is not RDNA4 every entry point returns
// hipErrorNotSupported and linear_fp8_wmma_supported() returns 0.
extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma(const void *input, const void *weight, const float *bias, void *output, int rows,
        int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_nt(const void *input, const void *weight, const float *bias, void *output, int rows,
        int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_ex(const void *input, const void *weight, const float *bias, void *output, int rows,
        int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, int inputFormat, int weightFormat,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_ex_nt(const void *input, const void *weight, const float *bias, void *output, int rows,
        int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, int inputFormat, int weightFormat,
        hipStream_t stream);

/// 1 when this build can run the fp8 WMMA kernels on the current device.
extern "C" ROCMKERNELS_EXPORT int linear_fp8_wmma_supported();

namespace ROCmKernels::Kernels {
    /// True when the fp8 WMMA path is usable right now.
    [[nodiscard]] inline bool LinearFp8WmmaSupported() { return linear_fp8_wmma_supported() != 0; }

    /// output = silu(outputDtype(alpha * sum_k a[r][k] * b[k][c] + bias[c])) when activate is set.
    inline void LinearFp8Wmma(const void *input, const void *weight, const float *bias, void *output, const int rows, const int columns,
            const int inner, const float alpha, const DType outputDtype, const bool activate, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_fp8_wmma(input, weight, bias, output, rows, columns, inner, alpha, outputDtype, activate ? 1 : 0,
                stream));
    }

    /// Same with weight[column][k], the torch.nn.Linear layout.
    inline void LinearFp8WmmaNT(const void *input, const void *weight, const float *bias, void *output, const int rows, const int columns,
            const int inner, const float alpha, const DType outputDtype, const bool activate, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_fp8_wmma_nt(input, weight, bias, output, rows, columns, inner, alpha, outputDtype, activate ? 1 : 0,
                stream));
    }

    /// Mixed-format variant: each operand is ROCMKERNELS_FP8_E4M3 or ROCMKERNELS_FP8_E5M2.
    inline void LinearFp8WmmaEx(const void *input, const void *weight, const float *bias, void *output, const int rows, const int columns,
            const int inner, const float alpha, const DType outputDtype, const bool activate, const int inputFormat, const int weightFormat,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_fp8_wmma_ex(input, weight, bias, output, rows, columns, inner, alpha, outputDtype, activate ? 1 : 0,
                inputFormat, weightFormat, stream));
    }

    /// Same with weight[column][k].
    inline void LinearFp8WmmaExNT(const void *input, const void *weight, const float *bias, void *output, const int rows,
            const int columns, const int inner, const float alpha, const DType outputDtype, const bool activate, const int inputFormat,
            const int weightFormat, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_fp8_wmma_ex_nt(input, weight, bias, output, rows, columns, inner, alpha, outputDtype, activate ? 1 : 0,
                inputFormat, weightFormat, stream));
    }
} // namespace ROCmKernels::Kernels
