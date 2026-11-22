#pragma once

#include <ROCmKernels/Common/Error.hpp>
#include <ROCmKernels/Common/Export.hpp>
#include <ROCmKernels/Kernels/Arch.hpp>
#include <ROCmKernels/Kernels/DType.hpp>

#include <hip/hip_runtime.h>

// BF16 GEMM built on the RDNA4 wave32 WMMA instruction, sharing the fp16
// kernel's tiling and epilogue. Inputs, weights and bias are bf16 (one
// unsigned short each), the accumulator is fp32, and the output is bf16 unless
// the name says fp32_out.
//
// The plain names take weight[k][column]; the _nt names take weight[column][k]
// (torch.nn.Linear). On a build that is not RDNA4 every entry point returns
// hipErrorNotSupported and linear_bf16_wmma_supported() returns 0.
extern "C" ROCMKERNELS_EXPORT int linear_act_bf16_wmma(const void *input, const void *weight, const void *bias, void *output, int rows,
        int columns, int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma(const void *input, const void *weight, const void *bias, void *output, int rows,
        int columns, int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_act_bf16_wmma_nt(const void *input, const void *weight, const void *bias, void *output, int rows,
        int columns, int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_nt(const void *input, const void *weight, const void *bias, void *output, int rows,
        int columns, int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_fp32_out(const void *input, const void *weight, const void *bias, void *output, int rows,
        int columns, int inner, hipStream_t stream);

/// 1 when this build can run the bf16 WMMA kernels on the current device.
extern "C" ROCMKERNELS_EXPORT int linear_bf16_wmma_supported();

namespace ROCmKernels::Kernels {
    /// True when the bf16 WMMA path is usable right now.
    [[nodiscard]] inline bool LinearBf16WmmaSupported() { return linear_bf16_wmma_supported() != 0; }

    /// output[r][c] = silu(sum_k input[r][k] * weight[k][c] + bias[c]); bias may be null.
    inline void LinearActBf16Wmma(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_act_bf16_wmma(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// output[r][c] = sum_k input[r][k] * weight[k][c] + bias[c].
    inline void LinearBf16Wmma(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_bf16_wmma(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// Same as LinearActBf16Wmma with weight[column][k], the torch.nn.Linear layout.
    inline void LinearActBf16WmmaNT(const void *input, const void *weight, const void *bias, void *output, const int rows,
            const int columns, const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_act_bf16_wmma_nt(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// Same as LinearBf16Wmma with weight[column][k], the torch.nn.Linear layout.
    inline void LinearBf16WmmaNT(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_bf16_wmma_nt(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// bf16 in and fp32 out, weight[k][column]; used for weight gradients.
    inline void LinearBf16WmmaFp32Out(const void *input, const void *weight, const void *bias, void *output, const int rows,
            const int columns, const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_bf16_wmma_fp32_out(input, weight, bias, output, rows, columns, inner, stream));
    }
} // namespace ROCmKernels::Kernels
