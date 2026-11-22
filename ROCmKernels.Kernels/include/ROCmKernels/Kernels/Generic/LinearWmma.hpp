#pragma once

#include <ROCmKernels/Common/Error.hpp>
#include <ROCmKernels/Common/Export.hpp>
#include <ROCmKernels/Kernels/Arch.hpp>
#include <ROCmKernels/Kernels/DType.hpp>

#include <hip/hip_runtime.h>

// RDNA4 fp16 GEMM built on the wave32 WMMA instruction. Same layouts as the
// linear_* family: the plain names take weight[k][column], the _nt names take
// weight[column][k] (torch.nn.Linear). Inputs and weights are fp16, the
// accumulator is fp32, and the output is fp16 unless the name says fp32_out.
//
// On a build that is not RDNA4 the entry points forward to the vector kernels,
// so callers can use the same symbol on every supported GPU.
extern "C" ROCMKERNELS_EXPORT int linear_act_wmma(const void *input, const void *weight, const void *bias, void *output, int rows, int columns,
        int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_wmma(const void *input, const void *weight, const void *bias, void *output, int rows, int columns,
        int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_act_wmma_nt(const void *input, const void *weight, const void *bias, void *output, int rows, int columns,
        int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_wmma_nt(const void *input, const void *weight, const void *bias, void *output, int rows, int columns,
        int inner, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_wmma_fp32_out(const void *input, const void *weight, const void *bias, void *output, int rows,
        int columns, int inner, hipStream_t stream);

/// 1 when this build can run the WMMA kernels on the current device.
extern "C" ROCMKERNELS_EXPORT int linear_wmma_supported();

namespace ROCmKernels::Kernels {
    /// True when the WMMA path is usable right now.
    [[nodiscard]] inline bool LinearWmmaSupported() { return linear_wmma_supported() != 0; }

    /// output[r][c] = silu(sum_k input[r][k] * weight[k][c] + bias[c]); bias may be null.
    inline void LinearActWmma(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_act_wmma(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// output[r][c] = sum_k input[r][k] * weight[k][c] + bias[c].
    inline void LinearWmma(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_wmma(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// Same as LinearActWmma with weight[column][k], the torch.nn.Linear layout.
    inline void LinearActWmmaNT(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_act_wmma_nt(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// Same as LinearWmma with weight[column][k], the torch.nn.Linear layout.
    inline void LinearWmmaNT(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_wmma_nt(input, weight, bias, output, rows, columns, inner, stream));
    }

    /// fp16 in and fp32 out, weight[k][column]; used for weight gradients.
    inline void LinearWmmaFp32Out(const void *input, const void *weight, const void *bias, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_wmma_fp32_out(input, weight, bias, output, rows, columns, inner, stream));
    }
} // namespace ROCmKernels::Kernels
