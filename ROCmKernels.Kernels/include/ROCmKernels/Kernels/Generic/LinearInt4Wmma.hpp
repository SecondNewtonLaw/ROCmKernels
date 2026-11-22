#pragma once

#include <ROCmKernels/Common/Error.hpp>
#include <ROCmKernels/Common/Export.hpp>
#include <ROCmKernels/Kernels/Arch.hpp>
#include <ROCmKernels/Kernels/DType.hpp>

#include <hip/hip_runtime.h>

// Signed int4 GEMM on the RDNA4 wave32 WMMA instruction. Operands are packed
// two per byte along the fastest dimension (low nibble first), the accumulator
// is int32. `inner` counts int4 elements and must be even; the K-major weight
// layout additionally requires an even column count because its rows are packed
// along the column axis.
//
// Two epilogues: the raw int32 result, and a dequantized one with a per-tensor
// alpha, optional fp32 bias and optional SiLU, writing fp16 or fp32. The plain
// names take weight[k][column]; the _nt names take weight[column][k]. On a
// build that is not RDNA4 every entry point returns hipErrorNotSupported.
extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma(const void *input, const void *weight, void *output, int rows, int columns, int inner,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_nt(const void *input, const void *weight, void *output, int rows, int columns, int inner,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_dequant(const void *input, const void *weight, const float *bias, void *output, int rows,
        int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_dequant_nt(const void *input, const void *weight, const float *bias, void *output,
        int rows, int columns, int inner, float alpha, ROCmKernels::Kernels::DType outputDtype, int activate, hipStream_t stream);

/// 1 when this build can run the int4 WMMA kernels on the current device.
extern "C" ROCMKERNELS_EXPORT int linear_int4_wmma_supported();

namespace ROCmKernels::Kernels {
    /// True when the int4 WMMA path is usable right now.
    [[nodiscard]] inline bool LinearInt4WmmaSupported() { return linear_int4_wmma_supported() != 0; }

    /// output[r][c] = sum_k int4(input[r][k]) * int4(weight[k][c]), written as int32.
    inline void LinearInt4Wmma(const void *input, const void *weight, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int4_wmma(input, weight, output, rows, columns, inner, stream));
    }

    /// Same with weight[column][k], the torch.nn.Linear layout.
    inline void LinearInt4WmmaNT(const void *input, const void *weight, void *output, const int rows, const int columns,
            const int inner, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int4_wmma_nt(input, weight, output, rows, columns, inner, stream));
    }

    /// output = silu(outputDtype(alpha * accumulator + bias[c])) when activate is set.
    inline void LinearInt4WmmaDequant(const void *input, const void *weight, const float *bias, void *output, const int rows,
            const int columns, const int inner, const float alpha, const DType outputDtype, const bool activate,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int4_wmma_dequant(input, weight, bias, output, rows, columns, inner, alpha, outputDtype,
                activate ? 1 : 0, stream));
    }

    /// Same with weight[column][k].
    inline void LinearInt4WmmaDequantNT(const void *input, const void *weight, const float *bias, void *output, const int rows,
            const int columns, const int inner, const float alpha, const DType outputDtype, const bool activate,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(linear_int4_wmma_dequant_nt(input, weight, bias, output, rows, columns, inner, alpha, outputDtype,
                activate ? 1 : 0, stream));
    }
} // namespace ROCmKernels::Kernels
