#pragma once

#include <ROCmKernels/Common/Error.hpp>
#include <ROCmKernels/Common/Export.hpp>

#include <cstdint>
#include <hip/hip_runtime.h>

extern "C" ROCMKERNELS_EXPORT int muon_fp32_supported(int rows, int columns);
extern "C" ROCMKERNELS_EXPORT int muon_fp32_gram_split(const float *y, const float *gin, float *g, float *partials, const float *sumsq, int count,
        int m, int n, float alpha, float beta, float diag, int mode, int splits, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp32_make_b(const float *a, const float *a2, float *b, int count, int n, float c3, float c4, float c5,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp32_prepare(const std::int64_t *gradients, const std::int64_t *buffers, float *y, int *flags, float *sumsq,
        int count, int rows, int columns, float momentum, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp32_gram(const float *y, const float *gin, float *g, const float *sumsq, int count, int m, int n, float alpha,
        float beta, float diag, int mode, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp32_multiply(const float *y, const float *b, float *out, const float *sumsq, int count, int m, int n, int mode,
        hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp32_apply(const float *y, const float *b, const std::int64_t *params, const int *flags, const float *sumsq, int count,
        int m, int n, int mode, int transposed, float decay_factor, float step, hipStream_t stream);

// Half-precision workspace path. y, the multiply output and the apply input are
// fp16; gradients, momentum, sumsq and the n x n Newton-Schulz matrices stay
// fp32. The two y GEMMs halve their traffic and use v_dot2.
extern "C" ROCMKERNELS_EXPORT int muon_fp16_supported(int rows, int columns);
extern "C" ROCMKERNELS_EXPORT int muon_fp16_prepare(const std::int64_t *gradients, const std::int64_t *buffers, void *y, int *flags, float *sumsq,
        int count, int rows, int columns, float momentum, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp16_gram_split(const void *y, const float *gin, float *g, float *partials, const float *sumsq, int count,
        int m, int n, float alpha, float beta, float diag, int mode, int splits, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp16_multiply(const void *y, const float *b, void *out, const float *sumsq, int count, int m, int n,
        int mode, hipStream_t stream);
extern "C" ROCMKERNELS_EXPORT int muon_fp16_apply(const void *y, const float *b, const std::int64_t *params, const int *flags, const float *sumsq,
        int count, int m, int n, int mode, int transposed, float decay_factor, float step, hipStream_t stream);

namespace ROCmKernels::Kernels {
    /// True when both dimensions are multiples of 128, which every Muon kernel requires.
    inline bool MuonSupported(const int rows, const int columns) { return muon_fp32_supported(rows, columns) != 0; }

    /// Split-K gram. partials holds count * splits * (n / 128)^2 * 128 * 128 floats and is reduced in
    /// a fixed order, so the result is deterministic. splits == 1 falls back to MuonGram.
    /// gin may be non-symmetric; splits must divide m into whole 8-row steps.
    inline void MuonGramSplit(const float *y, const float *gin, float *g, float *partials, const float *sumsq, const int count, const int m,
            const int n, const float alpha, const float beta, const float diag, const bool scaled, const int splits, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp32_gram_split(y, gin, g, partials, sumsq, count, m, n, alpha, beta, diag, scaled ? 1 : 0, splits, stream));
    }

    /// B = c3 * I + c4 * a + c5 * a^2 for count n x n matrices, the Newton-Schulz quintic denominator.
    inline void MuonMakeB(const float *a, const float *a2, float *b, const int count, const int n, const float c3, const float c4, const float c5,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp32_make_b(a, a2, b, count, n, c3, c4, c5, stream));
    }

    /// Momentum update, Nesterov combination and sum of squares for count matrices.
    ///
    /// gradients and buffers hold one device address per matrix. y is count * rows * columns floats.
    inline void MuonPrepare(const std::int64_t *gradients, const std::int64_t *buffers, float *y, int *flags, float *sumsq,
            const int count, const int rows, const int columns, const float momentum, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp32_prepare(gradients, buffers, y, flags, sumsq, count, rows, columns, momentum, stream));
    }

    /// g = scale * y^T y + beta * gin, with the 1 / (Frobenius norm + 1e-7) scale when mode is set.
    inline void MuonGram(const float *y, const float *gin, float *g, const float *sumsq, const int count, const int m, const int n,
            const float alpha, const float beta, const float diag, const bool scaled, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp32_gram(y, gin, g, sumsq, count, m, n, alpha, beta, diag, scaled ? 1 : 0, stream));
    }

    /// out = scale * y @ b.
    inline void MuonMultiply(const float *y, const float *b, float *out, const float *sumsq, const int count, const int m, const int n,
            const bool scaled, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp32_multiply(y, b, out, sumsq, count, m, n, scaled ? 1 : 0, stream));
    }

    /// Parameter update for live matrices: p = p * (1 - decay) - step * scale * (y @ b).
    inline void MuonApply(const float *y, const float *b, const std::int64_t *params, const int *flags, const float *sumsq,
            const int count, const int m, const int n, const bool scaled, const bool transposed, const float decay, const float step,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp32_apply(y, b, params, flags, sumsq, count, m, n, scaled ? 1 : 0, transposed ? 1 : 0, decay, step,
                stream));
    }

    /// True when both dimensions are multiples of 128 for the half workspace path.
    inline bool MuonHalfSupported(const int rows, const int columns) { return muon_fp16_supported(rows, columns) != 0; }

    /// Momentum update, Nesterov combination, sum of squares, and the half workspace write.
    inline void MuonHalfPrepare(const std::int64_t *gradients, const std::int64_t *buffers, void *y, int *flags, float *sumsq,
            const int count, const int rows, const int columns, const float momentum, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp16_prepare(gradients, buffers, y, flags, sumsq, count, rows, columns, momentum, stream));
    }

    /// Split-K gram over the half workspace; g stays fp32.
    inline void MuonHalfGramSplit(const void *y, const float *gin, float *g, float *partials, const float *sumsq, const int count,
            const int m, const int n, const float alpha, const float beta, const float diag, const bool scaled, const int splits,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp16_gram_split(y, gin, g, partials, sumsq, count, m, n, alpha, beta, diag, scaled ? 1 : 0, splits, stream));
    }

    /// out (fp16) = scale * (y @ b), with b kept fp32.
    inline void MuonHalfMultiply(const void *y, const float *b, void *out, const float *sumsq, const int count, const int m, const int n,
            const bool scaled, hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp16_multiply(y, b, out, sumsq, count, m, n, scaled ? 1 : 0, stream));
    }

    /// Parameter update from the half workspace: p = p * (1 - decay) - step * scale * (y @ b).
    inline void MuonHalfApply(const void *y, const float *b, const std::int64_t *params, const int *flags, const float *sumsq,
            const int count, const int m, const int n, const bool scaled, const bool transposed, const float decay, const float step,
            hipStream_t stream = nullptr) {
        ROCMKERNELS_HIP_CHECK(muon_fp16_apply(y, b, params, flags, sumsq, count, m, n, scaled ? 1 : 0, transposed ? 1 : 0, decay, step,
                stream));
    }
} // namespace ROCmKernels::Kernels


