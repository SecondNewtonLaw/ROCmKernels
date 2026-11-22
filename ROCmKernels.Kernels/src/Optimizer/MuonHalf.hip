#include <ROCmKernels/Kernels/Optimizer/Muon.hpp>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

// Half-precision Newton-Schulz path. The workspace y and the update are fp16;
// gradients, momentum, sumsq and the n x n Newton-Schulz matrices stay fp32.
// The two y GEMMs therefore move half the bytes and use v_dot2 for the math.

namespace {
    constexpr int kTile = 128;
    constexpr int kStep = 8;

    static __device__ __forceinline__ float wave_sum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down(value, offset, 32);
        return value;
    }

    static __device__ __forceinline__ __half2 pack_half2(const float low, const float high) {
        return __halves2half2(__float2half_rn(low), __float2half_rn(high));
    }

    static __device__ __forceinline__ float dot2(const __half2 a, const __half2 b, const float accumulator) {
        float result = accumulator;
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(result)
            : "v"(__builtin_bit_cast(unsigned, a)), "v"(__builtin_bit_cast(unsigned, b)));
        return result;
    }

    static __global__ void nonzero_kernel(const int64_t *gradients, int *flags, int64_t elements) {
        const float *g = reinterpret_cast<const float *>(gradients[blockIdx.y]);
        bool any = false;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements && !any;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x)
            any = g[i] != 0.0f;
        if (any) flags[blockIdx.y] = 1;
    }

    // Momentum update, Nesterov combine, sum of squares, half workspace write.
    // The transposed variant stages 32x32 tiles in LDS for wide parameters.
    template<bool TRANSPOSE>
    static __global__ void prep_kernel(const int64_t *gradients, const int64_t *buffers, __half *y, const int *flags, float *sumsq,
            int rows, int columns, float momentum) {
        const int matrix = blockIdx.z;
        const float *g = reinterpret_cast<const float *>(gradients[matrix]);
        float *buffer = reinterpret_cast<float *>(buffers[matrix]);
        __half *out = y + static_cast<int64_t>(matrix) * rows * columns;
        const bool live = flags[matrix] != 0;
        __shared__ float tile[32][33];
        __shared__ float partial[8];
        float local = 0.0f;
        if constexpr (TRANSPOSE) {
            const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
            for (int k = threadIdx.y; k < 32; k += 8) {
                const int64_t index = static_cast<int64_t>(r0 + k) * columns + c0 + threadIdx.x;
                const float gv = g[index], bv = buffer[index];
                // reactive.MuonNS: buf = buf + (1-m)(g - buf), then g = g + m(buf - g).
                const float next = live ? bv + (1.0f - momentum) * (gv - bv) : bv;
                if (live) buffer[index] = next;
                const float z = gv + momentum * (next - gv);
                tile[k][threadIdx.x] = z;
                local += z * z;
            }
            __syncthreads();
            for (int k = threadIdx.y; k < 32; k += 8)
                out[static_cast<int64_t>(c0 + k) * rows + r0 + threadIdx.x] = __float2half_rn(tile[threadIdx.x][k]);
        } else {
            const int64_t total = static_cast<int64_t>(rows) * columns;
            for (int64_t index = (static_cast<int64_t>(blockIdx.x) * 8 + threadIdx.y) * 32 + threadIdx.x; index < total;
                 index += static_cast<int64_t>(gridDim.x) * 256) {
                const float gv = g[index], bv = buffer[index];
                const float next = live ? bv + (1.0f - momentum) * (gv - bv) : bv;
                if (live) buffer[index] = next;
                const float z = gv + momentum * (next - gv);
                out[index] = __float2half_rn(z);
                local += z * z;
            }
        }
        local = wave_sum(local);
        if (threadIdx.x == 0) partial[threadIdx.y] = local;
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            float total_sum = 0.0f;
            for (int i = 0; i < 8; ++i) total_sum += partial[i];
            atomicAdd(&sumsq[matrix], total_sum);
        }
    }

    // 128x128 output tile, 256 threads, 8x8 per thread as four 4x4 quadrants.
    // A is fp16, B is fp32 converted to fp16 while staging, so the inner loop
    // is v_dot2 with fp32 accumulation. ADD applies the result to the params
    // instead of storing it: p = p * keep - move * out.
    template<bool ADD>
    static __global__ void gemm_kernel(const __half *A, const float *B, __half *C, const float *sumsq, int m, int n, int mode,
            const int64_t *params, const int *flags, float decay_factor, float step, int transposed) {
        const int bj = blockIdx.x, bi = blockIdx.y, matrix = blockIdx.z;
        const int64_t a_stride = static_cast<int64_t>(m) * n;
        A += matrix * a_stride;
        B += static_cast<int64_t>(matrix) * n * n;
        if constexpr (!ADD) C += matrix * a_stride;

        __shared__ __align__(16) __half2 left[4][kTile + 4];
        __shared__ __align__(16) __half2 right[4][kTile];
        const int t = threadIdx.x, tx = t % 16, ty = t / 16;
        float acc[8][8] = {};

        for (int k0 = 0; k0 < n; k0 += kStep) {
            if (t < 128) {
                const int row = t;
                const uint4 value = *reinterpret_cast<const uint4 *>(A + static_cast<int64_t>(bi * kTile + row) * n + k0);
                const __half *h = reinterpret_cast<const __half *>(&value);
                left[0][row] = __halves2half2(h[0], h[1]);
                left[1][row] = __halves2half2(h[2], h[3]);
                left[2][row] = __halves2half2(h[4], h[5]);
                left[3][row] = __halves2half2(h[6], h[7]);
            } else {
                const int u = t - 128;
                const int pair = u / 32;
                const int col = (u % 32) * 4;
                const int k = k0 + 2 * pair;
                const float4 b0 = *reinterpret_cast<const float4 *>(B + static_cast<int64_t>(k) * n + bj * kTile + col);
                const float4 b1 = *reinterpret_cast<const float4 *>(B + static_cast<int64_t>(k + 1) * n + bj * kTile + col);
                __align__(16) __half2 pairs[4];
                pairs[0] = pack_half2(b0.x, b1.x);
                pairs[1] = pack_half2(b0.y, b1.y);
                pairs[2] = pack_half2(b0.z, b1.z);
                pairs[3] = pack_half2(b0.w, b1.w);
                *reinterpret_cast<uint4 *>(&right[pair][col]) = *reinterpret_cast<const uint4 *>(pairs);
            }
            __syncthreads();

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __half2 a[8], b[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = left[p][ty * 4 + i];
                    a[i + 4] = left[p][ty * 4 + 64 + i];
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b[j] = right[p][tx * 4 + j];
                    b[j + 4] = right[p][tx * 4 + 64 + j];
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = dot2(a[i], b[j], acc[i][j]);
            }
            __syncthreads();
        }

        const float scale = mode ? 1.0f / (sqrtf(sumsq[matrix]) + 1e-7f) : 1.0f;
        if constexpr (!ADD) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const int row0 = bi * kTile + ty * 4 + h * 64;
                    const int col0 = bj * kTile + tx * 4 + w * 64;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        __align__(8) __half2 values[2] = {
                            pack_half2(scale * acc[h * 4 + i][w * 4 + 0], scale * acc[h * 4 + i][w * 4 + 1]),
                            pack_half2(scale * acc[h * 4 + i][w * 4 + 2], scale * acc[h * 4 + i][w * 4 + 3])
                        };
                        *reinterpret_cast<uint2 *>(C + static_cast<int64_t>(row0 + i) * n + col0) =
                            *reinterpret_cast<const uint2 *>(values);
                    }
                }
            }
        } else {
            const bool live = flags[matrix] != 0;
            float *p = reinterpret_cast<float *>(params[matrix]);
            const float keep = live ? 1.0f - decay_factor : 1.0f;
            const float move = live ? step : 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const int row0 = bi * kTile + ty * 4 + h * 64;
                    const int col0 = bj * kTile + tx * 4 + w * 64;
                    float out[4][4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) out[i][k] = scale * acc[h * 4 + i][w * 4 + k];
                    if (!transposed) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float4 *q = reinterpret_cast<float4 *>(p + static_cast<int64_t>(row0 + i) * n + col0);
                            const float4 v = *q;
                            *q = make_float4(fmaf(-move, out[i][0], v.x * keep), fmaf(-move, out[i][1], v.y * keep),
                                             fmaf(-move, out[i][2], v.z * keep), fmaf(-move, out[i][3], v.w * keep));
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float4 *q = reinterpret_cast<float4 *>(p + static_cast<int64_t>(col0 + j) * m + row0);
                            const float4 v = *q;
                            *q = make_float4(fmaf(-move, out[0][j], v.x * keep), fmaf(-move, out[1][j], v.y * keep),
                                             fmaf(-move, out[2][j], v.z * keep), fmaf(-move, out[3][j], v.w * keep));
                        }
                    }
                }
            }
        }
    }

    // Split-K gram over a half workspace. Each block computes one 128x128 tile
    // over a slice of the K axis and writes the unscaled fp32 partial. The reduce
    // then sums the splits in a fixed order, so the result is deterministic.
    static __global__ void gram_split_kernel(const __half *A, float *partials, int m, int n, int splits) {
        const int bj = blockIdx.x, bi = blockIdx.y;
        if (bj < bi) return;
        const int matrix = blockIdx.z / splits, split = blockIdx.z % splits;
        const int side = n / kTile;
        const int64_t tile = static_cast<int64_t>(bi) * side + bj;
        const int64_t stride = static_cast<int64_t>(side) * side * kTile * kTile;
        float *out = partials + (static_cast<int64_t>(matrix) * splits + split) * stride + tile * kTile * kTile;
        A += static_cast<int64_t>(matrix) * m * n;

        const int k0 = static_cast<int>(static_cast<int64_t>(m) * split / splits);
        const int k1 = static_cast<int>(static_cast<int64_t>(m) * (split + 1) / splits);
        __shared__ __align__(16) __half2 left[4][kTile], right[4][kTile];
        const int t = threadIdx.x, tx = t % 16, ty = t / 16;
        float acc[8][8] = {};

        const auto stage = [&](const int kk) {
            if (t < 64) {
                const int pair = t / 16;
                const int col = (t % 16) * 8;
                const int k = kk + 2 * pair;
                const uint4 a0 = *reinterpret_cast<const uint4 *>(A + static_cast<int64_t>(k) * n + bi * kTile + col);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(A + static_cast<int64_t>(k + 1) * n + bi * kTile + col);
                const __half *lo = reinterpret_cast<const __half *>(&a0);
                const __half *hi = reinterpret_cast<const __half *>(&a1);
                __align__(16) __half2 pairs[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) pairs[e] = __halves2half2(lo[e], hi[e]);
                *reinterpret_cast<uint4 *>(&left[pair][col]) = *reinterpret_cast<const uint4 *>(&pairs[0]);
                *reinterpret_cast<uint4 *>(&left[pair][col + 4]) = *reinterpret_cast<const uint4 *>(&pairs[4]);
            } else if (t < 128) {
                const int u = t - 64;
                const int pair = u / 16;
                const int col = (u % 16) * 8;
                const int k = kk + 2 * pair;
                const uint4 b0 = *reinterpret_cast<const uint4 *>(A + static_cast<int64_t>(k) * n + bj * kTile + col);
                const uint4 b1 = *reinterpret_cast<const uint4 *>(A + static_cast<int64_t>(k + 1) * n + bj * kTile + col);
                const __half *lo = reinterpret_cast<const __half *>(&b0);
                const __half *hi = reinterpret_cast<const __half *>(&b1);
                __align__(16) __half2 pairs[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) pairs[e] = __halves2half2(lo[e], hi[e]);
                *reinterpret_cast<uint4 *>(&right[pair][col]) = *reinterpret_cast<const uint4 *>(&pairs[0]);
                *reinterpret_cast<uint4 *>(&right[pair][col + 4]) = *reinterpret_cast<const uint4 *>(&pairs[4]);
            }
        };

        for (int kk = k0; kk < k1; kk += kStep) {
            stage(kk);
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __half2 a[8], b[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = left[p][ty * 4 + i];
                    a[i + 4] = left[p][ty * 4 + 64 + i];
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b[j] = right[p][tx * 4 + j];
                    b[j + 4] = right[p][tx * 4 + 64 + j];
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = dot2(a[i], b[j], acc[i][j]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const int lrow = ty * 4 + h * 64, lcol = tx * 4 + w * 64;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = make_float4(acc[h * 4 + i][w * 4 + 0], acc[h * 4 + i][w * 4 + 1],
                                                 acc[h * 4 + i][w * 4 + 2], acc[h * 4 + i][w * 4 + 3]);
                    *reinterpret_cast<float4 *>(out + static_cast<int64_t>(lrow + i) * kTile + lcol) = v;
                }
            }
        }
    }

    static __global__ void gram_reduce_kernel(const float *partials, const float *gin, float *C, const float *sumsq, int n, int splits,
            float alpha, float beta, float diag, int mode, int mirror) {
        const int matrix = blockIdx.y;
        const int side = n / kTile;
        const int64_t stride = static_cast<int64_t>(side) * side * kTile * kTile;
        const float s = mode ? 1.0f / (sqrtf(sumsq[matrix]) + 1e-7f) : 1.0f;
        const float scale = alpha * (mode ? s * s : 1.0f);
        const float *base = partials + static_cast<int64_t>(matrix) * splits * stride;
        float *out = C + static_cast<int64_t>(matrix) * n * n;
        const float *add = gin ? gin + static_cast<int64_t>(matrix) * n * n : nullptr;

        const int64_t total = static_cast<int64_t>(n) * n;
        for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
             index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int row = static_cast<int>(index) / n, column = static_cast<int>(index) % n;
            if (mirror && row > column) continue;
            const int bi = row / kTile, bj = column / kTile;
            const int64_t tile = static_cast<int64_t>(bi) * side + bj;
            const int64_t inner = static_cast<int64_t>(row % kTile) * kTile + column % kTile;
            float sum = 0.0f;
            for (int split = 0; split < splits; ++split)
                sum += base[static_cast<int64_t>(split) * stride + tile * kTile * kTile + inner];
            float value = scale * sum;
            if (add) value += beta * add[index];
            if (row == column) value += diag;
            out[index] = value;
            if (mirror && row != column) {
                const int64_t mirrored = static_cast<int64_t>(column) * n + row;
                float lower = scale * sum;
                if (add) lower += beta * add[mirrored];
                out[mirrored] = lower;
            }
        }
    }
} // namespace

extern "C" ROCMKERNELS_EXPORT int muon_fp16_supported(int rows, int columns) {
    const int m = rows >= columns ? rows : columns, n = rows >= columns ? columns : rows;
    return n % kTile == 0 && m % kTile == 0;
}

extern "C" ROCMKERNELS_EXPORT int muon_fp16_prepare(const int64_t *gradients, const int64_t *buffers, void *y, int *flags, float *sumsq,
        int count, int rows, int columns, float momentum, hipStream_t stream) {
    if (count < 1 || !muon_fp16_supported(rows, columns)) return hipErrorInvalidValue;
    const int64_t elements = static_cast<int64_t>(rows) * columns;
    if (hipMemsetAsync(flags, 0, sizeof(int) * count, stream) != hipSuccess) return hipErrorUnknown;
    if (hipMemsetAsync(sumsq, 0, sizeof(float) * count, stream) != hipSuccess) return hipErrorUnknown;
    hipLaunchKernelGGL(nonzero_kernel, dim3(64, count), dim3(256), 0, stream, gradients, flags, elements);
    __half *out = static_cast<__half *>(y);
    if (rows >= columns) {
        const int blocks = static_cast<int>(elements / 2048 < 1 ? 1 : (elements / 2048 > 64 ? 64 : elements / 2048));
        hipLaunchKernelGGL((prep_kernel<false>), dim3(blocks, 1, count), dim3(32, 8), 0, stream, gradients, buffers, out, flags, sumsq,
                           rows, columns, momentum);
    } else {
        hipLaunchKernelGGL((prep_kernel<true>), dim3(columns / 32, rows / 32, count), dim3(32, 8), 0, stream, gradients, buffers, out, flags,
                           sumsq, rows, columns, momentum);
    }
    return hipGetLastError();
}

extern "C" ROCMKERNELS_EXPORT int muon_fp16_gram_split(const void *y, const float *gin, float *g, float *partials, const float *sumsq, int count,
        int m, int n, float alpha, float beta, float diag, int mode, int splits, hipStream_t stream) {
    // Each split has to cover a whole number of kStep rows; otherwise a split
    // reads past its range and double-counts the next split's rows.
    if (splits < 1 || count < 1 || n % kTile || (m % (kStep * splits))) return hipErrorInvalidValue;
    const int side = n / kTile;
    hipLaunchKernelGGL(gram_split_kernel, dim3(side, side, count * splits), dim3(256), 0, stream, static_cast<const __half *>(y), partials, m, n,
                       splits);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    const int blocks = static_cast<int>((static_cast<int64_t>(n) * n + 255) / 256 < 64 ? (static_cast<int64_t>(n) * n + 255) / 256 : 64);
    // Upper tiles only are written by the split kernel, so mirror them.
    hipLaunchKernelGGL(gram_reduce_kernel, dim3(blocks, count), dim3(256), 0, stream, partials, gin, g, sumsq, n, splits, alpha, beta, diag,
                       mode, 1);
    return hipGetLastError();
}

extern "C" ROCMKERNELS_EXPORT int muon_fp16_multiply(const void *y, const float *b, void *out, const float *sumsq, int count, int m, int n,
        int mode, hipStream_t stream) {
    if (count < 1 || n % kTile || m % kTile) return hipErrorInvalidValue;
    hipLaunchKernelGGL((gemm_kernel<false>), dim3(n / kTile, m / kTile, count), dim3(256), 0, stream, static_cast<const __half *>(y), b,
                       static_cast<__half *>(out), sumsq, m, n, mode, nullptr, nullptr, 0.0f, 0.0f, 0);
    return hipGetLastError();
}

extern "C" ROCMKERNELS_EXPORT int muon_fp16_apply(const void *y, const float *b, const int64_t *params, const int *flags, const float *sumsq,
        int count, int m, int n, int mode, int transposed, float decay_factor, float step, hipStream_t stream) {
    if (count < 1 || n % kTile || m % kTile) return hipErrorInvalidValue;
    hipLaunchKernelGGL((gemm_kernel<true>), dim3(n / kTile, m / kTile, count), dim3(256), 0, stream, static_cast<const __half *>(y), b,
                       static_cast<__half *>(nullptr), sumsq, m, n, mode, params, flags, decay_factor, step, transposed);
    return hipGetLastError();
}
