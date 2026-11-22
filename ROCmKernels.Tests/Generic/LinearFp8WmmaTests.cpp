#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearFp8Wmma.hpp>

#include <catch2/catch_test_macros.hpp>

#include "../TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {
    // OCP E4M3: sign, four exponent bits biased by 7, three mantissa bits.
    float DecodeE4M3(const std::uint8_t value) {
        const int exponent = (value >> 3) & 0xF;
        const int mantissa = value & 7;
        const float magnitude = exponent == 0
                ? (static_cast<float>(mantissa) / 8.0f) * std::ldexp(1.0f, -6)
                : (1.0f + static_cast<float>(mantissa) / 8.0f) * std::ldexp(1.0f, exponent - 7);
        return (value & 0x80) != 0 ? -magnitude : magnitude;
    }

    // OCP E5M2: sign, five exponent bits biased by 15, two mantissa bits.
    float DecodeE5M2(const std::uint8_t value) {
        const int exponent = (value >> 2) & 0x1F;
        const int mantissa = value & 3;
        const float magnitude = exponent == 0
                ? (static_cast<float>(mantissa) / 4.0f) * std::ldexp(1.0f, -14)
                : (1.0f + static_cast<float>(mantissa) / 4.0f) * std::ldexp(1.0f, exponent - 15);
        return (value & 0x80) != 0 ? -magnitude : magnitude;
    }

    std::vector<std::uint8_t> RandomE5M2(const std::size_t count, const unsigned int seed) {
        std::mt19937 generator(seed);
        std::uniform_int_distribution<int> distribution(0, 255);
        std::vector<std::uint8_t> values(count);
        for (std::uint8_t &value : values) {
            const int bits = distribution(generator);
            const int exponent = 9 + (bits & 7) % 10;
            const int mantissa = (bits >> 3) & 3;
            value = static_cast<std::uint8_t>(((bits & 1) << 7) | (exponent << 2) | mantissa);
        }
        return values;
    }

    // Keeps exponents in 4..9 so the reference sums stay small and every value
    // is exactly representable; the GEMM is what is under test, not the codec.
    std::vector<std::uint8_t> RandomE4M3(const std::size_t count, const unsigned int seed) {
        std::mt19937 generator(seed);
        std::uniform_int_distribution<int> distribution(0, 255);
        std::vector<std::uint8_t> values(count);
        for (std::uint8_t &value : values) {
            const int bits = distribution(generator);
            const int exponent = 4 + (bits & 7) % 6;
            const int mantissa = (bits >> 3) & 7;
            value = static_cast<std::uint8_t>(((bits & 1) << 7) | (exponent << 3) | mantissa);
        }
        return values;
    }

    double ReferenceSiLU(const double value) {
        return value / (1.0 + std::exp(-value));
    }

    template<bool Transposed, bool FloatOut, bool Activate, int AFormat = 0, int BFormat = 0>
    void RunFp8Case(const int rows, const int columns, const int inner, const bool withBias, const unsigned int seed,
            const int pointerOffset = 0) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;
        constexpr float alpha = 1.0f;

        const std::vector<std::uint8_t> storageInput = AFormat == 0 ? RandomE4M3(inputElements, seed) : RandomE5M2(inputElements, seed);
        const std::vector<std::uint8_t> storageWeight = BFormat == 0 ? RandomE4M3(weightElements, seed + 1)
                                                                   : RandomE5M2(weightElements, seed + 1);
        const std::vector<float> hostBias = ROCmKernels::Tests::RandomValues<float>(withBias ? columns : 0, seed + 2, -1.0f, 1.0f);

        auto weightAt = [&](const int k, const int column) -> float {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return BFormat == 0 ? DecodeE4M3(storageWeight[index]) : DecodeE5M2(storageWeight[index]);
        };

        std::vector<float> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                double sum = withBias ? hostBias[column] : 0.0;
                for (int k = 0; k < inner; ++k) {
                    const float a = AFormat == 0
                            ? DecodeE4M3(storageInput[static_cast<std::size_t>(row) * inner + k])
                            : DecodeE5M2(storageInput[static_cast<std::size_t>(row) * inner + k]);
                    sum += static_cast<double>(a) * weightAt(k, column);
                }
                expected[static_cast<std::size_t>(row) * columns + column] =
                        static_cast<float>(Activate ? ReferenceSiLU(sum) : sum);
            }
        }

        std::vector<std::uint8_t> paddedInput(inputElements + pointerOffset);
        std::vector<std::uint8_t> paddedWeight(weightElements + pointerOffset);
        std::copy(storageInput.begin(), storageInput.end(), paddedInput.begin() + pointerOffset);
        std::copy(storageWeight.begin(), storageWeight.end(), paddedWeight.begin() + pointerOffset);

        ROCmKernels::DeviceBuffer<std::uint8_t> deviceInput(paddedInput.size());
        ROCmKernels::DeviceBuffer<std::uint8_t> deviceWeight(paddedWeight.size());
        ROCmKernels::DeviceBuffer<float> deviceBias(withBias ? columns : 0);
        ROCmKernels::DeviceBuffer<float> deviceFloatOutput(FloatOut ? outputElements : 0);
        ROCmKernels::DeviceBuffer<__half> deviceHalfOutput(FloatOut ? 0 : outputElements);

        deviceInput.CopyFromHost(paddedInput.data(), paddedInput.size());
        deviceWeight.CopyFromHost(paddedWeight.data(), paddedWeight.size());
        if (withBias) deviceBias.CopyFromHost(hostBias.data(), hostBias.size());

        const void *input = deviceInput.Data() + pointerOffset;
        const void *weight = deviceWeight.Data() + pointerOffset;
        const float *bias = withBias ? deviceBias.Data() : nullptr;
        void *output = FloatOut ? static_cast<void *>(deviceFloatOutput.Data()) : static_cast<void *>(deviceHalfOutput.Data());
        const auto dtype = FloatOut ? ROCmKernels::Kernels::DType::Float32 : ROCmKernels::Kernels::DType::Float16;

        if constexpr (Transposed) {
            ROCmKernels::Kernels::LinearFp8WmmaExNT(input, weight, bias, output, rows, columns, inner, alpha, dtype, Activate, AFormat,
                    BFormat);
        } else {
            ROCmKernels::Kernels::LinearFp8WmmaEx(input, weight, bias, output, rows, columns, inner, alpha, dtype, Activate, AFormat,
                    BFormat);
        }
        ROCMKERNELS_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> actual(outputElements);
        if constexpr (FloatOut) {
            deviceFloatOutput.CopyToHost(actual.data(), actual.size());
        } else {
            std::vector<__half> stored(outputElements);
            deviceHalfOutput.CopyToHost(stored.data(), stored.size());
            for (std::size_t index = 0; index < outputElements; ++index) actual[index] = __half2float(stored[index]);
        }

        ROCmKernels::Tests::CheckClose(expected, actual, FloatOut ? 5e-2 : 5e-1);
    }
} // namespace

TEST_CASE("FP8 WMMA linear matches the reference", "[generic][linear][wmma][fp8]") {
    if (!ROCmKernels::Kernels::LinearFp8WmmaSupported()) SKIP("fp8 WMMA requires an RDNA4 build and device");

    SECTION("K-major weight") {
        SECTION("tailed matrix with bias") { RunFp8Case<false, true, false>(17, 19, 23, true, 801); }
        SECTION("tailed matrix without bias") { RunFp8Case<false, true, false>(17, 19, 23, false, 802); }
        SECTION("full tile") { RunFp8Case<false, true, false>(64, 64, 64, true, 803); }
        SECTION("multiple tiles with tails") { RunFp8Case<false, false, false>(65, 67, 70, true, 804); }
        SECTION("fp16 output with SiLU") { RunFp8Case<false, false, true>(64, 64, 64, true, 805); }
        SECTION("offset pointer falls back to scalar staging") { RunFp8Case<false, true, false>(96, 96, 40, true, 806, 1); }
    }

    SECTION("column-major weight") {
        SECTION("tailed matrix with bias") { RunFp8Case<true, true, false>(17, 19, 23, true, 811); }
        SECTION("full tile") { RunFp8Case<true, true, false>(64, 64, 64, true, 812); }
        SECTION("multiple tiles with tails") { RunFp8Case<true, false, false>(65, 67, 70, true, 813); }
    }

    SECTION("E5M2 and mixed operands") {
        SECTION("both operands E5M2") { RunFp8Case<false, true, false, 1, 1>(17, 19, 23, true, 821); }
        SECTION("E4M3 input, E5M2 weight") { RunFp8Case<true, true, false, 0, 1>(64, 64, 64, true, 822); }
        SECTION("E5M2 input, E4M3 weight") { RunFp8Case<false, true, false, 1, 0>(65, 67, 70, true, 823); }
    }
}
