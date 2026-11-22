#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearInt4Wmma.hpp>

#include <catch2/catch_test_macros.hpp>

#include "../TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {
    std::vector<std::int8_t> RandomInt4(const std::size_t count, const unsigned int seed) {
        std::mt19937 generator(seed);
        std::uniform_int_distribution<int> distribution(-8, 7);
        std::vector<std::int8_t> values(count);
        for (std::int8_t &value : values) value = static_cast<std::int8_t>(distribution(generator));
        return values;
    }

    std::vector<std::uint8_t> PackNibbles(const std::vector<std::int8_t> &values) {
        std::vector<std::uint8_t> packed((values.size() + 1) / 2, 0);
        for (std::size_t index = 0; index < values.size(); ++index) {
            const std::uint8_t nibble = static_cast<std::uint8_t>(values[index]) & 0xF;
            packed[index / 2] = static_cast<std::uint8_t>(packed[index / 2] | (nibble << ((index % 2) * 4)));
        }
        return packed;
    }


    void CheckExact(const std::vector<std::int32_t> &expected, const std::vector<std::int32_t> &actual) {
        REQUIRE(expected.size() == actual.size());
        for (std::size_t index = 0; index < expected.size(); ++index) {
            if (expected[index] != actual[index]) {
                INFO("difference at index " << index << " (expected " << expected[index] << ", got " << actual[index] << ")");
                REQUIRE(expected[index] == actual[index]);
            }
        }
    }

    double ReferenceSiLU(const double value) {
        return value / (1.0 + std::exp(-value));
    }

    template<bool Transposed>
    void RunInt4RawCase(const int rows, const int columns, const int inner, const unsigned int seed) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;

        const std::vector<std::int8_t> valuesInput = RandomInt4(inputElements, seed);
        const std::vector<std::int8_t> valuesWeight = RandomInt4(weightElements, seed + 1);
        const std::vector<std::uint8_t> packedInput = PackNibbles(valuesInput);
        const std::vector<std::uint8_t> packedWeight = PackNibbles(valuesWeight);

        auto weightAt = [&](const int k, const int column) -> std::int32_t {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return valuesWeight[index];
        };

        std::vector<std::int32_t> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                std::int64_t sum = 0;
                for (int k = 0; k < inner; ++k) {
                    sum += static_cast<std::int64_t>(valuesInput[static_cast<std::size_t>(row) * inner + k]) * weightAt(k, column);
                }
                expected[static_cast<std::size_t>(row) * columns + column] = static_cast<std::int32_t>(sum);
            }
        }

        ROCmKernels::DeviceBuffer<std::uint8_t> deviceInput(packedInput.size());
        ROCmKernels::DeviceBuffer<std::uint8_t> deviceWeight(packedWeight.size());
        ROCmKernels::DeviceBuffer<std::int32_t> deviceOutput(outputElements);
        deviceInput.CopyFromHost(packedInput.data(), packedInput.size());
        deviceWeight.CopyFromHost(packedWeight.data(), packedWeight.size());

        if constexpr (Transposed) {
            ROCmKernels::Kernels::LinearInt4WmmaNT(deviceInput.Data(), deviceWeight.Data(), deviceOutput.Data(), rows, columns, inner);
        } else {
            ROCmKernels::Kernels::LinearInt4Wmma(deviceInput.Data(), deviceWeight.Data(), deviceOutput.Data(), rows, columns, inner);
        }
        ROCMKERNELS_HIP_CHECK(hipDeviceSynchronize());

        std::vector<std::int32_t> actual(outputElements);
        deviceOutput.CopyToHost(actual.data(), actual.size());
        CheckExact(expected, actual);
    }

    template<bool Transposed, bool FloatOut, bool Activate>
    void RunInt4DequantCase(const int rows, const int columns, const int inner, const bool withBias, const unsigned int seed) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;
        constexpr float alpha = 1.0f / 128.0f;

        const std::vector<std::int8_t> valuesInput = RandomInt4(inputElements, seed);
        const std::vector<std::int8_t> valuesWeight = RandomInt4(weightElements, seed + 1);
        const std::vector<std::uint8_t> packedInput = PackNibbles(valuesInput);
        const std::vector<std::uint8_t> packedWeight = PackNibbles(valuesWeight);
        const std::vector<float> hostBias = ROCmKernels::Tests::RandomValues<float>(withBias ? columns : 0, seed + 2, -1.0f, 1.0f);

        auto weightAt = [&](const int k, const int column) -> std::int32_t {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return valuesWeight[index];
        };

        std::vector<float> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                std::int64_t sum = 0;
                for (int k = 0; k < inner; ++k) {
                    sum += static_cast<std::int64_t>(valuesInput[static_cast<std::size_t>(row) * inner + k]) * weightAt(k, column);
                }
                const double value = static_cast<double>(alpha) * static_cast<double>(sum) + (withBias ? hostBias[column] : 0.0);
                expected[static_cast<std::size_t>(row) * columns + column] =
                        static_cast<float>(Activate ? ReferenceSiLU(value) : value);
            }
        }

        ROCmKernels::DeviceBuffer<std::uint8_t> deviceInput(packedInput.size());
        ROCmKernels::DeviceBuffer<std::uint8_t> deviceWeight(packedWeight.size());
        ROCmKernels::DeviceBuffer<float> deviceBias(withBias ? columns : 0);
        ROCmKernels::DeviceBuffer<float> deviceFloatOutput(FloatOut ? outputElements : 0);
        ROCmKernels::DeviceBuffer<__half> deviceHalfOutput(FloatOut ? 0 : outputElements);
        deviceInput.CopyFromHost(packedInput.data(), packedInput.size());
        deviceWeight.CopyFromHost(packedWeight.data(), packedWeight.size());
        if (withBias) deviceBias.CopyFromHost(hostBias.data(), hostBias.size());

        void *output = FloatOut ? static_cast<void *>(deviceFloatOutput.Data()) : static_cast<void *>(deviceHalfOutput.Data());
        const auto dtype = FloatOut ? ROCmKernels::Kernels::DType::Float32 : ROCmKernels::Kernels::DType::Float16;
        const float *bias = withBias ? deviceBias.Data() : nullptr;

        if constexpr (Transposed) {
            ROCmKernels::Kernels::LinearInt4WmmaDequantNT(deviceInput.Data(), deviceWeight.Data(), bias, output, rows, columns, inner,
                    alpha, dtype, Activate);
        } else {
            ROCmKernels::Kernels::LinearInt4WmmaDequant(deviceInput.Data(), deviceWeight.Data(), bias, output, rows, columns, inner,
                    alpha, dtype, Activate);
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

        ROCmKernels::Tests::CheckClose(expected, actual, FloatOut ? 1e-4 : 2e-2);
    }
} // namespace

TEST_CASE("INT4 WMMA linear matches the reference", "[generic][linear][wmma][int4]") {
    if (!ROCmKernels::Kernels::LinearInt4WmmaSupported()) SKIP("int4 WMMA requires an RDNA4 build and device");

    SECTION("raw int32, K-major weight") {
        SECTION("tailed matrix") { RunInt4RawCase<false>(17, 20, 22, 1001); }
        SECTION("full tile") { RunInt4RawCase<false>(64, 64, 64, 1002); }
        SECTION("multiple tiles with tails") { RunInt4RawCase<false>(65, 68, 70, 1003); }
        SECTION("row and column tails only") { RunInt4RawCase<false>(17, 20, 64, 1004); }
        SECTION("K tail only") { RunInt4RawCase<false>(64, 64, 70, 1005); }
    }

    SECTION("raw int32, column-major weight") {
        SECTION("tailed matrix") { RunInt4RawCase<true>(17, 19, 22, 1011); }
        SECTION("full tile") { RunInt4RawCase<true>(64, 64, 64, 1012); }
    }

    SECTION("dequantized output, K-major weight") {
        SECTION("fp32 with bias") { RunInt4DequantCase<false, true, false>(17, 20, 22, true, 1021); }
        SECTION("fp32 with SiLU") { RunInt4DequantCase<false, true, true>(64, 64, 64, true, 1022); }
    }

    SECTION("dequantized output, column-major weight") {
        SECTION("fp16 with bias") { RunInt4DequantCase<true, false, false>(65, 67, 70, true, 1031); }
    }
}
