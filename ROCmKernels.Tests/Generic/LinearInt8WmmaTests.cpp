#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearInt8Wmma.hpp>

#include <catch2/catch_test_macros.hpp>

#include "../TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {
    std::vector<std::int8_t> RandomInt8(const std::size_t count, const unsigned int seed, const int low, const int high) {
        std::mt19937 generator(seed);
        std::uniform_int_distribution<int> distribution(low, high);
        std::vector<std::int8_t> values(count);
        for (std::int8_t &value : values) value = static_cast<std::int8_t>(distribution(generator));
        return values;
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
    void RunInt8RawCase(const int rows, const int columns, const int inner, const unsigned int seed, const int pointerOffset = 0) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;

        const std::vector<std::int8_t> storageInput = RandomInt8(inputElements, seed, -128, 127);
        const std::vector<std::int8_t> storageWeight = RandomInt8(weightElements, seed + 1, -128, 127);

        auto weightAt = [&](const int k, const int column) -> std::int32_t {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return storageWeight[index];
        };

        std::vector<std::int32_t> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                std::int64_t sum = 0;
                for (int k = 0; k < inner; ++k) {
                    sum += static_cast<std::int64_t>(storageInput[static_cast<std::size_t>(row) * inner + k]) * weightAt(k, column);
                }
                expected[static_cast<std::size_t>(row) * columns + column] = static_cast<std::int32_t>(sum);
            }
        }

        std::vector<std::int8_t> paddedInput(inputElements + pointerOffset);
        std::vector<std::int8_t> paddedWeight(weightElements + pointerOffset);
        std::copy(storageInput.begin(), storageInput.end(), paddedInput.begin() + pointerOffset);
        std::copy(storageWeight.begin(), storageWeight.end(), paddedWeight.begin() + pointerOffset);

        ROCmKernels::DeviceBuffer<std::int8_t> deviceInput(paddedInput.size());
        ROCmKernels::DeviceBuffer<std::int8_t> deviceWeight(paddedWeight.size());
        ROCmKernels::DeviceBuffer<std::int32_t> deviceOutput(outputElements);

        deviceInput.CopyFromHost(paddedInput.data(), paddedInput.size());
        deviceWeight.CopyFromHost(paddedWeight.data(), paddedWeight.size());

        const void *input = deviceInput.Data() + pointerOffset;
        const void *weight = deviceWeight.Data() + pointerOffset;
        if constexpr (Transposed) {
            ROCmKernels::Kernels::LinearInt8WmmaNT(input, weight, deviceOutput.Data(), rows, columns, inner);
        } else {
            ROCmKernels::Kernels::LinearInt8Wmma(input, weight, deviceOutput.Data(), rows, columns, inner);
        }
        ROCMKERNELS_HIP_CHECK(hipDeviceSynchronize());

        std::vector<std::int32_t> actual(outputElements);
        deviceOutput.CopyToHost(actual.data(), actual.size());
        CheckExact(expected, actual);
    }

    template<bool Transposed, bool FloatOut, bool Activate>
    void RunInt8DequantCase(const int rows, const int columns, const int inner, const bool withBias, const unsigned int seed,
            const int pointerOffset = 0) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;
        constexpr float alpha = 1.0f / 512.0f;

        const std::vector<std::int8_t> storageInput = RandomInt8(inputElements, seed, -8, 7);
        const std::vector<std::int8_t> storageWeight = RandomInt8(weightElements, seed + 1, -8, 7);
        const std::vector<float> hostBias = ROCmKernels::Tests::RandomValues<float>(withBias ? columns : 0, seed + 2, -1.0f, 1.0f);

        auto weightAt = [&](const int k, const int column) -> std::int32_t {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return storageWeight[index];
        };

        std::vector<float> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                std::int64_t sum = 0;
                for (int k = 0; k < inner; ++k) {
                    sum += static_cast<std::int64_t>(storageInput[static_cast<std::size_t>(row) * inner + k]) * weightAt(k, column);
                }
                const double value = static_cast<double>(alpha) * static_cast<double>(sum) + (withBias ? hostBias[column] : 0.0);
                expected[static_cast<std::size_t>(row) * columns + column] =
                        static_cast<float>(Activate ? ReferenceSiLU(value) : value);
            }
        }

        std::vector<std::int8_t> paddedInput(inputElements + pointerOffset);
        std::vector<std::int8_t> paddedWeight(weightElements + pointerOffset);
        std::copy(storageInput.begin(), storageInput.end(), paddedInput.begin() + pointerOffset);
        std::copy(storageWeight.begin(), storageWeight.end(), paddedWeight.begin() + pointerOffset);

        ROCmKernels::DeviceBuffer<std::int8_t> deviceInput(paddedInput.size());
        ROCmKernels::DeviceBuffer<std::int8_t> deviceWeight(paddedWeight.size());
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
            ROCmKernels::Kernels::LinearInt8WmmaDequantNT(input, weight, bias, output, rows, columns, inner, alpha, dtype, Activate);
        } else {
            ROCmKernels::Kernels::LinearInt8WmmaDequant(input, weight, bias, output, rows, columns, inner, alpha, dtype, Activate);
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

TEST_CASE("INT8 WMMA linear matches the reference", "[generic][linear][wmma][int8]") {
    if (!ROCmKernels::Kernels::LinearInt8WmmaSupported()) SKIP("int8 WMMA requires an RDNA4 build and device");

    SECTION("raw int32, K-major weight") {
        SECTION("tailed matrix") { RunInt8RawCase<false>(17, 19, 23, 701); }
        SECTION("full tile") { RunInt8RawCase<false>(64, 64, 64, 702); }
        SECTION("multiple tiles with tails") { RunInt8RawCase<false>(65, 67, 70, 703); }
        SECTION("offset pointer falls back to scalar staging") { RunInt8RawCase<false>(96, 96, 40, 704, 1); }
    }

    SECTION("raw int32, column-major weight") {
        SECTION("tailed matrix") { RunInt8RawCase<true>(17, 19, 23, 711); }
        SECTION("full tile") { RunInt8RawCase<true>(64, 64, 64, 712); }
        SECTION("multiple tiles with tails") { RunInt8RawCase<true>(65, 67, 70, 713); }
    }

    SECTION("dequantized output, K-major weight") {
        SECTION("fp32 with bias") { RunInt8DequantCase<false, true, false>(17, 19, 23, true, 721); }
        SECTION("fp32 without bias") { RunInt8DequantCase<false, true, false>(64, 64, 64, false, 722); }
        SECTION("fp16 with bias") { RunInt8DequantCase<false, false, false>(65, 67, 70, true, 723); }
        SECTION("fp32 with SiLU") { RunInt8DequantCase<false, true, true>(64, 64, 64, true, 724); }
        SECTION("offset pointer") { RunInt8DequantCase<false, true, false>(96, 96, 40, true, 725, 1); }
    }

    SECTION("dequantized output, column-major weight") {
        SECTION("fp32 with bias") { RunInt8DequantCase<true, true, false>(17, 19, 23, true, 731); }
        SECTION("fp16 with SiLU") { RunInt8DequantCase<true, false, true>(65, 67, 70, true, 732); }
    }
}
