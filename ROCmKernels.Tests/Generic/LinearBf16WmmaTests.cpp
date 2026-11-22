#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearBf16Wmma.hpp>

#include <catch2/catch_test_macros.hpp>

#include "../TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
    std::uint16_t FloatToBf16(const float value) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return static_cast<std::uint16_t>(bits >> 16);
    }

    float Bf16ToFloat(const std::uint16_t value) {
        const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
        float result = 0.0f;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }

    double ReferenceSiLU(const double value) {
        return value / (1.0 + std::exp(-value));
    }

    template<bool Transposed, bool Activate, bool FloatOut>
    void RunBf16Case(const int rows, const int columns, const int inner, const bool withBias, const unsigned int seed,
            const int pointerOffset = 0, const double tolerance = 8e-2) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;

        const std::vector<float> hostInput = ROCmKernels::Tests::RandomValues<float>(inputElements, seed, -1.0f, 1.0f);
        const std::vector<float> hostWeight = ROCmKernels::Tests::RandomValues<float>(weightElements, seed + 1, -1.0f, 1.0f);
        const std::vector<float> hostBias = ROCmKernels::Tests::RandomValues<float>(withBias ? columns : 0, seed + 2, -1.0f, 1.0f);

        std::vector<std::uint16_t> storageInput(inputElements);
        std::vector<std::uint16_t> storageWeight(weightElements);
        std::vector<std::uint16_t> storageBias(hostBias.size());
        for (std::size_t index = 0; index < inputElements; ++index) storageInput[index] = FloatToBf16(hostInput[index]);
        for (std::size_t index = 0; index < weightElements; ++index) storageWeight[index] = FloatToBf16(hostWeight[index]);
        for (std::size_t index = 0; index < hostBias.size(); ++index) storageBias[index] = FloatToBf16(hostBias[index]);

        auto weightAt = [&](const int k, const int column) -> float {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return Bf16ToFloat(storageWeight[index]);
        };

        std::vector<float> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                double sum = withBias ? Bf16ToFloat(storageBias[column]) : 0.0;
                for (int k = 0; k < inner; ++k) {
                    sum += static_cast<double>(Bf16ToFloat(storageInput[static_cast<std::size_t>(row) * inner + k])) * weightAt(k, column);
                }
                expected[static_cast<std::size_t>(row) * columns + column] =
                        static_cast<float>(Activate ? ReferenceSiLU(sum) : sum);
            }
        }

        std::vector<std::uint16_t> paddedInput(inputElements + pointerOffset);
        std::vector<std::uint16_t> paddedWeight(weightElements + pointerOffset);
        std::copy(storageInput.begin(), storageInput.end(), paddedInput.begin() + pointerOffset);
        std::copy(storageWeight.begin(), storageWeight.end(), paddedWeight.begin() + pointerOffset);

        ROCmKernels::DeviceBuffer<std::uint16_t> deviceInput(paddedInput.size());
        ROCmKernels::DeviceBuffer<std::uint16_t> deviceWeight(paddedWeight.size());
        ROCmKernels::DeviceBuffer<std::uint16_t> deviceBias(withBias ? columns : 0);
        ROCmKernels::DeviceBuffer<float> deviceFloatOutput(FloatOut ? outputElements : 0);
        ROCmKernels::DeviceBuffer<std::uint16_t> deviceHalfOutput(FloatOut ? 0 : outputElements);

        deviceInput.CopyFromHost(paddedInput.data(), paddedInput.size());
        deviceWeight.CopyFromHost(paddedWeight.data(), paddedWeight.size());
        if (withBias) deviceBias.CopyFromHost(storageBias.data(), storageBias.size());

        const void *input = deviceInput.Data() + pointerOffset;
        const void *weight = deviceWeight.Data() + pointerOffset;
        const void *bias = withBias ? static_cast<const void *>(deviceBias.Data()) : nullptr;
        void *output = FloatOut ? static_cast<void *>(deviceFloatOutput.Data()) : static_cast<void *>(deviceHalfOutput.Data());

        if constexpr (FloatOut) {
            ROCmKernels::Kernels::LinearBf16WmmaFp32Out(input, weight, bias, output, rows, columns, inner);
        } else if constexpr (Transposed) {
            if constexpr (Activate) ROCmKernels::Kernels::LinearActBf16WmmaNT(input, weight, bias, output, rows, columns, inner);
            else ROCmKernels::Kernels::LinearBf16WmmaNT(input, weight, bias, output, rows, columns, inner);
        } else {
            if constexpr (Activate) ROCmKernels::Kernels::LinearActBf16Wmma(input, weight, bias, output, rows, columns, inner);
            else ROCmKernels::Kernels::LinearBf16Wmma(input, weight, bias, output, rows, columns, inner);
        }
        ROCMKERNELS_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> actual(outputElements);
        if constexpr (FloatOut) {
            deviceFloatOutput.CopyToHost(actual.data(), actual.size());
        } else {
            std::vector<std::uint16_t> stored(outputElements);
            deviceHalfOutput.CopyToHost(stored.data(), stored.size());
            for (std::size_t index = 0; index < outputElements; ++index) actual[index] = Bf16ToFloat(stored[index]);
        }

        // bf16 output rounds to a 0.0625 ulp around 8, so the check is on the
        // narrowed value, not on the fp32 accumulator.
        ROCmKernels::Tests::CheckClose(expected, actual, tolerance);
    }
} // namespace

TEST_CASE("BF16 WMMA linear matches the reference", "[generic][linear][wmma][bf16]") {
    if (!ROCmKernels::Kernels::LinearBf16WmmaSupported()) SKIP("bf16 WMMA requires an RDNA4 build and device");

    SECTION("K-major weight") {
        SECTION("tailed matrix with bias") { RunBf16Case<false, true, false>(17, 19, 23, true, 501); }
        SECTION("tailed matrix without bias") { RunBf16Case<false, true, false>(17, 19, 23, false, 502); }
        SECTION("full tile") { RunBf16Case<false, true, false>(64, 64, 64, true, 503); }
        SECTION("multiple tiles with tails") { RunBf16Case<false, false, false>(65, 67, 70, true, 504); }
        SECTION("offset pointer falls back to scalar staging") { RunBf16Case<false, true, false>(96, 96, 40, true, 505, 1); }
        SECTION("fp32 output") { RunBf16Case<false, false, true>(96, 96, 64, true, 506); }
    }

    SECTION("column-major weight") {
        SECTION("tailed matrix with bias") { RunBf16Case<true, true, false>(17, 19, 23, true, 601); }
        SECTION("full tile") { RunBf16Case<true, true, false>(64, 64, 64, true, 602); }
        SECTION("multiple tiles with tails") { RunBf16Case<true, false, false>(65, 67, 70, true, 603); }
        SECTION("offset pointer falls back to scalar staging") { RunBf16Case<true, true, false>(96, 96, 40, true, 604, 1); }
    }

    SECTION("deep-K narrow-N grouped order") {
        SECTION("K-major") { RunBf16Case<false, true, false>(64, 128, 2048, true, 905, 0, 4e-1); }
        SECTION("column-major") { RunBf16Case<true, true, false>(64, 128, 2048, true, 906, 0, 4e-1); }
    }
}
