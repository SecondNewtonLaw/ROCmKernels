#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearWmma.hpp>

#include <catch2/catch_test_macros.hpp>

#include "../TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
    double ReferenceSiLU(const double value) {
        return value / (1.0 + std::exp(-value));
    }

    template<bool Transposed, bool Activate, bool FloatOut>
    void RunWmmaCase(const int rows, const int columns, const int inner, const bool withBias, const unsigned int seed,
            const int pointerOffset = 0, const double tolerance = 4e-3) {
        const std::size_t inputElements = static_cast<std::size_t>(rows) * inner;
        const std::size_t weightElements = static_cast<std::size_t>(inner) * columns;
        const std::size_t outputElements = static_cast<std::size_t>(rows) * columns;

        const std::vector<float> hostInput = ROCmKernels::Tests::RandomValues<float>(inputElements, seed, -1.0f, 1.0f);
        const std::vector<float> hostWeight = ROCmKernels::Tests::RandomValues<float>(weightElements, seed + 1, -1.0f, 1.0f);
        const std::vector<float> hostBias = ROCmKernels::Tests::RandomValues<float>(withBias ? columns : 0, seed + 2, -1.0f, 1.0f);

        std::vector<__half> storageInput(inputElements);
        std::vector<__half> storageWeight(weightElements);
        std::vector<__half> storageBias(hostBias.size());
        for (std::size_t index = 0; index < inputElements; ++index) storageInput[index] = __float2half_rn(hostInput[index]);
        for (std::size_t index = 0; index < weightElements; ++index) storageWeight[index] = __float2half_rn(hostWeight[index]);
        for (std::size_t index = 0; index < hostBias.size(); ++index) storageBias[index] = __float2half_rn(hostBias[index]);

        // T:Transposed selects weight[column][k], the torch.nn.Linear layout.
        auto weightAt = [&](const int k, const int column) -> float {
            const std::size_t index = Transposed
                    ? static_cast<std::size_t>(column) * inner + k
                    : static_cast<std::size_t>(k) * columns + column;
            return __half2float(storageWeight[index]);
        };

        std::vector<float> expected(outputElements);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                double sum = withBias ? __half2float(storageBias[column]) : 0.0;
                for (int k = 0; k < inner; ++k) {
                    sum += static_cast<double>(__half2float(storageInput[static_cast<std::size_t>(row) * inner + k])) * weightAt(k, column);
                }
                expected[static_cast<std::size_t>(row) * columns + column] =
                        static_cast<float>(Activate ? ReferenceSiLU(sum) : sum);
            }
        }

        std::vector<__half> paddedInput(inputElements + pointerOffset);
        std::vector<__half> paddedWeight(weightElements + pointerOffset);
        std::copy(storageInput.begin(), storageInput.end(), paddedInput.begin() + pointerOffset);
        std::copy(storageWeight.begin(), storageWeight.end(), paddedWeight.begin() + pointerOffset);

        ROCmKernels::DeviceBuffer<__half> deviceInput(paddedInput.size());
        ROCmKernels::DeviceBuffer<__half> deviceWeight(paddedWeight.size());
        ROCmKernels::DeviceBuffer<__half> deviceBias(withBias ? columns : 0);
        ROCmKernels::DeviceBuffer<float> deviceFloatOutput(FloatOut ? outputElements : 0);
        ROCmKernels::DeviceBuffer<__half> deviceHalfOutput(FloatOut ? 0 : outputElements);

        deviceInput.CopyFromHost(paddedInput.data(), paddedInput.size());
        deviceWeight.CopyFromHost(paddedWeight.data(), paddedWeight.size());
        if (withBias) deviceBias.CopyFromHost(storageBias.data(), storageBias.size());

        const void *input = deviceInput.Data() + pointerOffset;
        const void *weight = deviceWeight.Data() + pointerOffset;
        const __half *bias = withBias ? deviceBias.Data() : nullptr;
        void *output = FloatOut ? static_cast<void *>(deviceFloatOutput.Data()) : static_cast<void *>(deviceHalfOutput.Data());

        if constexpr (FloatOut) {
            ROCmKernels::Kernels::LinearWmmaFp32Out(input, weight, bias, output, rows, columns, inner);
        } else if constexpr (Transposed) {
            if constexpr (Activate) ROCmKernels::Kernels::LinearActWmmaNT(input, weight, bias, output, rows, columns, inner);
            else ROCmKernels::Kernels::LinearWmmaNT(input, weight, bias, output, rows, columns, inner);
        } else {
            if constexpr (Activate) ROCmKernels::Kernels::LinearActWmma(input, weight, bias, output, rows, columns, inner);
            else ROCmKernels::Kernels::LinearWmma(input, weight, bias, output, rows, columns, inner);
        }
        ROCMKERNELS_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> actual(outputElements);
        if constexpr (FloatOut) {
            deviceFloatOutput.CopyToHost(actual.data(), actual.size());
        } else {
            std::vector<__half> halfOutput(outputElements);
            deviceHalfOutput.CopyToHost(halfOutput.data(), halfOutput.size());
            for (std::size_t index = 0; index < outputElements; ++index) actual[index] = __half2float(halfOutput[index]);
        }

        ROCmKernels::Tests::CheckClose(expected, actual, tolerance);
    }
} // namespace

TEST_CASE("WMMA linear matches the reference", "[generic][linear][wmma]") {
    SECTION("K-major weight") {
        SECTION("tailed matrix with bias") { RunWmmaCase<false, true, false>(17, 19, 23, true, 301); }
        SECTION("tailed matrix without bias") { RunWmmaCase<false, true, false>(17, 19, 23, false, 302); }
        SECTION("full tile") { RunWmmaCase<false, true, false>(64, 64, 32, true, 303); }
        SECTION("multiple tiles with tails") { RunWmmaCase<false, false, false>(65, 67, 31, true, 304); }
        SECTION("offset pointer falls back to scalar staging") { RunWmmaCase<false, true, false>(96, 96, 40, true, 305, 1); }
        SECTION("fp32 output") { RunWmmaCase<false, false, true>(96, 96, 64, true, 306); }
    }

    SECTION("column-major weight") {
        SECTION("tailed matrix with bias") { RunWmmaCase<true, true, false>(17, 19, 23, true, 401); }
        SECTION("tailed matrix without bias") { RunWmmaCase<true, true, false>(17, 19, 23, false, 402); }
        SECTION("full tile") { RunWmmaCase<true, true, false>(64, 64, 32, true, 403); }
        SECTION("multiple tiles with tails") { RunWmmaCase<true, false, false>(65, 67, 31, true, 404); }
        SECTION("offset pointer falls back to scalar staging") { RunWmmaCase<true, true, false>(96, 96, 40, true, 405, 1); }
    }

    SECTION("deep-K narrow-N grouped order") {
        SECTION("K-major") { RunWmmaCase<false, true, false>(64, 128, 2048, true, 901, 0, 5e-2); }
        SECTION("column-major") { RunWmmaCase<true, true, false>(64, 128, 2048, true, 902, 0, 5e-2); }
        SECTION("column-major with tails") { RunWmmaCase<true, false, false>(67, 128, 1031, true, 903, 0, 5e-2); }
    }
}

TEST_CASE("The WMMA path reports availability for the running device", "[generic][linear][wmma]") {
    const bool supported = ROCmKernels::Kernels::LinearWmmaSupported();
    const bool rdna4 = ROCmKernels::Kernels::IsRdna4();
    INFO("build target " << ROCmKernels::Kernels::BuildTarget());
    CHECK(supported == (rdna4 && ROCmKernels::Kernels::HasWmma()));
}
