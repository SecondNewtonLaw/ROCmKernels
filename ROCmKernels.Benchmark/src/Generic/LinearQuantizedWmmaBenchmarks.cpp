#include <ROCmKernels/Benchmark/Harness.hpp>

#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearBf16Wmma.hpp>
#include <ROCmKernels/Kernels/Generic/LinearFp8Wmma.hpp>
#include <ROCmKernels/Kernels/Generic/LinearInt4Wmma.hpp>
#include <ROCmKernels/Kernels/Generic/LinearInt8Wmma.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {
    struct Shape {
        int rows;
        int columns;
        int inner;
        const char *name;
    };

    constexpr Shape kShapes[] = {
        {4096, 4096, 1024, "4096x4096x1024"},
        {8192, 8192, 128, "ffn up 8192x8192x128"},
        {8192, 128, 8192, "ffn down 8192x128x8192"},
        {8192, 384, 128, "qkv 8192x384x128"},
        {8192, 128, 128, "o 8192x128x128"},
    };

    std::uint64_t OperandBytes(const Shape &shape) {
        return static_cast<std::uint64_t>(shape.rows) * shape.inner + static_cast<std::uint64_t>(shape.inner) * shape.columns;
    }

    struct Bf16State {
        void Initialize(const Shape &shape) {
            const std::size_t inputElements = static_cast<std::size_t>(shape.rows) * shape.inner;
            const std::size_t weightElements = static_cast<std::size_t>(shape.inner) * shape.columns;
            this->input.Resize(inputElements);
            this->weight.Resize(weightElements);
            this->bias.Resize(shape.columns);
            this->output.Resize(static_cast<std::size_t>(shape.rows) * shape.columns);

            const std::vector<std::uint16_t> hostInput(inputElements, 0x3f00u);
            const std::vector<std::uint16_t> hostWeight(weightElements, 0x3e80u);
            const std::vector<std::uint16_t> hostBias(shape.columns, 0x3e00u);
            this->input.CopyFromHost(hostInput.data(), hostInput.size());
            this->weight.CopyFromHost(hostWeight.data(), hostWeight.size());
            this->bias.CopyFromHost(hostBias.data(), hostBias.size());
        }

        ROCmKernels::DeviceBuffer<std::uint16_t> input;
        ROCmKernels::DeviceBuffer<std::uint16_t> weight;
        ROCmKernels::DeviceBuffer<std::uint16_t> bias;
        ROCmKernels::DeviceBuffer<std::uint16_t> output;
    };

    struct Int8State {
        void Initialize(const Shape &shape) {
            const std::size_t inputElements = static_cast<std::size_t>(shape.rows) * shape.inner;
            const std::size_t weightElements = static_cast<std::size_t>(shape.inner) * shape.columns;
            this->input.Resize(inputElements);
            this->weight.Resize(weightElements);
            this->bias.Resize(shape.columns);
            this->output.Resize(static_cast<std::size_t>(shape.rows) * shape.columns);

            const std::vector<std::int8_t> hostInput(inputElements, 1);
            const std::vector<std::int8_t> hostWeight(weightElements, 1);
            const std::vector<float> hostBias(shape.columns, 0.125f);
            this->input.CopyFromHost(hostInput.data(), hostInput.size());
            this->weight.CopyFromHost(hostWeight.data(), hostWeight.size());
            this->bias.CopyFromHost(hostBias.data(), hostBias.size());
        }

        ROCmKernels::DeviceBuffer<std::int8_t> input;
        ROCmKernels::DeviceBuffer<std::int8_t> weight;
        ROCmKernels::DeviceBuffer<float> bias;
        ROCmKernels::DeviceBuffer<__half> output;
    };

    struct Fp8State {
        void Initialize(const Shape &shape) {
            const std::size_t inputElements = static_cast<std::size_t>(shape.rows) * shape.inner;
            const std::size_t weightElements = static_cast<std::size_t>(shape.inner) * shape.columns;
            this->input.Resize(inputElements);
            this->weight.Resize(weightElements);
            this->bias.Resize(shape.columns);
            this->output.Resize(static_cast<std::size_t>(shape.rows) * shape.columns);

            // 0x38 is 1.0 in OCP E4M3, 0x30 is 0.5.
            const std::vector<std::uint8_t> hostInput(inputElements, 0x38u);
            const std::vector<std::uint8_t> hostWeight(weightElements, 0x30u);
            const std::vector<float> hostBias(shape.columns, 0.125f);
            this->input.CopyFromHost(hostInput.data(), hostInput.size());
            this->weight.CopyFromHost(hostWeight.data(), hostWeight.size());
            this->bias.CopyFromHost(hostBias.data(), hostBias.size());
        }

        ROCmKernels::DeviceBuffer<std::uint8_t> input;
        ROCmKernels::DeviceBuffer<std::uint8_t> weight;
        ROCmKernels::DeviceBuffer<float> bias;
        ROCmKernels::DeviceBuffer<__half> output;
    };

    ROCmKernels::Benchmark::Case MakeBf16Case(const Shape &shape) {
        const auto state = std::make_shared<Bf16State>();
        const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
        const std::uint64_t bytes = (OperandBytes(shape) + outputElements) * 2;

        return ROCmKernels::Benchmark::Case{
            .name = std::string("LinearActBf16Wmma bf16 ") + shape.name,
            .setup = [state, shape] { state->Initialize(shape); },
            .run =
                [state, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearActBf16Wmma(state->input.Data(), state->weight.Data(), state->bias.Data(),
                            state->output.Data(), shape.rows, shape.columns, shape.inner, stream);
                },
            .bytesMoved = bytes,
            .bytesTouched = bytes,
            .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
        };
    }

    ROCmKernels::Benchmark::Case MakeInt8Case(const Shape &shape) {
        const auto state = std::make_shared<Int8State>();
        const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
        const std::uint64_t bytes = OperandBytes(shape) + outputElements * 2;

        return ROCmKernels::Benchmark::Case{
            .name = std::string("LinearInt8Wmma int8 ") + shape.name,
            .setup = [state, shape] { state->Initialize(shape); },
            .run =
                [state, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearInt8WmmaDequant(state->input.Data(), state->weight.Data(), state->bias.Data(),
                            state->output.Data(), shape.rows, shape.columns, shape.inner, 1.0f / 64.0f,
                            ROCmKernels::Kernels::DType::Float16, false, stream);
                },
            .bytesMoved = bytes,
            .bytesTouched = bytes,
            .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
        };
    }

    ROCmKernels::Benchmark::Case MakeFp8Case(const Shape &shape) {
        const auto state = std::make_shared<Fp8State>();
        const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
        const std::uint64_t bytes = OperandBytes(shape) + outputElements * 2;

        return ROCmKernels::Benchmark::Case{
            .name = std::string("LinearFp8Wmma fp8 ") + shape.name,
            .setup = [state, shape] { state->Initialize(shape); },
            .run =
                [state, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearFp8Wmma(state->input.Data(), state->weight.Data(), state->bias.Data(),
                            state->output.Data(), shape.rows, shape.columns, shape.inner, 1.0f,
                            ROCmKernels::Kernels::DType::Float16, false, stream);
                },
            .bytesMoved = bytes,
            .bytesTouched = bytes,
            .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
        };
    }

    struct Int4State {
        void Initialize(const Shape &shape) {
            // Two int4 elements per byte, so the buffers are half the size.
            const std::size_t inputBytes = static_cast<std::size_t>(shape.rows) * shape.inner / 2;
            const std::size_t weightBytes = static_cast<std::size_t>(shape.inner) * shape.columns / 2;

            this->input.Resize(inputBytes);
            this->weight.Resize(weightBytes);
            this->bias.Resize(shape.columns);
            this->output.Resize(static_cast<std::size_t>(shape.rows) * shape.columns);

            const std::vector<std::uint8_t> hostInput(inputBytes, 0x11);
            const std::vector<std::uint8_t> hostWeight(weightBytes, 0x11);
            const std::vector<float> hostBias(shape.columns, 0.125f);
            this->input.CopyFromHost(hostInput.data(), hostInput.size());
            this->weight.CopyFromHost(hostWeight.data(), hostWeight.size());
            this->bias.CopyFromHost(hostBias.data(), hostBias.size());
        }

        ROCmKernels::DeviceBuffer<std::uint8_t> input;
        ROCmKernels::DeviceBuffer<std::uint8_t> weight;
        ROCmKernels::DeviceBuffer<float> bias;
        ROCmKernels::DeviceBuffer<__half> output;
    };

    ROCmKernels::Benchmark::Case MakeInt4Case(const Shape &shape) {
        const auto state = std::make_shared<Int4State>();
        const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
        const std::uint64_t bytes = OperandBytes(shape) / 2 + outputElements * 2;

        return ROCmKernels::Benchmark::Case{
            .name = std::string("LinearInt4Wmma int4 ") + shape.name,
            .setup = [state, shape] { state->Initialize(shape); },
            .run =
                [state, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearInt4WmmaDequant(state->input.Data(), state->weight.Data(), state->bias.Data(),
                            state->output.Data(), shape.rows, shape.columns, shape.inner, 1.0f / 64.0f,
                            ROCmKernels::Kernels::DType::Float16, false, stream);
                },
            .bytesMoved = bytes,
            .bytesTouched = bytes,
            .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
        };
    }

    struct Registrar {
        Registrar() {
            for (const Shape &shape : kShapes) {
                ROCmKernels::Benchmark::Register(MakeBf16Case(shape));
                ROCmKernels::Benchmark::Register(MakeInt8Case(shape));
                ROCmKernels::Benchmark::Register(MakeFp8Case(shape));
                ROCmKernels::Benchmark::Register(MakeInt4Case(shape));
            }

            // One E5M2 case next to the E4M3 square, and the epilogue-free bf16
            // case for the bare-matmul comparison.
            const Shape shape{4096, 4096, 1024, "4096x4096x1024"};
            const auto fp8State = std::make_shared<Fp8State>();
            const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
            const std::uint64_t fp8Bytes = OperandBytes(shape) + outputElements * 2;
            ROCmKernels::Benchmark::Register(ROCmKernels::Benchmark::Case{
                .name = "LinearFp8Wmma fp8-e5m2 4096x4096x1024",
                .setup = [fp8State, shape] { fp8State->Initialize(shape); },
                .run = [fp8State, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearFp8WmmaEx(fp8State->input.Data(), fp8State->weight.Data(), fp8State->bias.Data(),
                            fp8State->output.Data(), shape.rows, shape.columns, shape.inner, 1.0f,
                            ROCmKernels::Kernels::DType::Float16, false, ROCMKERNELS_FP8_E5M2, ROCMKERNELS_FP8_E5M2, stream);
                },
                .bytesMoved = fp8Bytes,
                .bytesTouched = fp8Bytes,
                .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
            });

            const auto state = std::make_shared<Bf16State>();
            const std::uint64_t bytes = (OperandBytes(shape) + outputElements) * 2;
            ROCmKernels::Benchmark::Register(ROCmKernels::Benchmark::Case{
                .name = "LinearBf16Wmma bf16 4096x4096x1024 no epilogue",
                .setup = [state, shape] { state->Initialize(shape); },
                .run = [state, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearBf16Wmma(state->input.Data(), state->weight.Data(), nullptr, state->output.Data(),
                            shape.rows, shape.columns, shape.inner, stream);
                },
                .bytesMoved = bytes,
                .bytesTouched = bytes,
                .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
            });
        }
    };

    [[maybe_unused]] const Registrar kRegistrar;
} // namespace
