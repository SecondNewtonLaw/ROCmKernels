#include <ROCmKernels/Benchmark/Harness.hpp>

#include <ROCmKernels/Common/DeviceBuffer.hpp>
#include <ROCmKernels/Kernels/Generic/LinearActFast.hpp>
#include <ROCmKernels/Kernels/Generic/LinearWmma.hpp>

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

    // The training shapes from the step profile. The weight layout is chosen by
    // the case: K-major is weight[k][column], NT is weight[column][k].
    constexpr Shape kShapes[] = {
        {4096, 4096, 1024, "4096x4096x1024"},
        {8192, 8192, 128, "ffn up 8192x8192x128"},
        {8192, 128, 8192, "ffn down 8192x128x8192"},
        {8192, 64, 8192, "probe down n64 8192x64x8192"},
        {8192, 384, 128, "qkv 8192x384x128"},
        {8192, 128, 128, "o 8192x128x128"},
    };

    struct LinearState {
        void Initialize(const Shape &shape) {
            const std::size_t inputElements = static_cast<std::size_t>(shape.rows) * shape.inner;
            const std::size_t weightElements = static_cast<std::size_t>(shape.inner) * shape.columns;
            const std::size_t outputElements = static_cast<std::size_t>(shape.rows) * shape.columns;

            this->input.Resize(inputElements);
            this->weight.Resize(weightElements);
            this->bias.Resize(shape.columns);
            this->output.Resize(outputElements);

            std::vector<__half> hostInput(inputElements, __float2half_rn(0.5f));
            std::vector<__half> hostWeight(weightElements, __float2half_rn(0.25f));
            std::vector<__half> hostBias(shape.columns, __float2half_rn(0.125f));

            this->input.CopyFromHost(hostInput.data(), hostInput.size());
            this->weight.CopyFromHost(hostWeight.data(), hostWeight.size());
            this->bias.CopyFromHost(hostBias.data(), hostBias.size());
        }

        ROCmKernels::DeviceBuffer<__half> input;
        ROCmKernels::DeviceBuffer<__half> weight;
        ROCmKernels::DeviceBuffer<__half> bias;
        ROCmKernels::DeviceBuffer<__half> output;
    };

    template<bool Transposed, bool Wmma>
    ROCmKernels::Benchmark::Case MakeCase(const Shape &shape) {
        const auto state = std::make_shared<LinearState>();
        const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
        const std::uint64_t bytesMoved = (static_cast<std::uint64_t>(shape.rows) * shape.inner +
                static_cast<std::uint64_t>(shape.inner) * shape.columns + outputElements) * sizeof(__half);

        std::string name = Wmma ? "LinearActWmma fp16 " : "LinearActFast fp16 ";
        name += shape.name;
        name += Transposed ? " nt" : " k-major";

        return ROCmKernels::Benchmark::Case{
            .name = name,
            .setup = [state, shape] { state->Initialize(shape); },
            .run =
                [state, shape](hipStream_t stream) {
                    if constexpr (Wmma) {
                        if constexpr (Transposed) {
                            ROCmKernels::Kernels::LinearActWmmaNT(state->input.Data(), state->weight.Data(), state->bias.Data(),
                                    state->output.Data(), shape.rows, shape.columns, shape.inner, stream);
                        } else {
                            ROCmKernels::Kernels::LinearActWmma(state->input.Data(), state->weight.Data(), state->bias.Data(),
                                    state->output.Data(), shape.rows, shape.columns, shape.inner, stream);
                        }
                    } else {
                        if constexpr (Transposed) {
                            ROCmKernels::Kernels::LinearActNT(state->input.Data(), state->weight.Data(), state->bias.Data(),
                                    state->output.Data(), shape.rows, shape.columns, shape.inner,
                                    ROCmKernels::Kernels::DType::Float16, stream);
                        } else {
                            ROCmKernels::Kernels::LinearActFast(state->input.Data(), state->weight.Data(), state->bias.Data(),
                                    state->output.Data(), shape.rows, shape.columns, shape.inner,
                                    ROCmKernels::Kernels::DType::Float16, stream);
                        }
                    }
                },
            .bytesMoved = bytesMoved,
            .bytesTouched = bytesMoved,
            .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
        };
    }

    struct Registrar {
        Registrar() {
            for (const Shape &shape : kShapes) {
                ROCmKernels::Benchmark::Register(MakeCase<false, false>(shape));
                ROCmKernels::Benchmark::Register(MakeCase<false, true>(shape));
                ROCmKernels::Benchmark::Register(MakeCase<true, false>(shape));
                ROCmKernels::Benchmark::Register(MakeCase<true, true>(shape));
            }

            // Epilogue-free variant of the square case, so the tiling can be
            // compared with a bare matmul (hipBLAS) rather than with bias and
            // SiLU folded in.
            const Shape shape{4096, 4096, 1024, "4096x4096x1024"};
            const auto state = std::make_shared<LinearState>();
            const std::uint64_t outputElements = static_cast<std::uint64_t>(shape.rows) * shape.columns;
            const std::uint64_t bytesMoved = (static_cast<std::uint64_t>(shape.rows) * shape.inner +
                    static_cast<std::uint64_t>(shape.inner) * shape.columns + outputElements) * sizeof(__half);
            ROCmKernels::Benchmark::Register(ROCmKernels::Benchmark::Case{
                .name = "LinearWmma fp16 4096x4096x1024 no epilogue",
                .setup = [state, shape] { state->Initialize(shape); },
                .run = [state, shape](hipStream_t stream) {
                    ROCmKernels::Kernels::LinearWmma(state->input.Data(), state->weight.Data(), nullptr, state->output.Data(), shape.rows,
                            shape.columns, shape.inner, stream);
                },
                .bytesMoved = bytesMoved,
                .bytesTouched = bytesMoved,
                .operations = 2 * static_cast<std::uint64_t>(shape.rows) * shape.columns * shape.inner,
            });
        }
    };

    [[maybe_unused]] const Registrar kRegistrar;
} // namespace
