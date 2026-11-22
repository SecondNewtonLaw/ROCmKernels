#pragma once

#include <hip/hip_runtime.h>

#include <cstring>

// RDNA4 (gfx12xx) has wave32 WMMA with 8-element fragments, and several
// instructions were renamed or reshaped relative to gfx10.3. ROCmKernels.Arch
// carries the build target so host and device code agree on what was compiled.
#if defined(ROCMKERNELS_ARCH_RDNA4)
#define ROCMKERNELS_HAS_WMMA 1
#define ROCMKERNELS_WARP_SIZE 32
#else
#define ROCMKERNELS_HAS_WMMA 0
#define ROCMKERNELS_WARP_SIZE 32
#endif

namespace ROCmKernels::Kernels {
    /// Name of the target the library was compiled for ("gfx1031", "gfx1200", ...).
    inline const char *BuildTarget() {
#ifdef ROCMKERNELS_GPU_TARGET_NAME
        return ROCMKERNELS_GPU_TARGET_NAME;
#else
        return "unknown";
#endif
    }

    /// True when this library build can issue RDNA4 WMMA instructions.
    [[nodiscard]] inline bool HasWmma() { return ROCMKERNELS_HAS_WMMA != 0; }

    /// True when the selected device is RDNA4 (gfx1200, gfx1201, gfx12xx).
    /// Cached per thread: the answer only changes when the caller switches device.
    [[nodiscard]] inline bool IsRdna4() {
        static thread_local int cachedDevice = -1;
        static thread_local bool cachedAnswer = false;

        int device = 0;
        if (hipGetDevice(&device) != hipSuccess) return false;
        if (device == cachedDevice) return cachedAnswer;

        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) return false;

        cachedAnswer = std::strncmp(properties.gcnArchName, "gfx12", 5) == 0;
        cachedDevice = device;
        return cachedAnswer;
    }

    /// True when the device is one of the RDNA2 gfx10 targets this library started on.
    [[nodiscard]] inline bool IsRdna2() {
        static thread_local int cachedDevice = -1;
        static thread_local bool cachedAnswer = false;

        int device = 0;
        if (hipGetDevice(&device) != hipSuccess) return false;
        if (device == cachedDevice) return cachedAnswer;

        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) return false;

        cachedAnswer = std::strncmp(properties.gcnArchName, "gfx10", 5) == 0;
        cachedDevice = device;
        return cachedAnswer;
    }
} // namespace ROCmKernels::Kernels
