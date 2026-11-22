# HIP runtime and the flags for Clang's HIP front-end.
#
# CMake's HIP language needs the hip-lang package, which the pip ROCm wheels do
# not ship. .hip files are compiled as C++ with -x hip instead.

if (NOT ROCM_PATH)
    message(FATAL_ERROR "ROCM_PATH is not set. Configure through cmake/ROCmToolchain.cmake or pass -DROCM_PATH=<root>.")
endif ()

set(ROCM_HIP_INCLUDE_DIR "${ROCM_PATH}/include" CACHE PATH "HIP headers")
set(ROCM_HIP_LIBRARY_DIR "${ROCM_PATH}/lib" CACHE PATH "HIP runtime libraries")
set(ROCM_HIP_RUNTIME_BIN_DIR "${ROCM_PATH}/bin" CACHE PATH "HIP runtime binaries")

add_library(ROCmKernels.Hip INTERFACE)
target_include_directories(ROCmKernels.Hip SYSTEM INTERFACE "${ROCM_HIP_INCLUDE_DIR}")
target_compile_definitions(ROCmKernels.Hip INTERFACE "__HIP_PLATFORM_AMD__")
target_link_directories(ROCmKernels.Hip INTERFACE "${ROCM_HIP_LIBRARY_DIR}")
target_link_libraries(ROCmKernels.Hip INTERFACE amdhip64)

# The GPU the kernels are compiled for. An empty value detects the card the
# runtime sees, which is the right answer on a single-GPU machine. Pass
# -DROCMKERNELS_GPU_TARGET=gfx1031 (or gfx1200) to cross-compile for another
# card; the device libraries for that target still have to exist in ROCm.
set(ROCMKERNELS_GPU_TARGET "" CACHE STRING "AMDGPU target to compile for, for example gfx1031 or gfx1200.")

if (NOT ROCMKERNELS_GPU_TARGET)
    find_program(ROCMKERNELS_AMDGPU_ARCH NAMES amdgpu-arch amdgpu-arch.exe
            HINTS "${ROCM_PATH}/bin" "${ROCM_PATH}/lib/llvm/bin")
    if (ROCMKERNELS_AMDGPU_ARCH)
        execute_process(COMMAND "${ROCMKERNELS_AMDGPU_ARCH}" OUTPUT_VARIABLE _rocmkernels_detected_arch
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _rocmkernels_arch_result)
        if (_rocmkernels_arch_result EQUAL 0 AND _rocmkernels_detected_arch)
            # amdgpu-arch prints one target per line; the first one is the device
            # the build will run on. Ignore feature suffixes such as ":sramecc-".
            string(REGEX REPLACE "[\r\n].*" "" _rocmkernels_detected_arch "${_rocmkernels_detected_arch}")
            string(REGEX REPLACE ":.*" "" _rocmkernels_detected_arch "${_rocmkernels_detected_arch}")
            set(ROCMKERNELS_GPU_TARGET "${_rocmkernels_detected_arch}" CACHE STRING "AMDGPU target to compile for, for example gfx1031 or gfx1200." FORCE)
        endif ()
    endif ()

    if (NOT ROCMKERNELS_GPU_TARGET)
        message(WARNING "Could not detect a GPU target; building for gfx1031. Set ROCMKERNELS_GPU_TARGET to override.")
        set(ROCMKERNELS_GPU_TARGET "gfx1031" CACHE STRING "AMDGPU target to compile for, for example gfx1031 or gfx1200." FORCE)
    endif ()
endif ()

string(REGEX REPLACE "^gfx" "" _rocmkernels_isa "${ROCMKERNELS_GPU_TARGET}")
if (NOT EXISTS "${ROCM_BITCODE_DIR}/oclc_isa_version_${_rocmkernels_isa}.bc")
    message(FATAL_ERROR "ROCm at '${ROCM_PATH}' has no device library for ${ROCMKERNELS_GPU_TARGET}.")
endif ()

# RDNA4 renamed several instructions and changed the WMMA fragment layout, so
# the kernels need one compile-time switch instead of testing every gfx12 sku.
string(REGEX MATCH "^gfx12" _rocmkernels_is_rdna4 "${ROCMKERNELS_GPU_TARGET}")
if (_rocmkernels_is_rdna4)
    set(ROCMKERNELS_ARCH_DEFINITIONS "ROCMKERNELS_ARCH_RDNA4=1")
else ()
    set(ROCMKERNELS_ARCH_DEFINITIONS "ROCMKERNELS_ARCH_RDNA2=1")
endif ()

set(ROCMKERNELS_HIP_COMPILE_OPTIONS
        "-x" "hip"
        "--rocm-device-lib-path=${ROCM_BITCODE_DIR}"
        "--offload-arch=${ROCMKERNELS_GPU_TARGET}"
        # The imported kernels were validated without FMA contraction.
        "-ffp-contract=off"
        # MSVC 14.50 makes the C++23 <cmath> predicates constexpr, and Clang's
        # HIP front-end therefore infers them host+device, which collides with
        # its own __device__ overloads. Compile the HIP translation units with
        # the C++20 library surface (language standard unchanged) so those
        # functions stay host-only. Kernels use no C++23 library types.
        "-D_HAS_CXX23=0"
        # CMake's dependency scanner reuses these flags without -x hip.
        "-Qunused-arguments"
)

# AMD's RDNA GEMM kernels run workgroups in CU mode: one workgroup per CU and
# one 32-bank set of the 64 LDS banks. The default WGP mode spreads a workgroup
# over the whole WGP, which changes both the bank mapping and the wave packing.
option(ROCMKERNELS_CU_MODE "Compile RDNA4 kernels in CU wave mode rather than WGP mode." OFF)
if (_rocmkernels_is_rdna4 AND ROCMKERNELS_CU_MODE)
    list(APPEND ROCMKERNELS_HIP_COMPILE_OPTIONS "-mcumode")
endif ()

# Both the kernel library and everything that includes its headers need the
# target macro, so it is an interface definition on the exported include target.
add_library(ROCmKernels.Arch INTERFACE)
target_compile_definitions(ROCmKernels.Arch INTERFACE ${ROCMKERNELS_ARCH_DEFINITIONS}
        "ROCMKERNELS_GPU_TARGET_NAME=\"${ROCMKERNELS_GPU_TARGET}\"")
target_link_libraries(ROCmKernels.Hip INTERFACE ROCmKernels.Arch)

function(rocmkernels_enable_hip_source source_file)
    set_source_files_properties("${source_file}" PROPERTIES
            LANGUAGE CXX
            COMPILE_OPTIONS "${ROCMKERNELS_HIP_COMPILE_OPTIONS}")
endfunction()

option(ROCMKERNELS_COPY_HIP_RUNTIME "Copy the HIP runtime DLLs next to built executables." ON)

# The application directory wins over PATH, so the copy keeps the binaries on
# the runtime they were linked against.
if (WIN32)
    file(GLOB _rocm_hip_runtime_dlls "${ROCM_HIP_RUNTIME_BIN_DIR}/amdhip64*.dll")
    foreach (_dll_name amd_comgr.dll rocm_kpack.dll)
        if (EXISTS "${ROCM_HIP_RUNTIME_BIN_DIR}/${_dll_name}")
            list(APPEND _rocm_hip_runtime_dlls "${ROCM_HIP_RUNTIME_BIN_DIR}/${_dll_name}")
        endif ()
    endforeach ()
    set(ROCM_HIP_RUNTIME_LIBRARIES "${_rocm_hip_runtime_dlls}" CACHE INTERNAL "HIP runtime DLLs to deploy" FORCE)
endif ()

function(rocmkernels_deploy_hip_runtime target)
    if (NOT WIN32 OR NOT ROCMKERNELS_COPY_HIP_RUNTIME)
        return()
    endif ()

    foreach (_runtime_library IN LISTS ROCM_HIP_RUNTIME_LIBRARIES)
        add_custom_command(TARGET ${target} POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_runtime_library}" "$<TARGET_FILE_DIR:${target}>"
                VERBATIM)
    endforeach ()
endfunction()
