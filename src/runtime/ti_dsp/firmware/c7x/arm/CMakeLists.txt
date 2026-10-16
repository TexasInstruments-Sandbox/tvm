# C7x Compute Service - ARM Client
#
# Build:
#   ./build.sh          - Cross-compile for ARM64
#   ./build.sh native   - Native compile (on target)

cmake_minimum_required(VERSION 3.10)
project(c7x_compute_arm CXX)

# Board/DDR -> SDK roots + shared-DMA phys base (single source of truth).
# Only cosmetic here: c7x_compute_client.cpp compares the kernel dma-buf
# phys against C7X_SHARED_PHYS_BASE purely for a stderr sanity warning; all
# real host<->DSP addressing uses the DSP virtual base and the kernel's
# dynamically-read carveout phys, so this client auto-adapts regardless.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/boards.cmake")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Shared library: IPC client + C++ Module runtime
# ---------------------------------------------------------------------------
# Sources for the shared library (no CLI code)
set(LIB_SOURCES
    src/c7x_compute_client.cpp
    src/rpmsg_wrapper.cpp
    src/c7x_runtime.cc
)

add_library(c7x_arm_runtime SHARED ${LIB_SOURCES})
target_include_directories(c7x_arm_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(c7x_arm_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../common
)

# DLPack headers — required by c7x_runtime.h.
# TVM repo root is 6 levels up: firmware/c7x/arm -> ti_dsp -> runtime -> src -> tvm
set(TVM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../..")
set(TVM_DLPACK_DIR "${TVM_ROOT}/3rdparty/tvm-ffi/3rdparty/dlpack/include")
if(NOT EXISTS "${TVM_DLPACK_DIR}/dlpack/dlpack.h")
    message(FATAL_ERROR "dlpack.h not found at: ${TVM_DLPACK_DIR} "
        "(is the tvm-ffi submodule checked out?)")
endif()
target_include_directories(c7x_arm_runtime PUBLIC "${TVM_DLPACK_DIR}")
target_link_libraries(c7x_arm_runtime PRIVATE pthread)
set_target_properties(c7x_arm_runtime PROPERTIES SOVERSION 1)
if(DEFINED C7X_SHARED_PHYS_BASE)
    target_compile_definitions(c7x_arm_runtime PRIVATE
        C7X_SHARED_PHYS_BASE=${C7X_SHARED_PHYS_BASE}ULL
    )
endif()
# AM62D selects its own shared-memory map (c7x_compute_protocol.h) and DMA
# heap carveout name (c7x_compute_client.cpp).
if(TVM_SOC STREQUAL "am62dx")
    target_compile_definitions(c7x_arm_runtime PRIVATE TVM_DSP_DEVICE_AM62DX)
endif()

# ---------------------------------------------------------------------------
# CLI executable — links the shared library (no logic change)
# ---------------------------------------------------------------------------
add_executable(c7x_compute src/c7x_compute_cli.cpp)
target_include_directories(c7x_compute PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../common
)
target_link_libraries(c7x_compute PRIVATE c7x_arm_runtime)

# ---------------------------------------------------------------------------
# Test binary — exercises c7x::Module C++ API on ARM
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_c7x_runtime.cpp")
    add_executable(test_c7x_runtime test/test_c7x_runtime.cpp)
    target_link_libraries(test_c7x_runtime PRIVATE c7x_arm_runtime)
    install(TARGETS test_c7x_runtime RUNTIME DESTINATION bin)
endif()

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------
install(TARGETS c7x_arm_runtime LIBRARY DESTINATION lib)
install(FILES include/c7x_runtime.h DESTINATION include)
install(TARGETS c7x_compute RUNTIME DESTINATION bin)
