cmake_minimum_required(VERSION 3.24)
project(VoxelEngine VERSION 0.0.1 LANGUAGES CXX)

# ---- Standard ----------------------------------------------------------------
# C++23 is the hard baseline. C++26 features are picked up opportunistically
# behind feature detection (see ARCHITECTURE.md) and never required here.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- Options -----------------------------------------------------------------
option(VX_BUILD_TESTS "Build unit tests" ON)
option(VX_ENABLE_VALIDATION "Enable Vulkan validation layers" ON)

# ---- Shared warning flags ----------------------------------------------------
# Deliberately no -Werror in Phase 0: third-party headers (vk-bootstrap) would
# otherwise break the build. Tighten this once the engine code stabilises.
add_library(vx_warnings INTERFACE)
if(MSVC)
    target_compile_options(vx_warnings INTERFACE /W4)
else()
    target_compile_options(vx_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

include(cmake/Dependencies.cmake)

# ---- Engine layers (built bottom-up) -----------------------------------------
add_subdirectory(engine/core)
add_subdirectory(engine/volume)
add_subdirectory(engine/mesh)
add_subdirectory(engine/rhi)
add_subdirectory(engine/render)
add_subdirectory(engine/engine)

# ---- Applications ------------------------------------------------------------
add_subdirectory(apps/sandbox)

# ---- Tests -------------------------------------------------------------------
if(VX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
