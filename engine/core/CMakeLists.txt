add_library(vx_core
    src/Log.cpp
)
add_library(vx::core ALIAS vx_core)

target_include_directories(vx_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# glm is wired in here so the math types are available to every layer above,
# even though Phase 0 does not yet use them.
target_link_libraries(vx_core
    PUBLIC  glm::glm
    PRIVATE vx_warnings
)

# Configure glm for Vulkan everywhere it is used: clip-space depth is [0,1].
target_compile_definitions(vx_core PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE)

target_compile_features(vx_core PUBLIC cxx_std_23)
