add_library(vx_rhi
    src/vulkan/VulkanDevice.cpp
)
add_library(vx::rhi ALIAS vx_rhi)

target_include_directories(vx_rhi PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Vulkan is part of the public surface (the Vulkan create-info header exposes
# Vulkan types); vk-bootstrap is an implementation detail.
target_link_libraries(vx_rhi
    PUBLIC  vx::core Vulkan::Vulkan
    PUBLIC  glm::glm
    PRIVATE vk-bootstrap::vk-bootstrap vx_warnings
)

target_compile_features(vx_rhi PUBLIC cxx_std_23)
