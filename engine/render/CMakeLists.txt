# Render layer: camera math and the cube render pipeline. Owns the shaders,
# which are compiled to SPIR-V at build time and loaded at runtime from a known
# build directory.
set(VX_RENDER_SHADER_DIR ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${VX_RENDER_SHADER_DIR})

set(VX_SHADER_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/cube.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/cube.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/cube_light.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/cube_light.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/wire.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/wire.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/raytrace.comp
)

set(VX_SHADER_OUTPUTS)
foreach(shader ${VX_SHADER_SOURCES})
    get_filename_component(name ${shader} NAME)
    set(spv ${VX_RENDER_SHADER_DIR}/${name}.spv)
    add_custom_command(
        OUTPUT ${spv}
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} ${shader} -o ${spv}
        DEPENDS ${shader}
        COMMENT "Compiling shader ${name}"
        VERBATIM
    )
    list(APPEND VX_SHADER_OUTPUTS ${spv})
endforeach()

add_custom_target(vx_shaders DEPENDS ${VX_SHADER_OUTPUTS})

add_library(vx_render
    src/Pipeline.cpp
    src/VoxelSceneRenderer.cpp
    src/RayMarchRenderer.cpp
)
add_library(vx::render ALIAS vx_render)
add_dependencies(vx_render vx_shaders)

target_include_directories(vx_render PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vx_render
    PUBLIC  vx::core vx::rhi vx::volume glm::glm
    PRIVATE vx::mesh vx_warnings
)
target_compile_definitions(vx_render PRIVATE VX_SHADER_DIR="${VX_RENDER_SHADER_DIR}")
target_compile_features(vx_render PUBLIC cxx_std_23)
