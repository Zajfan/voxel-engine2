# Engine layer: scene management, main loop, time, input.
add_library(vx_engine INTERFACE)
add_library(vx::engine ALIAS vx_engine)

target_include_directories(vx_engine INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(vx_engine
    INTERFACE vx::core vx::volume vx::mesh vx::rhi vx::render glm::glm
)
