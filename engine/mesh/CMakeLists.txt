# Header-only meshing layer: turns voxel data into renderable geometry. Pure
# CPU, no GPU dependency, so it is fully unit-testable on its own.
add_library(vx_mesh INTERFACE)
add_library(vx::mesh ALIAS vx_mesh)

target_include_directories(vx_mesh INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vx_mesh INTERFACE vx::core vx::volume)
target_compile_features(vx_mesh INTERFACE cxx_std_23)
