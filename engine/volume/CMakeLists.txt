# Header-only data layer: the sparse voxel octree, bricks, and edits. Pure data
# with no GPU or windowing dependency, so it is fully unit-testable on its own.
add_library(vx_volume INTERFACE)
add_library(vx::volume ALIAS vx_volume)

target_include_directories(vx_volume INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vx_volume INTERFACE vx::core)
target_compile_features(vx_volume INTERFACE cxx_std_23)
