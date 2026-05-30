add_executable(vx_sandbox
    src/Main.cpp
)

target_link_libraries(vx_sandbox
    PRIVATE vx::core vx::volume vx::mesh vx::rhi vx::render glfw vx_warnings
)

if(VX_ENABLE_VALIDATION)
    target_compile_definitions(vx_sandbox PRIVATE VX_ENABLE_VALIDATION)
endif()

target_compile_features(vx_sandbox PRIVATE cxx_std_23)
set_target_properties(vx_sandbox PROPERTIES OUTPUT_NAME "voxel-sandbox")
