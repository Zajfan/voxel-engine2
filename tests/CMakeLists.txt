add_executable(vx_tests
    CoreTests.cpp
    VolumeTests.cpp
    MeshTests.cpp
    SurfaceNetsTests.cpp
    GreedyMesherTests.cpp
    LodTests.cpp
    CullingTests.cpp
)

target_link_libraries(vx_tests
    PRIVATE vx::core vx::volume vx::mesh vx::render doctest::doctest vx_warnings
)

target_compile_features(vx_tests PRIVATE cxx_std_23)

add_test(NAME vx_tests COMMAND vx_tests)
