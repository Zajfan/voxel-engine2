# Third-party dependencies, fetched at configure time so the project builds with
# nothing more than a compiler, CMake, and the system Vulkan loader/headers.
include(FetchContent)

# ---- GLFW (windowing) --------------------------------------------------------
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
# This dev host has X11 dev libs but no wayland-protocols, so build X11 only.
# X11 backend runs fine under XWayland; flip these once Wayland deps are present.
set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_X11 ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)

# ---- glm (math) --------------------------------------------------------------
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG 1.0.1
    GIT_SHALLOW TRUE
)

# ---- vk-bootstrap (Vulkan init boilerplate) ----------------------------------
FetchContent_Declare(
    vk_bootstrap
    GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
    GIT_TAG v1.4.352
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(glfw glm vk_bootstrap)

# ---- doctest (unit tests) ----------------------------------------------------
if(VX_BUILD_TESTS)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG v2.4.11
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(doctest)
endif()

# ---- Vulkan (from the system / SDK) ------------------------------------------
find_package(Vulkan REQUIRED)
