# Voxel Engine

A general-purpose voxel engine for building **any** voxel-based graphics or game — not a
Minecraft clone. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the design and rationale.

> **Standard:** C++23 baseline (C++26 opportunistic).
> **Status:** Phase 3 — chunked rendering with octree LOD, bounded streaming, and
> frustum culling. The sandbox streams a voxel scene and orbits it.

## Layout

```
engine/core    foundation: types, logging, error handling (vx::core)
engine/volume  sparse voxel octree + bricks + LOD pyramid (vx::volume)
engine/mesh    culled-face cube meshing (vx::mesh)
engine/rhi     abstract render-hardware interface + Vulkan backend (vx::rhi)
engine/render  camera, cube pipeline, chunked LOD/streaming renderer (vx::render)
apps/sandbox   the demo app (voxel-sandbox)
tests          unit tests (doctest)
cmake          dependency wiring (FetchContent)
```

## Prerequisites (Linux)

- A C++23 compiler (GCC 14+ or Clang 18+)
- CMake 3.24+ and Ninja
- Vulkan loader + headers (Fedora: `vulkan-loader-devel vulkan-headers`)
- X11 dev libraries for GLFW (Fedora: `libX11-devel libXrandr-devel libXinerama-devel
  libXcursor-devel libXi-devel`)
- Optional but recommended: validation layers (Fedora: `vulkan-validation-layers`)

GLFW, glm, vk-bootstrap and doctest are fetched automatically at configure time.

## Build & run

```sh
cmake -S . -B build -G Ninja
cmake --build build
./build/bin/voxel-sandbox      # animated clear colour; close the window to exit
ctest --test-dir build         # run unit tests
```

### Options

| Option | Default | Effect |
|--------|---------|--------|
| `VX_BUILD_TESTS` | `ON` | Build the doctest unit tests. |
| `VX_ENABLE_VALIDATION` | `ON` | Enable Vulkan validation layers (falls back gracefully if absent). |
