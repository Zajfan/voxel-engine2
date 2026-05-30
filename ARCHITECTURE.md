# Voxel Engine — Architecture

> Working title / root namespace: `vx` *(placeholder — see Open Decisions)*
> Standard: **C++23 baseline, C++26 opportunistic** (see Compiler Baseline)

## Vision

A general-purpose voxel engine for building **any voxel-based graphics or game** — not
a Minecraft clone. The engine treats a voxel as *a volume sample on a grid*; the cube is
merely the default way to draw it. Storage and rendering are kept strictly separate so
that voxel size, level of detail, and surface shape become configuration and strategy
choices rather than rewrites.

### Non-goals (for now)
- Not a game; it is the engine + SDK that games and graphics tools are built on.
- Not locked to one renderer, one voxel size, or cubes-only output.
- Not chasing C++26-only features at the cost of cross-platform portability.

## Locked decisions (from design Q&A)

| Topic | Decision |
|-------|----------|
| First renderer | **Hybrid** — build the RHI + renderer abstraction first (Vulkan backend, simple cube rasterizer as proof), then add meshing and ray-marching as strategies. |
| Voxel sizes | **Multi-resolution within one world** (LOD via octree) **+ sub-voxel detail** (geometry finer than the grid cell, via deeper tree levels). |
| Voxel shapes | **Cubes first**, with the meshing layer designed so other shapes (smooth surfaces, slopes, alt-lattices) slot in later. |
| Platform | **Cross-platform via an abstract RHI** from day one; Vulkan is the first backend (Linux/Fedora dev host), D3D12 / Metal / WebGPU later. |

## Keystone: Sparse Voxel Octree with brick leaves

All four decisions point to one structure — an **SVO whose leaf nodes are dense bricks**
(e.g. 8³ or 16³ voxels), a.k.a. a *brickmap*:

- **Multi-resolution / LOD** — octree levels *are* the LODs. Render coarse interior
  nodes when far, descend when near. Free.
- **Sub-voxel detail** — let the tree descend deeper only where detail exists. Local,
  sparse, no global cost.
- **Sparse memory** — empty space is a null child and costs nothing; enables huge worlds.
- **Ray-marching (later)** — an SVO is exactly the structure a GPU ray-marcher traverses
  (hierarchical DDA). The future "graphics fidelity" renderer wants this in GPU memory.
- **Meshing (now)** — a brick is a dense grid, so greedy cube meshing per brick per LOD
  level is fast and simple.

A brick is modelled as a `std::mdspan<Voxel, extents<N,N,N>>` view over pooled storage —
zero-overhead multi-dimensional access (C++23).

## Layered architecture

Dependencies point downward only. Each layer is testable without the layers above it.

| Layer | Module | Responsibility |
|-------|--------|----------------|
| 0 | `vx::core` | Math, memory/arena/pool allocators, job system, logging, error handling (`std::expected`), handles/IDs, platform abstraction. No graphics, no voxels. |
| 1 | `vx::volume` | **The voxel data model.** SVO + brick storage, voxel attribute schema (material, density, …), spatial addressing across resolutions, edits/CSG, streaming, serialization. Renderer- and window-agnostic. |
| 2 | `vx::mesh` | Voxel data → renderable representation. `MeshingStrategy` concept. First strategy: greedy cube mesher. Later: dual contouring / marching cubes (smooth), block-model mesher (slopes). |
| 3 | `vx::rhi` | Render Hardware Interface: Device, Swapchain, Buffer, Texture, Pipeline, CommandList, Shader, bind model. Backends: `vulkan` first; `d3d12` / `metal` / `webgpu` later. |
| 4 | `vx::render` | Frame graph + render strategies over RHI: (a) cube rasterizer first, (b) mesh rasterizer, (c) SVO ray-marcher (compute). Camera, octree-driven culling + LOD selection. |
| 5 | `vx::engine` | Scene/world management, main loop, time, input, asset pipeline, optional ECS. The runtime. |
| 6 | apps/tools | Windowing (GLFW or SDL3), viewer/editor, sample games, the public SDK surface. |

### Cross-cutting
- **Strategy registration** — meshers, renderers, and world generators register through
  concept-constrained interfaces so third parties can extend "any voxel graphics/game".
- **Job system** (Layer 0) drives meshing, streaming, and render submission.
- **Shaders** — author once, compile per backend (Slang or GLSL/HLSL → SPIR-V to start).

## C++23/26 feature map

| Feature | Std | Used for |
|---------|-----|----------|
| `std::mdspan` | C++23 | Brick views, multi-dim grid access. *Feature-gated via `__has_include(<mdspan>)`: libstdc++ 15 does not ship it yet, so `Brick::AsView()` lights up only where the toolchain provides it; `Get`/`Set`/`Data` are the always-available path.* |
| Concepts | C++20/23 | `VoxelStorage`, `MeshingStrategy`, `RhiBackend`, `VoxelAttribute` — zero-cost static polymorphism on hot paths. |
| `std::expected` | C++23 | Error handling across RHI / asset I/O without hot-path exceptions. |
| Ranges / views | C++23 | Chunk iteration, meshing pipelines. |
| `std::flat_map` / `flat_set` | C++23 | Cache-friendly octree node maps. |
| `[[assume]]`, `std::span` | C++23 | Optimizer hints in DDA traversal; non-owning buffers. |
| `std::simd` | C++26 | Meshing, DDA, SDF eval. *Behind feature detection.* |
| `std::execution` (senders) | C++26 | Possible job-system alignment. *Opportunistic.* |
| Reflection | C++26 | Voxel-attribute serialization, RHI resource binding. *Opportunistic.* |

### Compiler baseline
Target **C++23** as the hard requirement (GCC 14+/Clang 18+: `mdspan`, `expected`,
`flat_map` available). Treat **C++26** features as opportunistic, gated behind feature
macros, so cross-platform builds never *require* a bleeding-edge compiler. **Modules**
are tempting but CMake + compiler support remains rough — start header-based; experiment
with modules per-library without making the build depend on them.

## Phased roadmap

Build **vertically thin first** so every abstraction is validated by a real consumer
before it calcifies, then deepen each layer.

- **Phase 0 — Skeleton & toolchain.** CMake (C++23), layer directory layout, dependency
  strategy (FetchContent/vcpkg: GLFW or SDL3, Vulkan SDK, VMA, glm or custom math,
  Slang/glslang, doctest/Catch2). Window opens, RHI device inits, screen clears.
- **Phase 1 — Volume core.** SVO + brick storage, attributes, get/set/edit, serialization,
  unit tests. Pure data, no rendering — built solid first.
- **Phase 2 — Cube rasterizer.** Greedy-mesh a brick → upload via RHI → draw, with camera
  + input. First voxels on screen; validates Layers 1→2→3→4 end to end.
- **Phase 3 — Multi-resolution / LOD.** Octree-driven LOD selection, streaming, frustum
  culling. Large worlds.
- **Phase 4 — Smooth meshing strategy.** Dual contouring / marching cubes — proves the
  meshing interface is real and is where non-cube shapes land.
- **Phase 5 — Ray-marched SVO renderer.** Compute-based fidelity path; second render
  strategy proving the renderer abstraction.
- **Phase 6 — Engine/runtime + SDK + 2nd RHI backend.** Scene, ECS-lite, asset pipeline,
  public API; add WebGPU or D3D12 to prove the RHI abstraction.

## Open decisions
- **Name & namespace** — `vx` is a placeholder. Org convention is PascalCase namespaces
  (e.g. `VersaEngine`); pick the engine's real name.
- **Windowing**: GLFW (minimal) vs SDL3 (input/audio/gamepad batteries included).
- **Math**: depend on glm vs a small in-house SIMD-friendly math lib.
- **Shader authoring**: Slang (modern multi-target) vs GLSL→SPIR-V (simplest now).
- **Dependency acquisition**: vcpkg vs CMake FetchContent.

## Conventions
Follows org coding guidelines: PascalCase types/functions, camelCase variables,
UPPER_SNAKE_CASE constants, Allman braces, 4-space indent, 120-col, namespaced.
