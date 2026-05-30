#pragma once

#include "vx/core/Types.hpp"

namespace vx::rhi
{
    struct ClearColor
    {
        f32 r = 0.0f;
        f32 g = 0.0f;
        f32 b = 0.0f;
        f32 a = 1.0f;
    };

    struct Extent2D
    {
        u32 width = 0;
        u32 height = 0;
    };

    // Column-major 4x4 matrix, layout-compatible with glm::mat4 so the render
    // layer can memcpy into it. The RHI does no matrix math itself.
    struct Mat4
    {
        f32 m[16];
    };

    // Standard vertex for Phase 2 rendering. Layout matches vx::mesh::Vertex.
    struct MeshVertex
    {
        f32 position[3];
        f32 normal[3];
        f32 color[4];
    };

    // Opaque GPU resource handles. 0 is always the invalid handle.
    enum class MeshHandle : u64
    {
        Invalid = 0
    };
    enum class PipelineHandle : u64
    {
        Invalid = 0
    };

    // One draw: a mesh and its precomputed model-view-projection matrix.
    struct DrawItem
    {
        MeshHandle mesh = MeshHandle::Invalid;
        Mat4 mvp{};
    };
}
