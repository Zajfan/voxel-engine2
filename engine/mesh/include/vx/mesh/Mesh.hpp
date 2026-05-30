#pragma once

#include <vector>

#include "vx/core/Types.hpp"

namespace vx::mesh
{
    struct Color
    {
        f32 r = 1.0f;
        f32 g = 1.0f;
        f32 b = 1.0f;
        f32 a = 1.0f;
    };

    // Helper: construct a Color with explicit alpha.
    [[nodiscard]] inline Color ColorWithAlpha(f32 r, f32 g, f32 b, f32 a)
    {
        return Color{r, g, b, a};
    }

    // Material 0 = empty. Odd materials are opaque, even materials >= 2 are
    // transparent (glass/water). The alpha is material-dependent.
    [[nodiscard]] inline bool IsMaterialTransparent(u16 material)
    {
        // Material 0 = empty, odd = opaque, even = transparent (>= 2)
        return material >= 2 && (material % 2 == 0);
    }

    [[nodiscard]] inline f32 MaterialAlpha(u16 material)
    {
        if (material == 0) return 0.0f;
        if ((material % 2) == 0 && material >= 2) return 0.45f; // transparent
        return 1.0f; // opaque
    }

    // Deterministic pseudo-palette: maps a material id to a stable colour.
    // Shared by every meshing strategy so a given material looks consistent.
    [[nodiscard]] inline Color MaterialColor(u16 material)
    {
        const u32 h = static_cast<u32>(material) * 2654435761u;
        return Color{
            0.30f + 0.65f * (static_cast<f32>(h & 0xFFu) / 255.0f),
            0.30f + 0.65f * (static_cast<f32>((h >> 8) & 0xFFu) / 255.0f),
            0.30f + 0.65f * (static_cast<f32>((h >> 16) & 0xFFu) / 255.0f),
            MaterialAlpha(material),
        };
    }

    // Standard mesh vertex for Phase 2. Layout is kept identical to
    // rhi::MeshVertex so the render layer can hand it straight to the GPU.
    struct Vertex
    {
        f32 position[3];
        f32 normal[3];
        f32 color[4];
    };

    struct Mesh
    {
        std::vector<Vertex> vertices;
        std::vector<u32> indices;

        [[nodiscard]] bool Empty() const
        {
            return indices.empty();
        }
        [[nodiscard]] u64 TriangleCount() const
        {
            return indices.size() / 3;
        }
        // Each rendered quad face is two triangles / six indices.
        [[nodiscard]] u64 FaceCount() const
        {
            return indices.size() / 6;
        }
    };
}
