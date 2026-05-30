#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <vector>

#include <glm/glm.hpp>

#include "vx/core/Types.hpp"
#include "vx/mesh/Mesh.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

// Second meshing strategy: Naive Surface Nets. A dual method that places one
// smoothed vertex per surface-crossing cell and stitches them into quads. It
// proves the meshing seam is real: where the cube mesher reads a binary
// IsSolid, this reads a scalar density field (SurfaceFieldAttributes), and the
// output is genuinely non-cube geometry.
namespace vx::mesh
{
    // A scalar-field view of a voxel payload. The iso-surface is at density 0:
    // negative is inside (solid), positive is outside (empty).
    template <typename A, typename T>
    concept SurfaceFieldAttributes = requires(const A attribs, T voxel) {
        { attribs.SampleDensity(voxel) } -> std::convertible_to<f32>;
        { attribs.ColorOf(voxel) } -> std::convertible_to<Color>;
    };

    // Treats the discrete MaterialVoxel as a binary field: solid is inside,
    // empty is outside. Surface Nets rounds the staircase into a smooth surface;
    // a real per-voxel density payload would make it smoother still.
    struct BinaryDensityAttributes
    {
        [[nodiscard]] f32 SampleDensity(volume::MaterialVoxel voxel) const
        {
            return voxel.material != 0 ? -1.0f : 1.0f;
        }
        [[nodiscard]] Color ColorOf(volume::MaterialVoxel voxel) const
        {
            return MaterialColor(voxel.material);
        }
    };

    template <volume::Voxel T, SurfaceFieldAttributes<T> A>
    [[nodiscard]] Mesh BuildSurfaceNets(const volume::VoxelTree<T>& tree, const A& attribs)
    {
        using volume::Brick;
        using volume::Coord;

        Mesh mesh;

        // 1. Content bounding box (voxel coords) from the allocated bricks.
        bool any = false;
        Coord lo{};
        Coord hi{};
        tree.ForEachBrick([&](Coord origin, const Brick<T>&) {
            const Coord brickMax{origin.x + static_cast<i32>(Brick<T>::kEdge),
                                 origin.y + static_cast<i32>(Brick<T>::kEdge),
                                 origin.z + static_cast<i32>(Brick<T>::kEdge)};
            if (!any)
            {
                lo = origin;
                hi = brickMax;
                any = true;
            }
            else
            {
                lo = {std::min(lo.x, origin.x), std::min(lo.y, origin.y), std::min(lo.z, origin.z)};
                hi = {std::max(hi.x, brickMax.x), std::max(hi.y, brickMax.y), std::max(hi.z, brickMax.z)};
            }
        });
        if (!any)
        {
            return mesh;
        }

        // Cells are indexed by their minimum corner; a cell at the boundary needs
        // its corners one voxel beyond the content, so pad the region by one.
        const Coord regionMin{lo.x - 1, lo.y - 1, lo.z - 1};
        const Coord regionMax{hi.x, hi.y, hi.z};
        const i64 width = static_cast<i64>(regionMax.x) - regionMin.x;
        const i64 height = static_cast<i64>(regionMax.y) - regionMin.y;
        const i64 depth = static_cast<i64>(regionMax.z) - regionMin.z;
        if (width <= 0 || height <= 0 || depth <= 0)
        {
            return mesh;
        }

        const f32 scale = tree.voxelSize();
        constexpr u32 kInvalid = 0xFFFFFFFFu;
        std::vector<u32> cellVertex(static_cast<std::size_t>(width * height * depth), kInvalid);
        const auto index = [&](i32 x, i32 y, i32 z) -> std::size_t {
            return static_cast<std::size_t>(((static_cast<i64>(z) - regionMin.z) * height +
                                             (static_cast<i64>(y) - regionMin.y)) *
                                                width +
                                            (static_cast<i64>(x) - regionMin.x));
        };
        const auto density = [&](i32 x, i32 y, i32 z) -> f32 {
            return attribs.SampleDensity(tree.Get(Coord{x, y, z}));
        };

        // The 12 cube edges as corner-index pairs (bit0=x, bit1=y, bit2=z).
        static constexpr int kEdges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                              {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

        // 2. Place one vertex in every cell the surface passes through.
        for (i32 z = regionMin.z; z < regionMax.z; ++z)
        {
            for (i32 y = regionMin.y; y < regionMax.y; ++y)
            {
                for (i32 x = regionMin.x; x < regionMax.x; ++x)
                {
                    f32 d[8];
                    bool inside = false;
                    bool outside = false;
                    for (int i = 0; i < 8; ++i)
                    {
                        d[i] = density(x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1));
                        (d[i] < 0.0f ? inside : outside) = true;
                    }
                    if (!(inside && outside))
                    {
                        continue; // wholly inside or outside: no surface here
                    }

                    glm::vec3 sum(0.0f);
                    int crossings = 0;
                    for (const auto& edge : kEdges)
                    {
                        const f32 d0 = d[edge[0]];
                        const f32 d1 = d[edge[1]];
                        if ((d0 < 0.0f) == (d1 < 0.0f))
                        {
                            continue;
                        }
                        const f32 t = d0 / (d0 - d1);
                        const glm::vec3 c0(static_cast<f32>(edge[0] & 1), static_cast<f32>((edge[0] >> 1) & 1),
                                           static_cast<f32>((edge[0] >> 2) & 1));
                        const glm::vec3 c1(static_cast<f32>(edge[1] & 1), static_cast<f32>((edge[1] >> 1) & 1),
                                           static_cast<f32>((edge[1] >> 2) & 1));
                        sum += c0 + t * (c1 - c0);
                        ++crossings;
                    }
                    const glm::vec3 local = sum / static_cast<f32>(crossings);

                    // Gradient of the density field gives an outward normal
                    // (density increases from inside to outside).
                    glm::vec3 gradient;
                    gradient.x = (d[1] + d[3] + d[5] + d[7]) - (d[0] + d[2] + d[4] + d[6]);
                    gradient.y = (d[2] + d[3] + d[6] + d[7]) - (d[0] + d[1] + d[4] + d[5]);
                    gradient.z = (d[4] + d[5] + d[6] + d[7]) - (d[0] + d[1] + d[2] + d[3]);
                    const glm::vec3 normal =
                        glm::length(gradient) > 0.0f ? glm::normalize(gradient) : glm::vec3(0.0f, 1.0f, 0.0f);

                    // Colour = average of the inside (solid) corners' colours.
                    glm::vec4 color(0.0f);
                    int colorCount = 0;
                    for (int i = 0; i < 8; ++i)
                    {
                        if (d[i] < 0.0f)
                        {
                            const Color c = attribs.ColorOf(
                                tree.Get(Coord{x + (i & 1), y + ((i >> 1) & 1), z + ((i >> 2) & 1)}));
                            color += glm::vec4(c.r, c.g, c.b, c.a);
                            ++colorCount;
                        }
                    }
                    color = colorCount > 0 ? color / static_cast<f32>(colorCount) : glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);

                    const glm::vec3 world =
                        (glm::vec3(static_cast<f32>(x), static_cast<f32>(y), static_cast<f32>(z)) + local) *
                        scale;
                    Vertex vertex{};
                    vertex.position[0] = world.x;
                    vertex.position[1] = world.y;
                    vertex.position[2] = world.z;
                    vertex.normal[0] = normal.x;
                    vertex.normal[1] = normal.y;
                    vertex.normal[2] = normal.z;
                    vertex.color[0] = color.x;
                    vertex.color[1] = color.y;
                    vertex.color[2] = color.z;
                    vertex.color[3] = color.w;
                    cellVertex[index(x, y, z)] = static_cast<u32>(mesh.vertices.size());
                    mesh.vertices.push_back(vertex);
                }
            }
        }

        // 3. For each crossing primary edge, connect the four cells around it.
        const auto vertexAt = [&](i32 x, i32 y, i32 z) -> u32 {
            if (x < regionMin.x || y < regionMin.y || z < regionMin.z || x >= regionMax.x ||
                y >= regionMax.y || z >= regionMax.z)
            {
                return kInvalid;
            }
            return cellVertex[index(x, y, z)];
        };
        const auto emitQuad = [&](u32 a, u32 b, u32 c, u32 d, bool flip) {
            if (a == kInvalid || b == kInvalid || c == kInvalid || d == kInvalid)
            {
                return;
            }
            if (flip)
            {
                mesh.indices.insert(mesh.indices.end(), {a, d, c, a, c, b});
            }
            else
            {
                mesh.indices.insert(mesh.indices.end(), {a, b, c, a, c, d});
            }
        };

        for (i32 z = regionMin.z; z < regionMax.z; ++z)
        {
            for (i32 y = regionMin.y; y < regionMax.y; ++y)
            {
                for (i32 x = regionMin.x; x < regionMax.x; ++x)
                {
                    const f32 d0 = density(x, y, z);
                    const bool in0 = d0 < 0.0f;

                    if ((density(x + 1, y, z) < 0.0f) != in0)
                    {
                        emitQuad(vertexAt(x, y, z), vertexAt(x, y - 1, z), vertexAt(x, y - 1, z - 1),
                                 vertexAt(x, y, z - 1), in0);
                    }
                    if ((density(x, y + 1, z) < 0.0f) != in0)
                    {
                        emitQuad(vertexAt(x, y, z), vertexAt(x, y, z - 1), vertexAt(x - 1, y, z - 1),
                                 vertexAt(x - 1, y, z), in0);
                    }
                    if ((density(x, y, z + 1) < 0.0f) != in0)
                    {
                        emitQuad(vertexAt(x, y, z), vertexAt(x - 1, y, z), vertexAt(x - 1, y - 1, z),
                                 vertexAt(x, y - 1, z), in0);
                    }
                }
            }
        }

        return mesh;
    }

    // Convenience overload for the built-in MaterialVoxel payload (binary field).
    [[nodiscard]] inline Mesh BuildSurfaceNets(const volume::VoxelTree<volume::MaterialVoxel>& tree)
    {
        return BuildSurfaceNets(tree, BinaryDensityAttributes{});
    }
}
