#pragma once

#include <concepts>

#include "vx/core/Types.hpp"
#include "vx/mesh/Mesh.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

// The first meshing strategy: culled faces. A face is emitted only where a
// solid voxel borders empty space, so interior faces vanish. This is correct,
// simple, and already a large win over drawing every cube; greedy quad-merging
// is a future strategy that slots into the same VoxelMeshAttributes seam.
namespace vx::mesh
{
    // What a meshing strategy needs to know about a voxel payload: whether it is
    // solid, and what colour to paint it. Custom voxel types supply their own.
    template <typename A, typename T>
    concept VoxelMeshAttributes = requires(const A attribs, T voxel) {
        { attribs.IsSolid(voxel) } -> std::convertible_to<bool>;
        { attribs.ColorOf(voxel) } -> std::convertible_to<Color>;
    };

    // Default attributes for the built-in MaterialVoxel: material 0 is empty,
    // and each id maps to a deterministic colour from a hashed pseudo-palette.
    struct MaterialMeshAttributes
    {
        [[nodiscard]] bool IsSolid(volume::MaterialVoxel voxel) const
        {
            return voxel.material != 0;
        }

        [[nodiscard]] Color ColorOf(volume::MaterialVoxel voxel) const
        {
            return MaterialColor(voxel.material);
        }
    };

    namespace detail
    {
        struct V3i
        {
            i32 x;
            i32 y;
            i32 z;
        };

        struct Face
        {
            V3i corners[4]; // unit-cube corner offsets, wound consistently
            f32 nx, ny, nz; // outward normal
            V3i neighbor;   // direction whose emptiness exposes this face
        };

        // The six cube faces. Corners run counter-clockwise viewed from outside.
        inline constexpr Face kFaces[6] = {
            {{{1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}}, 1.0f, 0.0f, 0.0f, {1, 0, 0}},
            {{{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}}, -1.0f, 0.0f, 0.0f, {-1, 0, 0}},
            {{{0, 1, 0}, {0, 1, 1}, {1, 1, 1}, {1, 1, 0}}, 0.0f, 1.0f, 0.0f, {0, 1, 0}},
            {{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}}, 0.0f, -1.0f, 0.0f, {0, -1, 0}},
            {{{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}, 0.0f, 0.0f, 1.0f, {0, 0, 1}},
            {{{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}}, 0.0f, 0.0f, -1.0f, {0, 0, -1}},
        };

        // Appends the exposed faces of one solid voxel to the mesh. Neighbours
        // are sampled through the tree so culling is correct across brick (and
        // tree-edge) boundaries.
        template <volume::Voxel T, typename A>
        void EmitVoxelFaces(Mesh& mesh, const volume::VoxelTree<T>& tree, volume::Coord world,
                            const T& voxel, const A& attribs, f32 scale)
        {
            const Color color = attribs.ColorOf(voxel);
            for (const Face& face : kFaces)
            {
                const volume::Coord neighbor{world.x + face.neighbor.x, world.y + face.neighbor.y,
                                             world.z + face.neighbor.z};
                if (attribs.IsSolid(tree.Get(neighbor)))
                {
                    continue; // face is hidden between two solids
                }

                const u32 base = static_cast<u32>(mesh.vertices.size());
                for (const V3i& corner : face.corners)
                {
                    Vertex v{};
                    v.position[0] = (static_cast<f32>(world.x) + static_cast<f32>(corner.x)) * scale;
                    v.position[1] = (static_cast<f32>(world.y) + static_cast<f32>(corner.y)) * scale;
                    v.position[2] = (static_cast<f32>(world.z) + static_cast<f32>(corner.z)) * scale;
                    v.normal[0] = face.nx;
                    v.normal[1] = face.ny;
                    v.normal[2] = face.nz;
                    v.color[0] = color.r;
                    v.color[1] = color.g;
                    v.color[2] = color.b;
                    v.color[3] = color.a;
                    mesh.vertices.push_back(v);
                }

                mesh.indices.push_back(base + 0);
                mesh.indices.push_back(base + 1);
                mesh.indices.push_back(base + 2);
                mesh.indices.push_back(base + 0);
                mesh.indices.push_back(base + 2);
                mesh.indices.push_back(base + 3);
            }
        }
    }

    // Meshes a single brick (its origin and contents). Used by the chunked
    // renderer so each brick becomes an independently cull-able mesh.
    template <volume::Voxel T, VoxelMeshAttributes<T> A>
    [[nodiscard]] Mesh BuildCulledMeshForBrick(const volume::VoxelTree<T>& tree, volume::Coord origin,
                                               const volume::Brick<T>& brick, const A& attribs)
    {
        Mesh mesh;
        const f32 scale = tree.voxelSize();
        for (u32 lz = 0; lz < volume::Brick<T>::kEdge; ++lz)
        {
            for (u32 ly = 0; ly < volume::Brick<T>::kEdge; ++ly)
            {
                for (u32 lx = 0; lx < volume::Brick<T>::kEdge; ++lx)
                {
                    const T voxel = brick.Get(lx, ly, lz);
                    if (!attribs.IsSolid(voxel))
                    {
                        continue;
                    }
                    const volume::Coord world{origin.x + static_cast<i32>(lx), origin.y + static_cast<i32>(ly),
                                              origin.z + static_cast<i32>(lz)};
                    detail::EmitVoxelFaces(mesh, tree, world, voxel, attribs, scale);
                }
            }
        }
        return mesh;
    }

    [[nodiscard]] inline Mesh BuildCulledMeshForBrick(const volume::VoxelTree<volume::MaterialVoxel>& tree,
                                                      volume::Coord origin,
                                                      const volume::Brick<volume::MaterialVoxel>& brick)
    {
        return BuildCulledMeshForBrick(tree, origin, brick, MaterialMeshAttributes{});
    }

    template <volume::Voxel T, VoxelMeshAttributes<T> A>
    [[nodiscard]] Mesh BuildCulledMesh(const volume::VoxelTree<T>& tree, const A& attribs)
    {
        Mesh mesh;
        const f32 scale = tree.voxelSize();
        tree.ForEachBrick([&](volume::Coord origin, const volume::Brick<T>& brick) {
            for (u32 lz = 0; lz < volume::Brick<T>::kEdge; ++lz)
            {
                for (u32 ly = 0; ly < volume::Brick<T>::kEdge; ++ly)
                {
                    for (u32 lx = 0; lx < volume::Brick<T>::kEdge; ++lx)
                    {
                        const T voxel = brick.Get(lx, ly, lz);
                        if (!attribs.IsSolid(voxel))
                        {
                            continue;
                        }
                        const volume::Coord world{origin.x + static_cast<i32>(lx),
                                                  origin.y + static_cast<i32>(ly),
                                                  origin.z + static_cast<i32>(lz)};
                        detail::EmitVoxelFaces(mesh, tree, world, voxel, attribs, scale);
                    }
                }
            }
        });
        return mesh;
    }

    // Convenience overload for the built-in MaterialVoxel payload.
    [[nodiscard]] inline Mesh BuildCulledMesh(const volume::VoxelTree<volume::MaterialVoxel>& tree)
    {
        return BuildCulledMesh(tree, MaterialMeshAttributes{});
    }
}
