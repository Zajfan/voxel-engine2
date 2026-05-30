#pragma once

#include <array>
#include <concepts>
#include <cstring>

#include "vx/core/Types.hpp"
#include "vx/mesh/CulledMesher.hpp"
#include "vx/mesh/Mesh.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

namespace vx::mesh
{
    namespace detail
    {
        // Quantises a material colour to a u32 key for merging: two faces with
        // the same key can be merged into a single greedy quad. 0 means "no face".
        template <typename A, typename T>
        [[nodiscard]] u32 FaceMergeKey(const A& attribs, const T& voxel)
        {
            if (!attribs.IsSolid(voxel)) return 0;
            const Color c = attribs.ColorOf(voxel);
            const u32 r = static_cast<u32>(c.r * 255.0f + 0.5f);
            const u32 g = static_cast<u32>(c.g * 255.0f + 0.5f);
            const u32 b = static_cast<u32>(c.b * 255.0f + 0.5f);
            return (r << 16) | (g << 8) | b;
        }

        // Per-face direction info for the greedy mesher. The normal axis tells
        // which axis the face is perpendicular to; u/v are the two tangent axes.
        // The sign determines the offset of the face from the voxel position.
        struct GreedyFaceInfo
        {
            u32 normalAxis;
            i32 sign;
            u32 uAxis;
            u32 vAxis;
        };

        inline constexpr GreedyFaceInfo kGreedyFaces[6] = {
            {0, +1, 1, 2},
            {0, -1, 2, 1},
            {1, +1, 2, 0},
            {1, -1, 0, 2},
            {2, +1, 0, 1},
            {2, -1, 1, 0},
        };

        inline void EmitGreedyQuad(Mesh& mesh, volume::Coord origin,
                                   u32 slice, u32 u0, u32 v0, u32 usize, u32 vsize,
                                   u32 mergeKey, f32 scale,
                                   const GreedyFaceInfo& face)
        {
            const i32 normalOff = face.sign == +1 ? 1 : 0;
            const i32 originArr[3] = {origin.x, origin.y, origin.z};

            std::array<f32, 3> base{};
            base[face.normalAxis] = static_cast<f32>(originArr[face.normalAxis] +
                static_cast<i32>(slice) + normalOff) * scale;
            base[face.uAxis] = static_cast<f32>(originArr[face.uAxis] + static_cast<i32>(u0)) * scale;
            base[face.vAxis] = static_cast<f32>(originArr[face.vAxis] + static_cast<i32>(v0)) * scale;

            std::array<f32, 3> du{};
            du[face.uAxis] = static_cast<f32>(usize) * scale;

            std::array<f32, 3> dv{};
            dv[face.vAxis] = static_cast<f32>(vsize) * scale;

            std::array<f32, 3> normal{};
            normal[face.normalAxis] = static_cast<f32>(face.sign);

            // Recover colour from the merge key so we don't need a T& here.
            const Color color{
                static_cast<f32>((mergeKey >> 16) & 0xFFu) / 255.0f,
                static_cast<f32>((mergeKey >> 8) & 0xFFu) / 255.0f,
                static_cast<f32>(mergeKey & 0xFFu) / 255.0f,
            };

            const u32 baseIdx = static_cast<u32>(mesh.vertices.size());
            auto addVertex = [&](f32 dx, f32 dy, f32 dz) {
                Vertex v{};
                v.position[0] = base[0] + dx;
                v.position[1] = base[1] + dy;
                v.position[2] = base[2] + dz;
                v.normal[0] = normal[0];
                v.normal[1] = normal[1];
                v.normal[2] = normal[2];
                v.color[0] = color.r;
                v.color[1] = color.g;
                v.color[2] = color.b;
                v.color[3] = color.a;
                mesh.vertices.push_back(v);
            };

            addVertex(0.0f, 0.0f, 0.0f);
            addVertex(du[0], du[1], du[2]);
            addVertex(du[0] + dv[0], du[1] + dv[1], du[2] + dv[2]);
            addVertex(dv[0], dv[1], dv[2]);

            mesh.indices.push_back(baseIdx + 0);
            mesh.indices.push_back(baseIdx + 1);
            mesh.indices.push_back(baseIdx + 2);
            mesh.indices.push_back(baseIdx + 0);
            mesh.indices.push_back(baseIdx + 2);
            mesh.indices.push_back(baseIdx + 3);
        }

        // Builds a 2D merge-key mask for one slice of a face direction.
        // 0 means "face not exposed" (neighbour solid or voxel empty).
        // Non-zero values are merge keys from FaceMergeKey.
        template <volume::Voxel T, VoxelMeshAttributes<T> A>
        void BuildFaceMask(u32 mask[16][16], const volume::VoxelTree<T>& tree,
                           volume::Coord origin, const volume::Brick<T>& brick,
                           u32 slice, const GreedyFaceInfo& face, const A& attribs)
        {
            constexpr u32 kEdge = volume::Brick<T>::kEdge;
            for (u32 a = 0; a < kEdge; ++a)
            {
                for (u32 b = 0; b < kEdge; ++b)
                {
                    std::array<u32, 3> local{};
                    local[face.normalAxis] = slice;
                    local[face.uAxis] = a;
                    local[face.vAxis] = b;

                    const T voxel = brick.Get(local[0], local[1], local[2]);
                    if (!attribs.IsSolid(voxel))
                    {
                        mask[a][b] = 0;
                        continue;
                    }

                    std::array<i32, 3> worldOff{};
                    worldOff[face.normalAxis] = static_cast<i32>(local[face.normalAxis]) + face.sign;
                    worldOff[face.uAxis] = static_cast<i32>(local[face.uAxis]);
                    worldOff[face.vAxis] = static_cast<i32>(local[face.vAxis]);

                    const volume::Coord neighbor{
                        origin.x + worldOff[0],
                        origin.y + worldOff[1],
                        origin.z + worldOff[2]
                    };

                    if (attribs.IsSolid(tree.Get(neighbor)))
                    {
                        mask[a][b] = 0;
                    }
                    else
                    {
                        mask[a][b] = FaceMergeKey(attribs, voxel);
                    }
                }
            }
        }

        // Extracts the largest rectangle of identical non-zero values from the
        // mask, marks those cells as 0, and returns the rect info.
        template <u32 N>
        struct RectResult
        {
            u32 x, y, w, h;
            u32 mergeKey = 0;
            bool found = false;
        };

        template <u32 N>
        RectResult<N> FindLargestRect(u32 mask[N][N])
        {
            RectResult<N> best{};
            for (u32 y = 0; y < N; ++y)
            {
                for (u32 x = 0; x < N; ++x)
                {
                    if (mask[x][y] == 0) continue;

                    const u32 key = mask[x][y];
                    u32 maxW = 0;
                    while (x + maxW < N && mask[x + maxW][y] == key) ++maxW;

                    u32 curW = maxW;
                    u32 bestW = 1;
                    u32 bestH = 1;
                    u32 bestArea = 1;

                    for (u32 dy = 0; dy < N - y; ++dy)
                    {
                        u32 rowW = 0;
                        while (rowW < curW && x + rowW < N && mask[x + rowW][y + dy] == key) ++rowW;
                        if (rowW == 0) break;
                        curW = rowW;
                        const u32 area = curW * (dy + 1);
                        if (area > bestArea)
                        {
                            bestArea = area;
                            bestW = curW;
                            bestH = dy + 1;
                        }
                    }

                    for (u32 dy = 0; dy < bestH; ++dy)
                    {
                        for (u32 dx = 0; dx < bestW; ++dx)
                        {
                            mask[x + dx][y + dy] = 0;
                        }
                    }

                    best.x = x;
                    best.y = y;
                    best.w = bestW;
                    best.h = bestH;
                    best.mergeKey = key;
                    best.found = true;
                    return best;
                }
            }
            return best;
        }
    }

    // Greedy-meshes a single brick, merging adjacent coplanar faces of the
    // same colour into larger quads. This produces significantly fewer
    // vertices and indices than the culled mesher for large flat surfaces.
    template <volume::Voxel T, VoxelMeshAttributes<T> A>
    [[nodiscard]] Mesh BuildGreedyMeshForBrick(const volume::VoxelTree<T>& tree,
                                                volume::Coord origin,
                                                const volume::Brick<T>& brick,
                                                const A& attribs)
    {
        Mesh mesh;
        constexpr u32 kEdge = volume::Brick<T>::kEdge;
        const f32 scale = tree.voxelSize();

        for (u32 dir = 0; dir < 6; ++dir)
        {
            const auto& face = detail::kGreedyFaces[dir];
            u32 mask[16][16]{};

            for (u32 slice = 0; slice < kEdge; ++slice)
            {
                detail::BuildFaceMask(mask, tree, origin, brick, slice, face, attribs);

                while (true)
                {
                    auto rect = detail::FindLargestRect<kEdge>(mask);
                    if (!rect.found) break;

                    detail::EmitGreedyQuad(mesh, origin, slice,
                                           rect.x, rect.y, rect.w, rect.h,
                                           rect.mergeKey, scale, face);
                }
            }
        }

        return mesh;
    }

    [[nodiscard]] inline Mesh
    BuildGreedyMeshForBrick(const volume::VoxelTree<volume::MaterialVoxel>& tree,
                            volume::Coord origin,
                            const volume::Brick<volume::MaterialVoxel>& brick)
    {
        return BuildGreedyMeshForBrick(tree, origin, brick, MaterialMeshAttributes{});
    }

    // Greedy-meshes an entire volume tree.
    template <volume::Voxel T, VoxelMeshAttributes<T> A>
    [[nodiscard]] Mesh BuildGreedyMesh(const volume::VoxelTree<T>& tree, const A& attribs)
    {
        Mesh mesh;
        constexpr u32 kEdge = volume::Brick<T>::kEdge;
        const f32 scale = tree.voxelSize();

        tree.ForEachBrick([&](volume::Coord origin, const volume::Brick<T>& brick) {
            for (u32 dir = 0; dir < 6; ++dir)
            {
                const auto& face = detail::kGreedyFaces[dir];
                u32 mask[16][16]{};

                for (u32 slice = 0; slice < kEdge; ++slice)
                {
                    detail::BuildFaceMask(mask, tree, origin, brick, slice, face, attribs);

                    while (true)
                    {
                        auto rect = detail::FindLargestRect<kEdge>(mask);
                        if (!rect.found) break;

                         detail::EmitGreedyQuad(mesh, origin, slice,
                                                rect.x, rect.y, rect.w, rect.h,
                                                rect.mergeKey, scale, face);
                    }
                }
            }
        });

        return mesh;
    }

    [[nodiscard]] inline Mesh
    BuildGreedyMesh(const volume::VoxelTree<volume::MaterialVoxel>& tree)
    {
        return BuildGreedyMesh(tree, MaterialMeshAttributes{});
    }
}
