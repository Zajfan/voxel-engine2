#pragma once

#include <utility>
#include <vector>

#include "vx/core/Types.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

// Level-of-detail mip generation. Octree levels double as LOD levels; here we
// materialise that as a stack of progressively coarser trees. Spatially-mixed
// LOD (fine near, coarse far, within one frame) builds on this and is future
// work; the pyramid and selection machinery are the foundation.
namespace vx::volume
{
    // 2:1 downsample: half the linear resolution, double the voxel size, one
    // fewer octree level. A coarse voxel takes a source value if any of its
    // eight children is solid, so silhouettes are preserved. Negative
    // coordinates group correctly because C++20+ guarantees arithmetic right
    // shift on signed integers (e.g. -1 >> 1 == -1).
    template <Voxel T>
    [[nodiscard]] VoxelTree<T> DownsampleTree(const VoxelTree<T>& source)
    {
        const u32 sourceDepth = source.depth();
        const u32 destDepth = sourceDepth > 1 ? sourceDepth - 1 : 1;
        VoxelTree<T> dest(VolumeConfig{.depth = destDepth, .voxelSize = source.voxelSize() * 2.0f});

        const T empty{};
        source.ForEachBrick([&dest, &empty](Coord origin, const Brick<T>& brick) {
            for (u32 lz = 0; lz < Brick<T>::kEdge; ++lz)
            {
                for (u32 ly = 0; ly < Brick<T>::kEdge; ++ly)
                {
                    for (u32 lx = 0; lx < Brick<T>::kEdge; ++lx)
                    {
                        const T voxel = brick.Get(lx, ly, lz);
                        if (voxel == empty)
                        {
                            continue;
                        }
                        const Coord world{origin.x + static_cast<i32>(lx), origin.y + static_cast<i32>(ly),
                                          origin.z + static_cast<i32>(lz)};
                        dest.Set(Coord{world.x >> 1, world.y >> 1, world.z >> 1}, voxel);
                    }
                }
            }
        });
        return dest;
    }

    // Builds [base, downsample(base), downsample^2(base), ...] with up to
    // `levels` extra coarse levels above the base (stops if depth reaches 1).
    template <Voxel T>
    [[nodiscard]] std::vector<VoxelTree<T>> BuildLodPyramid(VoxelTree<T> base, u32 levels)
    {
        std::vector<VoxelTree<T>> pyramid;
        pyramid.reserve(static_cast<std::size_t>(levels) + 1);
        pyramid.push_back(std::move(base));
        for (u32 i = 0; i < levels; ++i)
        {
            if (pyramid.back().depth() <= 1)
            {
                break;
            }
            pyramid.push_back(DownsampleTree(pyramid.back()));
        }
        return pyramid;
    }
}
