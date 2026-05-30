#pragma once

#include "vx/core/Types.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

// Bulk edit primitives. These are the seeds of CSG: filling with a non-empty
// value is "union", filling with T{} is "subtract". Naive triple loops are fine
// here; a brick-aware fast path can replace them once meshing needs the speed.
namespace vx::volume
{
    template <Voxel T>
    void FillBox(VoxelTree<T>& tree, Bounds3i box, const T& value)
    {
        for (i32 z = box.min.z; z < box.max.z; ++z)
        {
            for (i32 y = box.min.y; y < box.max.y; ++y)
            {
                for (i32 x = box.min.x; x < box.max.x; ++x)
                {
                    tree.Set(Coord{x, y, z}, value);
                }
            }
        }
    }

    template <Voxel T>
    void FillSphere(VoxelTree<T>& tree, Coord center, i32 radius, const T& value)
    {
        if (radius < 0)
        {
            return;
        }
        const i64 radiusSq = static_cast<i64>(radius) * radius;
        for (i32 dz = -radius; dz <= radius; ++dz)
        {
            for (i32 dy = -radius; dy <= radius; ++dy)
            {
                for (i32 dx = -radius; dx <= radius; ++dx)
                {
                    const i64 distSq =
                        static_cast<i64>(dx) * dx + static_cast<i64>(dy) * dy + static_cast<i64>(dz) * dz;
                    if (distSq <= radiusSq)
                    {
                        tree.Set(Coord{center.x + dx, center.y + dy, center.z + dz}, value);
                    }
                }
            }
        }
    }
}
