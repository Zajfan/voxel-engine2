#pragma once

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>

#include "vx/core/Types.hpp"
#include "vx/volume/Coord.hpp"

namespace vx::render
{
    struct Aabb
    {
        glm::vec3 min{0.0f};
        glm::vec3 max{0.0f};

        [[nodiscard]] glm::vec3 Center() const
        {
            return 0.5f * (min + max);
        }
    };

    // World-space AABB of a brick whose corner voxel sits at `origin`, given the
    // brick's voxel size and edge length (in voxels).
    [[nodiscard]] inline Aabb BrickAabb(volume::Coord origin, f32 voxelSize, u32 brickEdge)
    {
        const glm::vec3 lo{static_cast<f32>(origin.x) * voxelSize, static_cast<f32>(origin.y) * voxelSize,
                           static_cast<f32>(origin.z) * voxelSize};
        const f32 span = static_cast<f32>(brickEdge) * voxelSize;
        return Aabb{lo, lo + glm::vec3(span)};
    }

    // View frustum as six inward-facing planes (Gribb-Hartmann extraction). A
    // point p is inside when dot(plane.xyz, p) + plane.w >= 0 for every plane.
    struct Frustum
    {
        glm::vec4 planes[6];

        [[nodiscard]] static Frustum FromViewProjection(const glm::mat4& m)
        {
            // Rows of the column-major matrix.
            const glm::vec4 r0{m[0][0], m[1][0], m[2][0], m[3][0]};
            const glm::vec4 r1{m[0][1], m[1][1], m[2][1], m[3][1]};
            const glm::vec4 r2{m[0][2], m[1][2], m[2][2], m[3][2]};
            const glm::vec4 r3{m[0][3], m[1][3], m[2][3], m[3][3]};

            Frustum frustum{};
            frustum.planes[0] = r3 + r0; // left
            frustum.planes[1] = r3 - r0; // right
            frustum.planes[2] = r3 + r1; // bottom
            frustum.planes[3] = r3 - r1; // top
            frustum.planes[4] = r2;      // near (Vulkan [0,1] depth)
            frustum.planes[5] = r3 - r2; // far
            for (glm::vec4& plane : frustum.planes)
            {
                const f32 length = glm::length(glm::vec3(plane));
                if (length > 0.0f)
                {
                    plane /= length;
                }
            }
            return frustum;
        }

        // Conservative AABB test: returns false only when the box lies entirely
        // outside some plane (no false negatives, so culling is always safe).
        [[nodiscard]] bool Intersects(const Aabb& box) const
        {
            for (const glm::vec4& plane : planes)
            {
                glm::vec3 farthest;
                farthest.x = plane.x >= 0.0f ? box.max.x : box.min.x;
                farthest.y = plane.y >= 0.0f ? box.max.y : box.min.y;
                farthest.z = plane.z >= 0.0f ? box.max.z : box.min.z;
                if (glm::dot(glm::vec3(plane), farthest) + plane.w < 0.0f)
                {
                    return false;
                }
            }
            return true;
        }
    };

    // Picks an LOD level from a viewer distance: level 0 within baseDistance,
    // then one coarser level per doubling, clamped to maxLod.
    [[nodiscard]] inline u32 SelectLod(f32 distance, f32 baseDistance, u32 maxLod)
    {
        if (distance <= baseDistance || baseDistance <= 0.0f)
        {
            return 0;
        }
        const f32 ratio = distance / baseDistance;
        const i32 level = static_cast<i32>(std::floor(std::log2(ratio)));
        if (level <= 0)
        {
            return 0;
        }
        return std::min(static_cast<u32>(level), maxLod);
    }
}
