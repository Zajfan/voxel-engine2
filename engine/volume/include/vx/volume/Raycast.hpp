#pragma once

#include <optional>

#include <glm/glm.hpp>

#include "vx/core/Types.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

namespace vx::volume
{
    struct RaycastHit
    {
        Coord voxel;      // The voxel that was hit
        Coord previous;   // The empty voxel before the hit (useful for placement)
        glm::vec3 normal; // World-space normal of the face hit
        u16 material = 0;
    };

    // DDA ray march through the voxel grid. Returns the first non-empty voxel
    // along the ray, or std::nullopt if nothing is hit within maxDist.
    template <Voxel T>
    [[nodiscard]] std::optional<RaycastHit> Raycast(const VoxelTree<T>& tree,
                                                    glm::vec3 origin,
                                                    glm::vec3 direction,
                                                    f32 maxDist = 200.0f)
    {
        const f32 vs = tree.voxelSize();

        // Compute integer voxel coordinate from world position.
        auto worldToVoxel = [vs](glm::vec3 p) -> Coord {
            return {static_cast<i32>(std::floor(p.x / vs)),
                    static_cast<i32>(std::floor(p.y / vs)),
                    static_cast<i32>(std::floor(p.z / vs))};
        };

        auto voxelToWorld = [vs](Coord c) -> glm::vec3 {
            return glm::vec3{static_cast<f32>(c.x) * vs,
                             static_cast<f32>(c.y) * vs,
                             static_cast<f32>(c.z) * vs};
        };

        direction = glm::normalize(direction);

        Coord voxel = worldToVoxel(origin);
        Coord prevVoxel = voxel;

        const glm::vec3 delta = glm::abs(vs / direction);
        const glm::ivec3 step = glm::ivec3(glm::sign(direction));

        // Compute t values for the next voxel boundary along each axis.
        glm::vec3 next = voxelToWorld(voxel);
        if (direction.x >= 0.0f) next.x += vs; else next.x = voxelToWorld(voxel + Coord{1, 0, 0}).x;
        if (direction.y >= 0.0f) next.y += vs; else next.y = voxelToWorld(voxel + Coord{0, 1, 0}).y;
        if (direction.z >= 0.0f) next.z += vs; else next.z = voxelToWorld(voxel + Coord{0, 0, 1}).z;

        glm::vec3 tMax = (next - origin) / direction;
        glm::vec3 tDelta = delta;

        f32 dist = 0.0f;
        constexpr i32 kMaxSteps = 1000;

        for (i32 i = 0; i < kMaxSteps; ++i)
        {
            const T vox = tree.Get(voxel);
            if (vox.material != 0)
            {
                glm::vec3 normal{0.0f, 0.0f, 0.0f};
                const glm::vec3 wPos = voxelToWorld(voxel);
                const glm::vec3 center = wPos + glm::vec3(vs * 0.5f);
                const glm::vec3 hitPoint = origin + direction * dist;
                const glm::vec3 diff = hitPoint - center;

                // Determine which face was hit based on the entry direction.
                const f32 eps = 0.001f;
                if (std::abs(diff.x) > vs * 0.5f - eps)
                    normal.x = -glm::sign(diff.x);
                else if (std::abs(diff.y) > vs * 0.5f - eps)
                    normal.y = -glm::sign(diff.y);
                else if (std::abs(diff.z) > vs * 0.5f - eps)
                    normal.z = -glm::sign(diff.z);
                else
                    normal = -glm::sign(step);

                return RaycastHit{voxel, prevVoxel, normal, vox.material};
            }

            prevVoxel = voxel;

            // DDA step: advance along the smallest t axis.
            if (tMax.x < tMax.y)
            {
                if (tMax.x < tMax.z)
                {
                    dist = tMax.x;
                    tMax.x += tDelta.x;
                    voxel.x += step.x;
                }
                else
                {
                    dist = tMax.z;
                    tMax.z += tDelta.z;
                    voxel.z += step.z;
                }
            }
            else
            {
                if (tMax.y < tMax.z)
                {
                    dist = tMax.y;
                    tMax.y += tDelta.y;
                    voxel.y += step.y;
                }
                else
                {
                    dist = tMax.z;
                    tMax.z += tDelta.z;
                    voxel.z += step.z;
                }
            }

            if (dist > maxDist) break;
        }

        return std::nullopt;
    }
}
