#pragma once

#include "vx/core/Types.hpp"

namespace vx::volume
{
    // Integer voxel coordinate. The volume layer deliberately uses its own
    // small integer vector rather than glm, so the data model stays independent
    // of whichever math library the rest of the engine settles on.
    struct Coord
    {
        i32 x = 0;
        i32 y = 0;
        i32 z = 0;

        friend constexpr bool operator==(const Coord&, const Coord&) = default;
    };

    [[nodiscard]] constexpr Coord operator+(Coord a, Coord b)
    {
        return {a.x + b.x, a.y + b.y, a.z + b.z};
    }

    [[nodiscard]] constexpr Coord operator-(Coord a, Coord b)
    {
        return {a.x - b.x, a.y - b.y, a.z - b.z};
    }

    // Axis-aligned integer box. min is inclusive, max is exclusive (half-open),
    // matching how voxel ranges are naturally iterated.
    struct Bounds3i
    {
        Coord min{};
        Coord max{};

        [[nodiscard]] constexpr bool Contains(Coord c) const
        {
            return c.x >= min.x && c.y >= min.y && c.z >= min.z && c.x < max.x && c.y < max.y &&
                   c.z < max.z;
        }

        [[nodiscard]] constexpr i64 VoxelCount() const
        {
            const i64 dx = max.x > min.x ? max.x - min.x : 0;
            const i64 dy = max.y > min.y ? max.y - min.y : 0;
            const i64 dz = max.z > min.z ? max.z - min.z : 0;
            return dx * dy * dz;
        }
    };
}
