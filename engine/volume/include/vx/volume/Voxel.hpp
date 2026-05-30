#pragma once

#include <concepts>
#include <type_traits>

#include "vx/core/Types.hpp"

namespace vx::volume
{
    // A voxel payload is anything regular (default-constructible, copyable,
    // equality-comparable) and trivially copyable. The default-constructed
    // value T{} is, by convention, "empty" space: storage detects and prunes
    // bricks that are uniformly T{}, and serialization can memcpy the payload.
    template <typename T>
    concept Voxel = std::regular<T> && std::is_trivially_copyable_v<T>;

    // The default voxel payload: a material id into some palette, where 0 means
    // empty. Engines that need density, colour, or custom data instantiate the
    // storage templates with their own Voxel type instead.
    struct MaterialVoxel
    {
        u16 material = 0; // 0 == empty

        friend constexpr bool operator==(const MaterialVoxel&, const MaterialVoxel&) = default;
    };

    static_assert(Voxel<MaterialVoxel>);
}
