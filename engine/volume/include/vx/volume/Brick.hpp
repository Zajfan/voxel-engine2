#pragma once

#include <array>

#include "vx/core/Types.hpp"
#include "vx/volume/Voxel.hpp"

// std::mdspan is a C++23 feature, but libstdc++ does not ship <mdspan> yet
// (as of GCC 15). Per the engine's "C++23 baseline, C++26 opportunistic" stance
// we treat even lagging C++23 library features as opportunistic: the mdspan
// view lights up only where the toolchain provides it. Get/Set/Data are always
// available and are what the storage actually relies on.
#if __has_include(<mdspan>)
#include <mdspan>
#define VX_VOLUME_HAS_MDSPAN 1
#else
#define VX_VOLUME_HAS_MDSPAN 0
#endif

namespace vx::volume
{
    // A dense cubic block of voxels: the leaf payload of the sparse octree.
    // Bricks are the unit of allocation, iteration, and meshing. The edge is a
    // compile-time power of two so coordinate splitting is shift/mask only.
    template <Voxel T>
    class Brick
    {
    public:
        static constexpr u32 kEdge = 16;
        static constexpr u32 kShift = 4; // log2(kEdge)
        static constexpr u32 kMask = kEdge - 1;
        static constexpr u32 kVoxelCount = kEdge * kEdge * kEdge;

#if VX_VOLUME_HAS_MDSPAN
        using Extents = std::extents<u32, kEdge, kEdge, kEdge>;
        // layout_left: leftmost index varies fastest, so md(x, y, z) and the
        // raw LocalIndex(x, y, z) below address the same element.
        using ViewType = std::mdspan<T, Extents, std::layout_left>;
        using ConstViewType = std::mdspan<const T, Extents, std::layout_left>;
#endif

        Brick() = default; // every voxel value-initialised to T{} (empty)

        [[nodiscard]] static constexpr u32 LocalIndex(u32 x, u32 y, u32 z)
        {
            return x + y * kEdge + z * kEdge * kEdge;
        }

        [[nodiscard]] T Get(u32 x, u32 y, u32 z) const
        {
            return m_voxels[LocalIndex(x, y, z)];
        }

        void Set(u32 x, u32 y, u32 z, const T& value)
        {
            m_voxels[LocalIndex(x, y, z)] = value;
        }

        void Fill(const T& value)
        {
            m_voxels.fill(value);
        }

        // True when every voxel is identical; reports the shared value.
        [[nodiscard]] bool IsUniform(T& outValue) const
        {
            const T first = m_voxels[0];
            for (u32 i = 1; i < kVoxelCount; ++i)
            {
                if (!(m_voxels[i] == first))
                {
                    return false;
                }
            }
            outValue = first;
            return true;
        }

        [[nodiscard]] bool IsEmpty() const
        {
            const T empty{};
            for (const T& voxel : m_voxels)
            {
                if (!(voxel == empty))
                {
                    return false;
                }
            }
            return true;
        }

#if VX_VOLUME_HAS_MDSPAN
        [[nodiscard]] ViewType AsView()
        {
            return ViewType(m_voxels.data());
        }

        [[nodiscard]] ConstViewType AsView() const
        {
            return ConstViewType(m_voxels.data());
        }
#endif

        [[nodiscard]] T* Data()
        {
            return m_voxels.data();
        }

        [[nodiscard]] const T* Data() const
        {
            return m_voxels.data();
        }

        [[nodiscard]] static constexpr u64 ByteSize()
        {
            return static_cast<u64>(kVoxelCount) * sizeof(T);
        }

    private:
        std::array<T, kVoxelCount> m_voxels{};
    };
}
