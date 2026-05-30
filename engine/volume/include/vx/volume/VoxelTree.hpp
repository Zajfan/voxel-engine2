#pragma once

#include <array>
#include <cstring>
#include <istream>
#include <memory>
#include <ostream>

#include "vx/core/Result.hpp"
#include "vx/core/Types.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Voxel.hpp"

namespace vx::volume
{
    struct VolumeConfig
    {
        // Octree subdivision levels. The brick grid is (2^depth)^3 bricks, so
        // the world spans (2^depth * Brick::kEdge)^3 voxels, centred on origin.
        u32 depth = 10;
        // World units per voxel edge. The storage is unit-agnostic; renderers
        // and physics read this to place the volume in the world.
        f32 voxelSize = 1.0f;
    };

    // Sparse voxel octree with dense brick leaves (a "brickmap"): the keystone
    // data structure. Octree levels double as LOD levels and as a path to ever
    // finer sub-voxel detail; empty space costs nothing (null children). The
    // payload type is generic so any voxel game/graphics app supplies its own.
    template <Voxel T>
    class VoxelTree
    {
    public:
        explicit VoxelTree(VolumeConfig config = {}) : m_config(ClampConfig(config))
        {
            m_depth = m_config.depth;
            m_worldVoxelEdge = (u64{1} << m_depth) * Brick<T>::kEdge;
            m_half = static_cast<i32>(m_worldVoxelEdge / 2);
            m_root = std::make_unique<Node>();
        }

        VoxelTree(VoxelTree&&) noexcept = default;
        VoxelTree& operator=(VoxelTree&&) noexcept = default;
        VoxelTree(const VoxelTree&) = delete;
        VoxelTree& operator=(const VoxelTree&) = delete;

        [[nodiscard]] const VolumeConfig& config() const
        {
            return m_config;
        }
        [[nodiscard]] u32 depth() const
        {
            return m_depth;
        }
        [[nodiscard]] f32 voxelSize() const
        {
            return m_config.voxelSize;
        }

        // Half-open world voxel bounds [min, max).
        [[nodiscard]] Bounds3i bounds() const
        {
            return Bounds3i{Coord{-m_half, -m_half, -m_half}, Coord{m_half, m_half, m_half}};
        }
        [[nodiscard]] bool Contains(Coord world) const
        {
            return bounds().Contains(world);
        }

        // Reads return T{} (empty) for unallocated or out-of-bounds positions.
        [[nodiscard]] T Get(Coord world) const
        {
            Local loc{};
            if (!ToLocal(world, loc))
            {
                return T{};
            }
            const Node* node = m_root.get();
            for (u32 step = 0; step < m_depth; ++step)
            {
                const u32 bit = m_depth - 1 - step;
                node = node->children[ChildIndex(loc.bx, loc.by, loc.bz, bit)].get();
                if (node == nullptr)
                {
                    return T{};
                }
            }
            if (!node->brick)
            {
                return T{};
            }
            return node->brick->Get(loc.lx, loc.ly, loc.lz);
        }

        // Writes allocate bricks lazily. Writing T{} into never-touched space is
        // a no-op (we never allocate to store emptiness); out-of-bounds writes
        // are ignored.
        void Set(Coord world, const T& value)
        {
            Local loc{};
            if (!ToLocal(world, loc))
            {
                return;
            }
            const bool empty = (value == T{});
            Node* node = m_root.get();
            for (u32 step = 0; step < m_depth; ++step)
            {
                const u32 bit = m_depth - 1 - step;
                auto& child = node->children[ChildIndex(loc.bx, loc.by, loc.bz, bit)];
                if (!child)
                {
                    if (empty)
                    {
                        return;
                    }
                    child = std::make_unique<Node>();
                }
                node = child.get();
            }
            if (!node->brick)
            {
                if (empty)
                {
                    return;
                }
                node->brick = std::make_unique<Brick<T>>();
            }
            node->brick->Set(loc.lx, loc.ly, loc.lz, value);
        }

        // Visits every allocated brick as fn(Coord brickWorldOrigin, const Brick<T>&),
        // where the origin is the world voxel coordinate of the brick's corner.
        template <typename Fn>
        void ForEachBrick(Fn&& fn) const
        {
            ForEachBrickImpl(m_root.get(), 0, 0, 0, 0, fn);
        }

        // Drops bricks that have become uniformly empty and frees the internal
        // nodes that no longer lead anywhere.
        void Prune()
        {
            PruneNode(m_root.get(), 0);
        }

        [[nodiscard]] u64 AllocatedBrickCount() const
        {
            u64 count = 0;
            ForEachBrick([&count](Coord, const Brick<T>&) { ++count; });
            return count;
        }

        [[nodiscard]] u64 MemoryUsageBytes() const
        {
            u64 nodes = 0;
            u64 bricks = 0;
            CountNodes(m_root.get(), 0, nodes, bricks);
            return nodes * sizeof(Node) + bricks * sizeof(Brick<T>);
        }

        // Raw, non-portable dump (native endianness / layout). Round-trips with
        // Deserialize on the same platform; a portable format can come later.
        core::Result<void> Serialize(std::ostream& os) const;
        static core::Result<VoxelTree> Deserialize(std::istream& is);

    private:
        struct Node
        {
            std::array<std::unique_ptr<Node>, 8> children{};
            std::unique_ptr<Brick<T>> brick{}; // populated only at leaf depth
        };

        struct Local
        {
            u32 bx, by, bz; // brick-grid coordinate
            u32 lx, ly, lz; // coordinate within the brick
        };

        static VolumeConfig ClampConfig(VolumeConfig c)
        {
            if (c.depth < 1)
            {
                c.depth = 1;
            }
            if (c.depth > 24)
            {
                c.depth = 24;
            }
            if (!(c.voxelSize > 0.0f))
            {
                c.voxelSize = 1.0f;
            }
            return c;
        }

        // Octant selector: x is the high bit so children are ordered (x, y, z).
        [[nodiscard]] static constexpr u32 ChildIndex(u32 bx, u32 by, u32 bz, u32 bit)
        {
            return (((bx >> bit) & 1u) << 2) | (((by >> bit) & 1u) << 1) | ((bz >> bit) & 1u);
        }

        [[nodiscard]] bool ToLocal(Coord world, Local& out) const
        {
            const i64 lx = static_cast<i64>(world.x) + m_half;
            const i64 ly = static_cast<i64>(world.y) + m_half;
            const i64 lz = static_cast<i64>(world.z) + m_half;
            const i64 edge = static_cast<i64>(m_worldVoxelEdge);
            if (lx < 0 || ly < 0 || lz < 0 || lx >= edge || ly >= edge || lz >= edge)
            {
                return false;
            }
            const u32 ux = static_cast<u32>(lx);
            const u32 uy = static_cast<u32>(ly);
            const u32 uz = static_cast<u32>(lz);
            out.bx = ux >> Brick<T>::kShift;
            out.by = uy >> Brick<T>::kShift;
            out.bz = uz >> Brick<T>::kShift;
            out.lx = ux & Brick<T>::kMask;
            out.ly = uy & Brick<T>::kMask;
            out.lz = uz & Brick<T>::kMask;
            return true;
        }

        template <typename Fn>
        void ForEachBrickImpl(const Node* node, u32 depth, u32 bx, u32 by, u32 bz, Fn& fn) const
        {
            if (node == nullptr)
            {
                return;
            }
            if (depth == m_depth)
            {
                if (node->brick)
                {
                    const Coord origin{static_cast<i32>(bx * Brick<T>::kEdge) - m_half,
                                       static_cast<i32>(by * Brick<T>::kEdge) - m_half,
                                       static_cast<i32>(bz * Brick<T>::kEdge) - m_half};
                    fn(origin, *node->brick);
                }
                return;
            }
            for (u32 ci = 0; ci < 8; ++ci)
            {
                if (node->children[ci])
                {
                    ForEachBrickImpl(node->children[ci].get(), depth + 1, (bx << 1) | ((ci >> 2) & 1u),
                                     (by << 1) | ((ci >> 1) & 1u), (bz << 1) | (ci & 1u), fn);
                }
            }
        }

        bool PruneNode(Node* node, u32 depth)
        {
            if (depth == m_depth)
            {
                if (node->brick && node->brick->IsEmpty())
                {
                    node->brick.reset();
                }
                return node->brick == nullptr;
            }
            bool allEmpty = true;
            for (auto& child : node->children)
            {
                if (child)
                {
                    if (PruneNode(child.get(), depth + 1))
                    {
                        child.reset();
                    }
                    else
                    {
                        allEmpty = false;
                    }
                }
            }
            return allEmpty;
        }

        void CountNodes(const Node* node, u32 depth, u64& nodes, u64& bricks) const
        {
            if (node == nullptr)
            {
                return;
            }
            ++nodes;
            if (depth == m_depth)
            {
                if (node->brick)
                {
                    ++bricks;
                }
                return;
            }
            for (const auto& child : node->children)
            {
                if (child)
                {
                    CountNodes(child.get(), depth + 1, nodes, bricks);
                }
            }
        }

        // Walks (creating along the way) to the leaf for a brick-grid coordinate.
        Node& DescendCreate(u32 bx, u32 by, u32 bz)
        {
            Node* node = m_root.get();
            for (u32 step = 0; step < m_depth; ++step)
            {
                const u32 bit = m_depth - 1 - step;
                auto& child = node->children[ChildIndex(bx, by, bz, bit)];
                if (!child)
                {
                    child = std::make_unique<Node>();
                }
                node = child.get();
            }
            return *node;
        }

        static constexpr char kMagic[8] = {'V', 'X', 'V', 'O', 'L', '1', '\0', '\0'};

        VolumeConfig m_config{};
        u32 m_depth = 0;
        u64 m_worldVoxelEdge = 0;
        i32 m_half = 0;
        std::unique_ptr<Node> m_root;
    };

    template <Voxel T>
    core::Result<void> VoxelTree<T>::Serialize(std::ostream& os) const
    {
        const u32 version = 1;
        const u32 brickEdge = Brick<T>::kEdge;
        const u32 voxelBytes = sizeof(T);
        const u64 brickCount = AllocatedBrickCount();

        os.write(kMagic, sizeof(kMagic));
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        os.write(reinterpret_cast<const char*>(&brickEdge), sizeof(brickEdge));
        os.write(reinterpret_cast<const char*>(&m_depth), sizeof(m_depth));
        os.write(reinterpret_cast<const char*>(&m_config.voxelSize), sizeof(f32));
        os.write(reinterpret_cast<const char*>(&voxelBytes), sizeof(voxelBytes));
        os.write(reinterpret_cast<const char*>(&brickCount), sizeof(brickCount));

        ForEachBrick([&os, this](Coord origin, const Brick<T>& brick) {
            const u32 bx = static_cast<u32>((origin.x + m_half) >> Brick<T>::kShift);
            const u32 by = static_cast<u32>((origin.y + m_half) >> Brick<T>::kShift);
            const u32 bz = static_cast<u32>((origin.z + m_half) >> Brick<T>::kShift);
            os.write(reinterpret_cast<const char*>(&bx), sizeof(bx));
            os.write(reinterpret_cast<const char*>(&by), sizeof(by));
            os.write(reinterpret_cast<const char*>(&bz), sizeof(bz));
            os.write(reinterpret_cast<const char*>(brick.Data()),
                     static_cast<std::streamsize>(Brick<T>::ByteSize()));
        });

        if (!os)
        {
            return core::MakeError("VoxelTree::Serialize: stream write failed");
        }
        return {};
    }

    template <Voxel T>
    core::Result<VoxelTree<T>> VoxelTree<T>::Deserialize(std::istream& is)
    {
        char magic[sizeof(kMagic)] = {};
        is.read(magic, sizeof(magic));
        if (!is || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0)
        {
            return core::MakeError("VoxelTree::Deserialize: bad magic");
        }

        u32 version = 0;
        u32 brickEdge = 0;
        u32 depth = 0;
        f32 voxelSize = 1.0f;
        u32 voxelBytes = 0;
        is.read(reinterpret_cast<char*>(&version), sizeof(version));
        is.read(reinterpret_cast<char*>(&brickEdge), sizeof(brickEdge));
        is.read(reinterpret_cast<char*>(&depth), sizeof(depth));
        is.read(reinterpret_cast<char*>(&voxelSize), sizeof(voxelSize));
        is.read(reinterpret_cast<char*>(&voxelBytes), sizeof(voxelBytes));
        if (!is)
        {
            return core::MakeError("VoxelTree::Deserialize: truncated header");
        }
        if (version != 1)
        {
            return core::MakeError("VoxelTree::Deserialize: unsupported version");
        }
        if (brickEdge != Brick<T>::kEdge)
        {
            return core::MakeError("VoxelTree::Deserialize: brick edge mismatch");
        }
        if (voxelBytes != sizeof(T))
        {
            return core::MakeError("VoxelTree::Deserialize: voxel size mismatch");
        }

        VoxelTree tree(VolumeConfig{depth, voxelSize});

        u64 brickCount = 0;
        is.read(reinterpret_cast<char*>(&brickCount), sizeof(brickCount));
        if (!is)
        {
            return core::MakeError("VoxelTree::Deserialize: truncated brick count");
        }

        for (u64 i = 0; i < brickCount; ++i)
        {
            u32 bx = 0;
            u32 by = 0;
            u32 bz = 0;
            is.read(reinterpret_cast<char*>(&bx), sizeof(bx));
            is.read(reinterpret_cast<char*>(&by), sizeof(by));
            is.read(reinterpret_cast<char*>(&bz), sizeof(bz));
            if (!is)
            {
                return core::MakeError("VoxelTree::Deserialize: truncated brick header");
            }
            Node& leaf = tree.DescendCreate(bx, by, bz);
            if (!leaf.brick)
            {
                leaf.brick = std::make_unique<Brick<T>>();
            }
            is.read(reinterpret_cast<char*>(leaf.brick->Data()),
                    static_cast<std::streamsize>(Brick<T>::ByteSize()));
            if (!is)
            {
                return core::MakeError("VoxelTree::Deserialize: truncated brick data");
            }
        }

        return tree;
    }
}
