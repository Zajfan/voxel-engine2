#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "vx/core/Types.hpp"
#include "vx/render/Camera.hpp"
#include "vx/render/Culling.hpp"
#include "vx/rhi/Device.hpp"
#include "vx/volume/Lod.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

namespace vx::render
{
    // Streams a voxel volume to the GPU as per-brick chunk meshes: picks a LOD
    // level by camera distance, keeps only chunks within a residency radius
    // resident, and frustum-culls them each frame. No new RHI is required —
    // chunks are ordinary meshes drawn through Device::RenderFrame.
    class VoxelSceneRenderer
    {
    public:
        struct FrameStats
        {
            u32 lod = 0;
            u32 residentChunks = 0;
            u32 drawnChunks = 0;
            u32 culledChunks = 0;
        };

        // Builds the LOD pyramid from a base volume (consumed); `lodLevels`
        // coarser levels are generated above level 0.
        void SetVolume(volume::VoxelTree<volume::MaterialVoxel> base, u32 lodLevels);

        // Distance from the scene centre at which LOD 0 yields to coarser levels.
        void SetLodBaseDistance(f32 distance)
        {
            m_lodBaseDistance = distance;
        }

        // When true (default), uses the culled-face mesher. When false, uses
        // the greedy mesher which merges adjacent coplanar faces.
        void SetGreedyMeshing(bool enabled)
        {
            m_greedyMeshing = enabled;
        }

        // Renders the scene. Returns frame statistics.
        // `opaquePipeline` draws opaque chunks; `alphaPipeline` draws
        // chunks containing transparent materials (multi-pass: opaque
        // first, transparent on top with depth-write disabled).
        // `extraOpaqueItems` are drawn at the start of the opaque pass
        // (e.g. skybox). `extraAlphaItems` are drawn after all chunks
        // in the alpha pass (e.g. block highlight overlays).
        // `lightDir` is an optional world-space light direction for
        // pipelines created with kExtendedPushSize.
        FrameStats Render(rhi::Device& device,
                          rhi::PipelineHandle opaquePipeline,
                          rhi::PipelineHandle alphaPipeline,
                          const Camera& camera,
                          f32 residencyRadius, const rhi::ClearColor& clear,
                          std::span<const rhi::DrawItem> extraAlphaItems = {},
                          std::span<const rhi::DrawItem> extraOpaqueItems = {},
                          const glm::vec4* lightDir = nullptr,
                          const glm::vec4* fogColor = nullptr,
                          rhi::PipelineHandle overlayPipeline = rhi::PipelineHandle::Invalid,
                          std::span<const rhi::DrawItem> overlayItems = {});

        // Returns the scene centroid (computed from brick centers).
        [[nodiscard]] const glm::vec3& Center() const
        {
            return m_center;
        }

        // Releases all GPU chunk meshes. Call before the device is destroyed.
        void Release(rhi::Device& device);

        // Evicts all resident chunks and releases their GPU resources, but
        // keeps the LOD pyramid intact. Useful when toggling meshing mode.
        void ClearResident(rhi::Device& device);

        // Returns the base (level-0) voxel tree for editing.
        [[nodiscard]] const volume::VoxelTree<volume::MaterialVoxel>* Tree() const
        {
            return m_lods.empty() ? nullptr : &m_lods[0];
        }

        [[nodiscard]] volume::VoxelTree<volume::MaterialVoxel>* Tree()
        {
            return m_lods.empty() ? nullptr : &m_lods[0];
        }

        // Rebuilds the LOD pyramid from the current base tree. Call after
        // editing the tree returned by Tree(). Clears all resident chunks.
        void RebuildLods(rhi::Device& device, u32 lodLevels = 3)
        {
            if (m_lods.empty()) return;
            device.WaitIdle();
            ClearResident(device);
            m_lods = volume::BuildLodPyramid(std::move(m_lods[0]), lodLevels);
        }

    private:
        struct ChunkKey
        {
            u32 lod = 0;
            i32 x = 0;
            i32 y = 0;
            i32 z = 0;

            friend bool operator==(const ChunkKey&, const ChunkKey&) = default;
        };

        struct ChunkKeyHash
        {
            std::size_t operator()(const ChunkKey& key) const noexcept;
        };

        struct ResidentChunk
        {
            rhi::MeshHandle mesh = rhi::MeshHandle::Invalid;
            Aabb bounds{};
            bool hasTransparent = false;
        };

        std::vector<volume::VoxelTree<volume::MaterialVoxel>> m_lods;
        std::unordered_map<ChunkKey, ResidentChunk, ChunkKeyHash> m_resident;
        glm::vec3 m_center{0.0f};
        f32 m_lodBaseDistance = 80.0f;
        bool m_greedyMeshing = false;
    };
}
