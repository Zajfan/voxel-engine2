#include "vx/render/VoxelSceneRenderer.hpp"

#include <cstring>
#include <future>
#include <span>
#include <unordered_set>
#include <vector>

#include "vx/mesh/CulledMesher.hpp"
#include "vx/mesh/GreedyMesher.hpp"
#include "vx/mesh/Mesh.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Lod.hpp"

namespace vx::render
{
    namespace
    {
        constexpr u32 kBrickEdge = volume::Brick<volume::MaterialVoxel>::kEdge;
    }

    std::size_t VoxelSceneRenderer::ChunkKeyHash::operator()(const ChunkKey& key) const noexcept
    {
        std::size_t hash = std::hash<u32>{}(key.lod);
        const auto mix = [&hash](i32 value) {
            hash ^= std::hash<i32>{}(value) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        };
        mix(key.x);
        mix(key.y);
        mix(key.z);
        return hash;
    }

    void VoxelSceneRenderer::SetVolume(volume::VoxelTree<volume::MaterialVoxel> base, u32 lodLevels)
    {
        // Scene centre = centroid of base brick centres, used as the LOD anchor.
        glm::dvec3 sum{0.0};
        u64 count = 0;
        const f32 voxelSize = base.voxelSize();
        base.ForEachBrick([&](volume::Coord origin, const volume::Brick<volume::MaterialVoxel>&) {
            sum += glm::dvec3(BrickAabb(origin, voxelSize, kBrickEdge).Center());
            ++count;
        });
        m_center = count > 0 ? glm::vec3(sum / static_cast<double>(count)) : glm::vec3(0.0f);

        m_lods = volume::BuildLodPyramid(std::move(base), lodLevels);
    }

    VoxelSceneRenderer::FrameStats VoxelSceneRenderer::Render(rhi::Device& device,
                                                               rhi::PipelineHandle opaquePipeline,
                                                               rhi::PipelineHandle alphaPipeline,
                                                               const Camera& camera, f32 residencyRadius,
                                                               const rhi::ClearColor& clear,
                                                               std::span<const rhi::DrawItem> extraAlphaItems,
                                                               std::span<const rhi::DrawItem> extraOpaqueItems,
                                                               const glm::vec4* lightDir,
                                                               const glm::vec4* fogColor,
                                                               rhi::PipelineHandle overlayPipeline,
                                                               std::span<const rhi::DrawItem> overlayItems)
    {
        FrameStats stats;
        if (m_lods.empty())
        {
            device.RenderFrame(opaquePipeline, std::span<const rhi::DrawItem>{}, clear, nullptr, fogColor);
            return stats;
        }

        const u32 maxLod = static_cast<u32>(m_lods.size() - 1);

        // Collect work for chunks that need meshing, with brick data copies.
        struct ChunkWork
        {
            ChunkKey key;
            Aabb bounds;
            bool hasTransparent;
            volume::Coord origin;
            std::array<volume::MaterialVoxel, kBrickEdge * kBrickEdge * kBrickEdge> voxels;
            const volume::VoxelTree<volume::MaterialVoxel>* tree;
        };
        std::unordered_set<ChunkKey, ChunkKeyHash> needed;
        std::vector<ChunkWork> pendingWork;
        pendingWork.reserve(128);

        for (u32 lod = 0; lod <= maxLod; ++lod)
        {
            const auto& tree = m_lods[lod];
            const f32 vs = tree.voxelSize();
            const f32 brickHalfDiagonal = 0.5f * static_cast<f32>(kBrickEdge) * vs * 1.7320508f;

            tree.ForEachBrick([&](volume::Coord origin, const volume::Brick<volume::MaterialVoxel>& brick) {
                const Aabb bounds = BrickAabb(origin, vs, kBrickEdge);
                const f32 dist = glm::length(bounds.Center() - camera.position);
                if (dist > residencyRadius + brickHalfDiagonal) return;
                if (SelectLod(dist, m_lodBaseDistance, maxLod) != lod) return;

                const ChunkKey key{lod, origin.x, origin.y, origin.z};
                needed.insert(key);
                if (m_resident.find(key) != m_resident.end()) return;

                bool hasTransparent = false;
                constexpr u32 kVoxCount = kBrickEdge * kBrickEdge * kBrickEdge;
                const auto* src = brick.Data();
                std::array<volume::MaterialVoxel, kVoxCount> copy;
                for (u32 i = 0; i < kVoxCount; ++i)
                {
                    copy[i] = src[i];
                    if (src[i].material != 0 && src[i].material % 2 == 0)
                        hasTransparent = true;
                }
                pendingWork.push_back(ChunkWork{key, bounds, hasTransparent, origin, std::move(copy), &m_lods[lod]});
            });
        }

        // Mesh pending chunks in parallel.
        if (!pendingWork.empty())
        {
            constexpr u32 kVoxCount = kBrickEdge * kBrickEdge * kBrickEdge;
            using BrickData = std::array<volume::MaterialVoxel, kVoxCount>;

            // Reconstruct brick from copied data for the worker thread.
            auto meshBrick = [](const volume::VoxelTree<volume::MaterialVoxel>& lodTree,
                                const BrickData& data, volume::Coord origin,
                                bool greedy) -> mesh::Mesh {
                volume::Brick<volume::MaterialVoxel> brick;
                std::memcpy(brick.Data(), data.data(), sizeof(volume::MaterialVoxel) * data.size());
                return greedy
                    ? mesh::BuildGreedyMeshForBrick(lodTree, origin, brick)
                    : mesh::BuildCulledMeshForBrick(lodTree, origin, brick);
            };

            std::vector<std::future<std::pair<ChunkKey, mesh::Mesh>>> futures;
            futures.reserve(pendingWork.size());
            for (const auto& w : pendingWork)
            {
                futures.push_back(std::async(std::launch::async,
                    [&w, greedy = m_greedyMeshing, &meshBrick]() {
                        auto built = meshBrick(*w.tree, w.voxels, w.origin, greedy);
                        return std::pair{w.key, std::move(built)};
                    }));
            }

            for (std::size_t i = 0; i < pendingWork.size(); ++i)
            {
                auto result = futures[i].get();
                const auto& w = pendingWork[i];
                ResidentChunk chunk{rhi::MeshHandle::Invalid, w.bounds, w.hasTransparent};
                if (!result.second.Empty())
                {
                    const auto& built = result.second;
                    std::vector<rhi::MeshVertex> gpu(built.vertices.size());
                    std::memcpy(gpu.data(), built.vertices.data(),
                                built.vertices.size() * sizeof(rhi::MeshVertex));
                    chunk.mesh = device.CreateMesh(gpu, built.indices);
                }
                m_resident.emplace(w.key, chunk);
            }
        }

        // Evict chunks that are no longer needed (out of range or wrong LOD).
        for (auto it = m_resident.begin(); it != m_resident.end();)
        {
            if (needed.find(it->first) == needed.end())
            {
                if (it->second.mesh != rhi::MeshHandle::Invalid)
                {
                    device.DestroyMesh(it->second.mesh);
                }
                it = m_resident.erase(it);
            }
            else
            {
                ++it;
            }
        }
        stats.residentChunks = static_cast<u32>(m_resident.size());

        // Compute the highest LOD actually drawn for the stats.
        {
            u32 highest = maxLod;
            for (const auto& k : needed)
                highest = std::min(highest, k.lod);
            stats.lod = highest;
        }

        // Frustum-cull the resident chunks and build draw lists.
        const Frustum frustum = Frustum::FromViewProjection(camera.ViewProjectionMatrix());
        const rhi::Mat4 viewProj = camera.ViewProjection();
        std::vector<rhi::DrawItem> opaqueItems;
        std::vector<rhi::DrawItem> alphaItems;
        opaqueItems.reserve(m_resident.size());
        alphaItems.reserve(m_resident.size());
        for (const auto& [key, chunk] : m_resident)
        {
            if (chunk.mesh == rhi::MeshHandle::Invalid) continue;
            if (frustum.Intersects(chunk.bounds))
            {
                (chunk.hasTransparent ? alphaItems : opaqueItems)
                    .push_back(rhi::DrawItem{chunk.mesh, viewProj});
                ++stats.drawnChunks;
            }
            else
            {
                ++stats.culledChunks;
            }
        }

        // Append extra alpha items (e.g. block highlight).
        for (const auto& item : extraAlphaItems) alphaItems.push_back(item);

        // Prepend extra opaque items (e.g. skybox).
        for (auto it = extraOpaqueItems.rbegin(); it != extraOpaqueItems.rend(); ++it)
        {
            opaqueItems.insert(opaqueItems.begin(), *it);
        }

        // Multi-pass: opaque (clears), then transparent (loads), then overlay.
        std::array<rhi::Device::RenderPass, 3> passes{{
            rhi::Device::RenderPass{opaquePipeline, opaqueItems},
            rhi::Device::RenderPass{alphaPipeline, alphaItems},
            rhi::Device::RenderPass{overlayPipeline, overlayItems},
        }};
        u32 passCount = 1;
        if (!alphaItems.empty()) passCount = 2;
        if (overlayPipeline != rhi::PipelineHandle::Invalid && !overlayItems.empty()) passCount = 3;
        const std::span<const rhi::Device::RenderPass> activePasses(passes.data(), passCount);
        device.RenderFrameMulti(activePasses, clear, lightDir, fogColor);
        return stats;
    }

    void VoxelSceneRenderer::Release(rhi::Device& device)
    {
        for (const auto& [key, chunk] : m_resident)
        {
            if (chunk.mesh != rhi::MeshHandle::Invalid)
            {
                device.DestroyMesh(chunk.mesh);
            }
        }
        m_resident.clear();
    }

    void VoxelSceneRenderer::ClearResident(rhi::Device& device)
    {
        for (auto& [key, chunk] : m_resident)
        {
            if (chunk.mesh != rhi::MeshHandle::Invalid)
            {
                device.DestroyMesh(chunk.mesh);
            }
        }
        m_resident.clear();
    }
}
