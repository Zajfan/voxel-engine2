#pragma once

#include <vector>

#include <glm/glm.hpp>

#include "vx/core/Result.hpp"
#include "vx/core/Types.hpp"
#include "vx/rhi/Device.hpp"
#include "vx/volume/VoxelTree.hpp"

namespace vx::render
{
    // Phase 5: ray-marched SVO renderer (compute-based).
    // Flattens a region of the voxel tree into a dense grid on the GPU and
    // ray-marches it with a compute shader.
    class RayMarchRenderer
    {
    public:
        RayMarchRenderer() = default;
        ~RayMarchRenderer();

        RayMarchRenderer(const RayMarchRenderer&) = delete;
        RayMarchRenderer& operator=(const RayMarchRenderer&) = delete;

        // Initialises (loads compute shader, creates pipeline). Call once.
        core::Result<void> Init(rhi::Device& device);

        // Sets the voxel volume to render. The region centered on `center`
        // with `gridEdge^3` voxels is uploaded as a dense grid.
        void SetVolume(const volume::VoxelTree<volume::MaterialVoxel>& tree,
                       glm::vec3 center, u32 gridEdge = 64);

        // Renders one frame of the ray-marched view. Must be called every frame
        // while the ray-march mode is active.
        void Render(rhi::Device& device, const rhi::ClearColor& clear,
                    rhi::Extent2D viewport,
                    const glm::mat4& viewMatrix,
                    const glm::mat4& projMatrix,
                    glm::vec3 cameraPos);

        // Releases GPU resources. Call before device destruction.
        void Release(rhi::Device& device);

    private:
        rhi::PipelineHandle m_computePipeline = rhi::PipelineHandle::Invalid;
        std::vector<rhi::Device::DensityVoxel> m_voxelData;
        u32 m_gridEdge = 0;
        glm::vec3 m_center{0.0f};
        bool m_initialized = false;
    };
}
