#pragma once

#include <memory>

#include <glm/glm.hpp>

#include "vx/core/Types.hpp"
#include "vx/render/Camera.hpp"
#include "vx/render/Culling.hpp"
#include "vx/render/VoxelSceneRenderer.hpp"
#include "vx/rhi/Device.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

namespace vx::engine
{
    // A simple scene holding a voxel volume + its renderer. The default camera
    // looks at the scene centroid from a configurable distance.
    class Scene
    {
    public:
        Scene() = default;

        // Sets the voxel volume (consumed) with the given number of LOD levels.
        void SetVolume(volume::VoxelTree<volume::MaterialVoxel> volume, u32 lodLevels = 3)
        {
            m_renderer.SetVolume(std::move(volume), lodLevels);
            m_center = m_renderer.Center();
        }

        // Access the LOD renderer for configuration.
        [[nodiscard]] render::VoxelSceneRenderer& Renderer()
        {
            return m_renderer;
        }

        // Renders one frame (two-pass: opaque then transparent).
        void Render(rhi::Device& device,
                    rhi::PipelineHandle opaquePipeline,
                    rhi::PipelineHandle alphaPipeline,
                    const render::Camera& camera,
                    f32 residencyRadius,
                    const rhi::ClearColor& clear)
        {
            m_renderer.Render(device, opaquePipeline, alphaPipeline, camera, residencyRadius, clear);
        }

        // Releases GPU resources. Call before device destruction.
        void Release(rhi::Device& device)
        {
            m_renderer.Release(device);
        }

    private:
        render::VoxelSceneRenderer m_renderer;
        glm::vec3 m_center{0.0f};
    };
}
