#include "vx/render/RayMarchRenderer.hpp"

#include <cmath>

#include <glm/glm.hpp>

#include "vx/render/Pipeline.hpp"
#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"

#ifndef VX_SHADER_DIR
#define VX_SHADER_DIR "."
#endif

namespace vx::render
{
    RayMarchRenderer::~RayMarchRenderer()
    {
        // Resources must be released before destruction.
    }

    core::Result<void> RayMarchRenderer::Init(rhi::Device& device)
    {
        const std::string shaderDir = VX_SHADER_DIR;
        auto computeSpirv = LoadSpirv(shaderDir + "/raytrace.comp.spv");
        if (!computeSpirv)
        {
            return std::unexpected(computeSpirv.error());
        }

        m_computePipeline = device.CreateComputePipeline(*computeSpirv);
        if (m_computePipeline == rhi::PipelineHandle::Invalid)
        {
            return core::MakeError("Failed to create ray-march compute pipeline");
        }

        m_initialized = true;
        return {};
    }

    void RayMarchRenderer::SetVolume(const volume::VoxelTree<volume::MaterialVoxel>& tree,
                                     glm::vec3 center, u32 gridEdge)
    {
        m_center = center;
        m_gridEdge = gridEdge;
        m_voxelData.resize(static_cast<std::size_t>(gridEdge) * gridEdge * gridEdge);

        const i32 half = static_cast<i32>(gridEdge) / 2;
        const i32 originX = static_cast<i32>(std::round(center.x)) - half;
        const i32 originY = static_cast<i32>(std::round(center.y)) - half;
        const i32 originZ = static_cast<i32>(std::round(center.z)) - half;

        for (u32 z = 0; z < gridEdge; ++z)
        {
            for (u32 y = 0; y < gridEdge; ++y)
            {
                for (u32 x = 0; x < gridEdge; ++x)
                {
                    const auto idx = static_cast<std::size_t>(x + y * gridEdge + z * gridEdge * gridEdge);
                    const volume::Coord world{originX + static_cast<i32>(x),
                                              originY + static_cast<i32>(y),
                                              originZ + static_cast<i32>(z)};
                    const auto voxel = tree.Get(world);
                    const bool solid = voxel.material != 0;

                    rhi::Device::DensityVoxel dv{};
                    if (solid)
                    {
                        // Sample colour from the material.
                        const f32 h = static_cast<f32>(voxel.material) * 0.6180339887f;
                        const f32 r = 0.3f + 0.7f * (0.5f + 0.5f * std::sin(h * 1.0f));
                        const f32 g = 0.3f + 0.7f * (0.5f + 0.5f * std::sin(h * 2.0f + 2.0f));
                        const f32 b = 0.3f + 0.7f * (0.5f + 0.5f * std::sin(h * 3.0f + 4.0f));
                        dv.r = static_cast<u8>(r * 255.0f);
                        dv.g = static_cast<u8>(g * 255.0f);
                        dv.b = static_cast<u8>(b * 255.0f);
                        dv.density = 255;
                    }
                    else
                    {
                        dv.r = 0;
                        dv.g = 0;
                        dv.b = 0;
                        dv.density = 0;
                    }
                    m_voxelData[idx] = dv;
                }
            }
        }
    }

    void RayMarchRenderer::Render(rhi::Device& device, const rhi::ClearColor& clear,
                                  rhi::Extent2D viewport,
                                  const glm::mat4& viewMatrix,
                                  const glm::mat4& projMatrix,
                                  glm::vec3 cameraPos)
    {
        if (!m_initialized || m_gridEdge == 0) return;

        device.RenderRayMarch(m_computePipeline, m_voxelData, m_gridEdge, clear, viewport,
                              viewMatrix, projMatrix, cameraPos);
    }

    void RayMarchRenderer::Release(rhi::Device& device)
    {
        if (m_computePipeline != rhi::PipelineHandle::Invalid)
        {
            device.DestroyComputePipeline(m_computePipeline);
            m_computePipeline = rhi::PipelineHandle::Invalid;
        }
        m_initialized = false;
        m_voxelData.clear();
        m_gridEdge = 0;
    }
}
