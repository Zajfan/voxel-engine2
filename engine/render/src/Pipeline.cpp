#include "vx/render/Pipeline.hpp"

#include <fstream>
#include <ios>

#ifndef VX_SHADER_DIR
#define VX_SHADER_DIR "."
#endif

namespace vx::render
{
    core::Result<std::vector<u32>> LoadSpirv(const std::string& path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file)
        {
            return core::MakeError("Failed to open SPIR-V file: " + path);
        }

        const std::streamsize byteSize = file.tellg();
        if (byteSize <= 0 || (byteSize % 4) != 0)
        {
            return core::MakeError("Invalid SPIR-V size for: " + path);
        }

        std::vector<u32> words(static_cast<std::size_t>(byteSize) / sizeof(u32));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(words.data()), byteSize);
        if (!file)
        {
            return core::MakeError("Failed to read SPIR-V file: " + path);
        }
        return words;
    }

    core::Result<rhi::PipelineHandle> CreateCubePipeline(rhi::Device& device,
                                                         rhi::Device::BlendMode blend)
    {
        const std::string shaderDir = VX_SHADER_DIR;
        auto vertex = LoadSpirv(shaderDir + "/cube.vert.spv");
        if (!vertex)
        {
            return std::unexpected(vertex.error());
        }
        auto fragment = LoadSpirv(shaderDir + "/cube.frag.spv");
        if (!fragment)
        {
            return std::unexpected(fragment.error());
        }

        const rhi::PipelineHandle handle = device.CreateMeshPipeline(*vertex, *fragment, blend);
        if (handle == rhi::PipelineHandle::Invalid)
        {
            return core::MakeError("Device failed to create the cube pipeline");
        }
        return handle;
    }

    core::Result<rhi::PipelineHandle> CreateLightPipeline(rhi::Device& device,
                                                          rhi::Device::BlendMode blend)
    {
        const std::string shaderDir = VX_SHADER_DIR;
        auto vertex = LoadSpirv(shaderDir + "/cube_light.vert.spv");
        if (!vertex)
        {
            return std::unexpected(vertex.error());
        }
        auto fragment = LoadSpirv(shaderDir + "/cube_light.frag.spv");
        if (!fragment)
        {
            return std::unexpected(fragment.error());
        }

        const rhi::PipelineHandle handle = device.CreateMeshPipeline(
            *vertex, *fragment, blend, rhi::Device::kExtendedPushSize);
        if (handle == rhi::PipelineHandle::Invalid)
        {
            return core::MakeError("Device failed to create the light pipeline");
        }
        return handle;
    }

    core::Result<rhi::PipelineHandle> CreateWireframePipeline(rhi::Device& device)
    {
        const std::string shaderDir = VX_SHADER_DIR;
        auto vertex = LoadSpirv(shaderDir + "/wire.vert.spv");
        if (!vertex)
        {
            return std::unexpected(vertex.error());
        }
        auto fragment = LoadSpirv(shaderDir + "/wire.frag.spv");
        if (!fragment)
        {
            return std::unexpected(fragment.error());
        }

        const rhi::PipelineHandle handle = device.CreateMeshPipeline(
            *vertex, *fragment, rhi::Device::BlendMode::AlphaBlend, sizeof(rhi::Mat4),
            rhi::Device::Topology::LineList);
        if (handle == rhi::PipelineHandle::Invalid)
        {
            return core::MakeError("Device failed to create the wireframe pipeline");
        }
        return handle;
    }
}
