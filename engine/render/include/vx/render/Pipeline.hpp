#pragma once

#include <string>
#include <vector>

#include "vx/core/Result.hpp"
#include "vx/core/Types.hpp"
#include "vx/rhi/Device.hpp"

namespace vx::render
{
    // Reads a compiled SPIR-V binary (.spv) from disk into a word buffer.
    core::Result<std::vector<u32>> LoadSpirv(const std::string& path);

    // Loads the built-in cube shaders (from the compiled shader directory) and
    // builds the standard mesh pipeline on the given device. Shader ownership
    // lives in the render layer, not the RHI.
    core::Result<rhi::PipelineHandle> CreateCubePipeline(rhi::Device& device,
                                                         rhi::Device::BlendMode blend = rhi::Device::BlendMode::Opaque);

    // Same mesh pipeline but with an extended push constant (MVP + lightDir)
    // so the fragment shader receives a dynamic light direction. Use
    // device.kExtendedPushSize when creating.
    core::Result<rhi::PipelineHandle> CreateLightPipeline(rhi::Device& device,
                                                           rhi::Device::BlendMode blend = rhi::Device::BlendMode::Opaque);

    // Wireframe pipeline using line-list topology with a simple unlit shader.
    // Lines are drawn as 1-pixel-wide with per-vertex colors (no lighting).
    // Uses the standard 64-byte push constant (MVP only).
    core::Result<rhi::PipelineHandle> CreateWireframePipeline(rhi::Device& device);
}
