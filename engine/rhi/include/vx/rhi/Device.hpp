#pragma once

#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "vx/rhi/Types.hpp"

namespace vx::rhi
{
    // Backend-agnostic GPU device. Concrete backends (Vulkan first) live behind
    // this interface so the renderer never names an API directly. The surface
    // grows with each render phase; Phase 2 adds static meshes, a mesh pipeline
    // built from SPIR-V, and a depth-tested frame that draws them.
    class Device
    {
    public:
        virtual ~Device() = default;

        Device(const Device&) = delete;
        Device& operator=(const Device&) = delete;
        Device(Device&&) = delete;
        Device& operator=(Device&&) = delete;

        // Upload an immutable mesh and return a handle to it.
        virtual MeshHandle CreateMesh(std::span<const MeshVertex> vertices,
                                      std::span<const u32> indices) = 0;
        virtual void DestroyMesh(MeshHandle mesh) = 0;

        // Blend mode for the mesh pipeline.
        enum class BlendMode
        {
            Opaque,
            AlphaBlend
        };

        // Primitive topology for rasterization.
        enum class Topology
        {
            TriangleList,
            LineList
        };

        // Build a graphics pipeline for the standard mesh vertex layout from
        // compiled SPIR-V. The shaders (and thus the look) are owned by the
        // caller; the RHI only knows how to turn them into a pipeline.
        // `pushConstantSize` specifies the total push constant range (default
        // sizeof(Mat4) = 64). For extended push constants (e.g. with lightDir),
        // both vertex and fragment stages are made accessible.
        virtual PipelineHandle CreateMeshPipeline(std::span<const u32> vertexSpirv,
                                                   std::span<const u32> fragmentSpirv,
                                                   BlendMode blend = BlendMode::Opaque,
                                                   u32 pushConstantSize = sizeof(Mat4),
                                                   Topology topology = Topology::TriangleList) = 0;

        // A single render pass within a frame: a pipeline and the items to draw.
        struct RenderPass
        {
            PipelineHandle pipeline;
            std::span<const DrawItem> items;
        };

        // Acquire, clear (colour + depth), draw every item with the given
        // pipeline, and present. Each item carries its own MVP push constant.
        // When `lightDir` is non-null, the pipeline must have been created with
        // a push constant size of kExtendedPushSize, and the light direction
        // is pushed at offset 64 (fragment stage).
        // When `fogColor` is non-null, the pipeline must have been created with
        // a push constant size of kExtendedPushSize, and fog parameters are
        // pushed at offset 80 (fragment stage, vec4 rgba where a = density).
        virtual void RenderFrame(PipelineHandle pipeline, std::span<const DrawItem> items,
                                 const ClearColor& clear,
                                 const glm::vec4* lightDir = nullptr,
                                 const glm::vec4* fogColor = nullptr) = 0;

        // Multi-pass variant: the first pass clears the framebuffer, subsequent
        // passes blend over the existing contents. Each pass can use a different
        // pipeline (e.g. opaque then alpha-blended).
        virtual void RenderFrameMulti(std::span<const RenderPass> passes,
                                       const ClearColor& clear,
                                       const glm::vec4* lightDir = nullptr,
                                       const glm::vec4* fogColor = nullptr) = 0;

        // Size of the extended push constant that includes MVP + lightDir + fog.
        static constexpr u32 kExtendedPushSize = sizeof(Mat4) + 2 * sizeof(glm::vec4);

        // Report a new surface size; the swapchain is rebuilt before the next
        // frame. Safe to call with a zero size (e.g. while minimised).
        virtual void NotifyResize(Extent2D size) = 0;

        // Block until the GPU has finished all work. Call before teardown.
        virtual void WaitIdle() = 0;

        // --- Compute / ray-march path (Phase 5) ---

        // Creates a compute pipeline from compiled SPIR-V.
        // Returns Invalid on failure.
        virtual PipelineHandle CreateComputePipeline(std::span<const u32> computeSpirv) = 0;

        // Destroys a compute pipeline.
        virtual void DestroyComputePipeline(PipelineHandle pipeline) = 0;

        // Performs a ray-march render pass: uploads the voxel grid as a 3D
        // storage image, dispatches a compute shader, and presents the result.
        // `voxelData` is a gridEdge^3 array of DensityVoxel.
        struct DensityVoxel
        {
            u8 r, g, b, density;
        };
        virtual void RenderRayMarch(PipelineHandle computePipeline,
                                    std::span<const DensityVoxel> voxelData,
                                    u32 gridEdge, const ClearColor& clear,
                                    const Extent2D& viewport,
                                    const glm::mat4& viewMatrix,
                                    const glm::mat4& projMatrix,
                                    glm::vec3 cameraPos) = 0;

    protected:
        Device() = default;
    };
}
