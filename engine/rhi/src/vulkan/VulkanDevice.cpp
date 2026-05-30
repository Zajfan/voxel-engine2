#include "vx/rhi/vulkan/VulkanDevice.hpp"

#include <VkBootstrap.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "vx/core/Log.hpp"

namespace vx::rhi::vulkan
{
    namespace
    {
        constexpr u32 kMaxFramesInFlight = 2;
        constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;

        struct MeshResource
        {
            VkBuffer vertexBuffer = VK_NULL_HANDLE;
            VkDeviceMemory vertexMemory = VK_NULL_HANDLE;
            VkBuffer indexBuffer = VK_NULL_HANDLE;
            VkDeviceMemory indexMemory = VK_NULL_HANDLE;
            u32 indexCount = 0;
        };

        struct PipelineResource
        {
            VkPipeline pipeline = VK_NULL_HANDLE;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipelineLoad = VK_NULL_HANDLE; // variant for load render pass (transparent)
            u32 pushConstantSize = sizeof(Mat4);
        };

        // Concrete Vulkan implementation of the backend-agnostic Device.
        class VulkanDevice final : public Device
        {
        public:
            VulkanDevice() = default;
            ~VulkanDevice() override
            {
                Cleanup();
            }

            core::Result<void> Init(const DeviceCreateInfo& info);

            MeshHandle CreateMesh(std::span<const MeshVertex> vertices,
                                  std::span<const u32> indices) override;
            void DestroyMesh(MeshHandle mesh) override;
            PipelineHandle CreateMeshPipeline(std::span<const u32> vertexSpirv,
                                              std::span<const u32> fragmentSpirv,
                                              BlendMode blend = BlendMode::Opaque,
                                              u32 pushConstantSize = sizeof(Mat4),
                                              Topology topology = Topology::TriangleList) override;
            PipelineHandle CreateComputePipeline(std::span<const u32> computeSpirv) override;
            void DestroyComputePipeline(PipelineHandle pipeline) override;
            void RenderRayMarch(PipelineHandle computePipeline,
                                std::span<const DensityVoxel> voxelData,
                                u32 gridEdge, const ClearColor& clear,
                                const Extent2D& viewport,
                                const glm::mat4& viewMatrix,
                                const glm::mat4& projMatrix,
                                glm::vec3 cameraPos) override;
            void RenderFrame(PipelineHandle pipeline, std::span<const DrawItem> items,
                             const ClearColor& clear,
                             const glm::vec4* lightDir = nullptr,
                             const glm::vec4* fogColor = nullptr) override;
            void RenderFrameMulti(std::span<const RenderPass> passes,
                                   const ClearColor& clear,
                                   const glm::vec4* lightDir = nullptr,
                                   const glm::vec4* fogColor = nullptr) override;
            void NotifyResize(Extent2D size) override;
            void WaitIdle() override;

        private:
            core::Result<void> CreateInstance(const DeviceCreateInfo& info);
            core::Result<void> CreateFrameSyncObjects();
            core::Result<void> RecreateSwapchain();
            core::Result<void> CreateRenderPass();
            core::Result<void> CreateDepthResources(VkExtent2D extent);
            core::Result<void> CreateFramebuffers();
            void DestroySwapchainResources();
            void Cleanup();

            bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                              VkBuffer& outBuffer, VkDeviceMemory& outMemory);
            void UploadToMemory(VkDeviceMemory memory, const void* data, VkDeviceSize size);
            std::optional<u32> FindMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const;
            VkShaderModule CreateShaderModule(std::span<const u32> spirv);
            void DrawItems(VkCommandBuffer cmd, const PipelineResource& pr,
                           std::span<const DrawItem> items, const glm::vec4* lightDir = nullptr,
                           const glm::vec4* fogColor = nullptr)
            {
                for (const DrawItem& item : items)
                {
                    auto meshIt = m_meshes.find(static_cast<u64>(item.mesh));
                    if (meshIt == m_meshes.end())
                    {
                        continue;
                    }
                    const MeshResource& mesh = meshIt->second;
                    vkCmdPushConstants(cmd, pr.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4),
                                       &item.mvp);
                    if (lightDir && pr.pushConstantSize > sizeof(Mat4))
                    {
                        vkCmdPushConstants(cmd, pr.layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                                           static_cast<u32>(sizeof(Mat4)), sizeof(glm::vec4), lightDir);
                    }
                    if (fogColor && pr.pushConstantSize > sizeof(Mat4) + sizeof(glm::vec4))
                    {
                        vkCmdPushConstants(cmd, pr.layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                                           static_cast<u32>(sizeof(Mat4) + sizeof(glm::vec4)),
                                           sizeof(glm::vec4), fogColor);
                    }
                    const VkDeviceSize offset = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vertexBuffer, &offset);
                    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
                }
            }

            void RecordAndPresent(u32 imageIndex, PipelineHandle pipeline, std::span<const DrawItem> items,
                                  const ClearColor& clear, const glm::vec4* lightDir = nullptr,
                                  const glm::vec4* fogColor = nullptr);
            void RecordAndPresentMulti(u32 imageIndex, std::span<const RenderPass> passes,
                                       const ClearColor& clear, const glm::vec4* lightDir = nullptr,
                                       const glm::vec4* fogColor = nullptr);

            vkb::Instance m_instance{};
            vkb::Device m_device{};
            vkb::Swapchain m_swapchain{};
            VkSurfaceKHR m_surface = VK_NULL_HANDLE;

            VkQueue m_graphicsQueue = VK_NULL_HANDLE;
            VkQueue m_presentQueue = VK_NULL_HANDLE;
            u32 m_graphicsQueueFamily = 0;

            std::vector<VkImage> m_images;
            std::vector<VkImageView> m_imageViews;
            std::vector<VkFramebuffer> m_framebuffers;

            VkRenderPass m_renderPass = VK_NULL_HANDLE;
            VkRenderPass m_renderPassLoad = VK_NULL_HANDLE;
            VkImage m_depthImage = VK_NULL_HANDLE;
            VkDeviceMemory m_depthMemory = VK_NULL_HANDLE;
            VkImageView m_depthView = VK_NULL_HANDLE;

            VkCommandPool m_commandPool = VK_NULL_HANDLE;
            std::array<VkCommandBuffer, kMaxFramesInFlight> m_commandBuffers{};
            std::array<VkSemaphore, kMaxFramesInFlight> m_imageAvailable{};
            std::array<VkFence, kMaxFramesInFlight> m_inFlight{};
            std::vector<VkSemaphore> m_renderFinished; // one per swapchain image

            std::unordered_map<u64, MeshResource> m_meshes;
            std::unordered_map<u64, PipelineResource> m_pipelines;
            std::unordered_map<u64, VkPipeline> m_computePipelines;
            u64 m_nextMeshId = 1;
            u64 m_nextPipelineId = 1;

            // Ray-march resources.
            VkDescriptorSetLayout m_rayMarchDescLayout = VK_NULL_HANDLE;
            VkDescriptorPool m_rayMarchDescPool = VK_NULL_HANDLE;
            VkDescriptorSet m_rayMarchDescSet = VK_NULL_HANDLE;
            VkImage m_rayMarchVoxelImage = VK_NULL_HANDLE;
            VkDeviceMemory m_rayMarchVoxelMemory = VK_NULL_HANDLE;
            VkImageView m_rayMarchVoxelView = VK_NULL_HANDLE;
            VkImage m_rayMarchOutputImage = VK_NULL_HANDLE;
            VkDeviceMemory m_rayMarchOutputMemory = VK_NULL_HANDLE;
            VkImageView m_rayMarchOutputView = VK_NULL_HANDLE;
            u32 m_rayMarchGridEdge = 0;
            u32 m_rayMarchViewportWidth = 0;
            u32 m_rayMarchViewportHeight = 0;

            u32 m_currentFrame = 0;
            Extent2D m_pendingExtent{};
            bool m_needsRecreate = false;
        };

        core::Result<void> VulkanDevice::CreateInstance(const DeviceCreateInfo& info)
        {
            const auto buildInstance = [&](bool withValidation) {
                vkb::InstanceBuilder builder;
                builder.set_app_name(info.applicationName)
                    .set_engine_name("VoxelEngine")
                    .require_api_version(1, 2, 0);
                for (const char* ext : info.instanceExtensions)
                {
                    builder.enable_extension(ext);
                }
                if (withValidation)
                {
                    builder.request_validation_layers(true).use_default_debug_messenger();
                }
                return builder.build();
            };

            auto result = buildInstance(info.enableValidation);
            if (!result && info.enableValidation)
            {
                core::LogWarn("Vulkan validation unavailable ({}); continuing without it",
                              result.error().message());
                result = buildInstance(false);
            }
            if (!result)
            {
                return core::MakeError(
                    std::format("Failed to create Vulkan instance: {}", result.error().message()));
            }
            m_instance = result.value();
            return {};
        }

        core::Result<void> VulkanDevice::Init(const DeviceCreateInfo& info)
        {
            if (auto r = CreateInstance(info); !r)
            {
                return r;
            }

            if (!info.createSurface)
            {
                return core::MakeError("No surface creation callback provided");
            }
            if (VkResult sr = info.createSurface(m_instance.instance, &m_surface); sr != VK_SUCCESS)
            {
                return core::MakeError(
                    std::format("Failed to create window surface (VkResult {})", static_cast<int>(sr)));
            }

            vkb::PhysicalDeviceSelector selector(m_instance);
            auto physResult = selector.set_surface(m_surface).set_minimum_version(1, 2).select();
            if (!physResult)
            {
                return core::MakeError(std::format("No suitable GPU found: {}", physResult.error().message()));
            }
            vkb::PhysicalDevice physicalDevice = physResult.value();
            core::LogInfo("Selected GPU: {}", physicalDevice.name);

            vkb::DeviceBuilder deviceBuilder(physicalDevice);
            auto deviceResult = deviceBuilder.build();
            if (!deviceResult)
            {
                return core::MakeError(
                    std::format("Failed to create logical device: {}", deviceResult.error().message()));
            }
            m_device = deviceResult.value();

            auto graphicsQueue = m_device.get_queue(vkb::QueueType::graphics);
            auto presentQueue = m_device.get_queue(vkb::QueueType::present);
            auto graphicsIndex = m_device.get_queue_index(vkb::QueueType::graphics);
            if (!graphicsQueue || !presentQueue || !graphicsIndex)
            {
                return core::MakeError("Failed to retrieve device queues");
            }
            m_graphicsQueue = graphicsQueue.value();
            m_presentQueue = presentQueue.value();
            m_graphicsQueueFamily = graphicsIndex.value();

            VkCommandPoolCreateInfo poolInfo{};
            poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = m_graphicsQueueFamily;
            if (vkCreateCommandPool(m_device.device, &poolInfo, nullptr, &m_commandPool) != VK_SUCCESS)
            {
                return core::MakeError("Failed to create command pool");
            }

            VkCommandBufferAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            allocInfo.commandPool = m_commandPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = kMaxFramesInFlight;
            if (vkAllocateCommandBuffers(m_device.device, &allocInfo, m_commandBuffers.data()) != VK_SUCCESS)
            {
                return core::MakeError("Failed to allocate command buffers");
            }

            m_pendingExtent = info.framebufferSize;

            if (auto r = CreateFrameSyncObjects(); !r)
            {
                return r;
            }
            if (auto r = RecreateSwapchain(); !r)
            {
                return r;
            }

            // Set up ray-march descriptor set layout.
            {
                std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
                bindings[0].binding = 0;
                bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                bindings[0].descriptorCount = 1;
                bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                bindings[1].binding = 1;
                bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                bindings[1].descriptorCount = 1;
                bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

                VkDescriptorSetLayoutCreateInfo dlInfo{};
                dlInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                dlInfo.bindingCount = static_cast<u32>(bindings.size());
                dlInfo.pBindings = bindings.data();
                if (vkCreateDescriptorSetLayout(m_device.device, &dlInfo, nullptr,
                                                &m_rayMarchDescLayout) != VK_SUCCESS)
                {
                    return core::MakeError("Failed to create ray-march descriptor set layout");
                }

                VkDescriptorPoolSize poolSizes[2] = {};
                poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                poolSizes[0].descriptorCount = 1;
                poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                poolSizes[1].descriptorCount = 1;

                VkDescriptorPoolCreateInfo dpInfo{};
                dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                dpInfo.maxSets = 1;
                dpInfo.poolSizeCount = 2;
                dpInfo.pPoolSizes = poolSizes;
                if (vkCreateDescriptorPool(m_device.device, &dpInfo, nullptr,
                                           &m_rayMarchDescPool) != VK_SUCCESS)
                {
                    return core::MakeError("Failed to create ray-march descriptor pool");
                }

                VkDescriptorSetAllocateInfo allocInfo{};
                allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                allocInfo.descriptorPool = m_rayMarchDescPool;
                allocInfo.descriptorSetCount = 1;
                allocInfo.pSetLayouts = &m_rayMarchDescLayout;
                if (vkAllocateDescriptorSets(m_device.device, &allocInfo,
                                             &m_rayMarchDescSet) != VK_SUCCESS)
                {
                    return core::MakeError("Failed to allocate ray-march descriptor set");
                }
            }

            return {};
        }

        core::Result<void> VulkanDevice::CreateFrameSyncObjects()
        {
            VkSemaphoreCreateInfo semInfo{};
            semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

            VkFenceCreateInfo fenceInfo{};
            fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

            for (u32 i = 0; i < kMaxFramesInFlight; ++i)
            {
                if (vkCreateSemaphore(m_device.device, &semInfo, nullptr, &m_imageAvailable[i]) != VK_SUCCESS ||
                    vkCreateFence(m_device.device, &fenceInfo, nullptr, &m_inFlight[i]) != VK_SUCCESS)
                {
                    return core::MakeError("Failed to create frame synchronisation objects");
                }
            }
            return {};
        }

        core::Result<void> VulkanDevice::CreateRenderPass()
        {
            std::array<VkAttachmentDescription, 2> attachments{};
            attachments[0].format = m_swapchain.image_format;
            attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
            attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            attachments[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

            attachments[1].format = kDepthFormat;
            attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
            attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkAttachmentReference colorRef{};
            colorRef.attachment = 0;
            colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkAttachmentReference depthRef{};
            depthRef.attachment = 1;
            depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &colorRef;
            subpass.pDepthStencilAttachment = &depthRef;

            VkSubpassDependency dependency{};
            dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
            dependency.dstSubpass = 0;
            dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            dependency.srcAccessMask = 0;
            dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            VkRenderPassCreateInfo rpInfo{};
            rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpInfo.attachmentCount = static_cast<u32>(attachments.size());
            rpInfo.pAttachments = attachments.data();
            rpInfo.subpassCount = 1;
            rpInfo.pSubpasses = &subpass;
            rpInfo.dependencyCount = 1;
            rpInfo.pDependencies = &dependency;

            if (vkCreateRenderPass(m_device.device, &rpInfo, nullptr, &m_renderPass) != VK_SUCCESS)
            {
                return core::MakeError("Failed to create render pass");
            }

            // Second render pass for transparent pass: loads existing attachments.
            attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            attachments[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            attachments[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            if (vkCreateRenderPass(m_device.device, &rpInfo, nullptr, &m_renderPassLoad) != VK_SUCCESS)
            {
                vkDestroyRenderPass(m_device.device, m_renderPass, nullptr);
                m_renderPass = VK_NULL_HANDLE;
                return core::MakeError("Failed to create load render pass");
            }
            return {};
        }

        core::Result<void> VulkanDevice::CreateDepthResources(VkExtent2D extent)
        {
            VkImageCreateInfo imageInfo{};
            imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            imageInfo.imageType = VK_IMAGE_TYPE_2D;
            imageInfo.format = kDepthFormat;
            imageInfo.extent = {extent.width, extent.height, 1};
            imageInfo.mipLevels = 1;
            imageInfo.arrayLayers = 1;
            imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
            imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
            imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(m_device.device, &imageInfo, nullptr, &m_depthImage) != VK_SUCCESS)
            {
                return core::MakeError("Failed to create depth image");
            }

            VkMemoryRequirements requirements{};
            vkGetImageMemoryRequirements(m_device.device, m_depthImage, &requirements);
            auto typeIndex = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!typeIndex)
            {
                return core::MakeError("No device-local memory type for depth image");
            }

            VkMemoryAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = requirements.size;
            allocInfo.memoryTypeIndex = *typeIndex;
            if (vkAllocateMemory(m_device.device, &allocInfo, nullptr, &m_depthMemory) != VK_SUCCESS)
            {
                return core::MakeError("Failed to allocate depth memory");
            }
            vkBindImageMemory(m_device.device, m_depthImage, m_depthMemory, 0);

            VkImageViewCreateInfo viewInfo{};
            viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            viewInfo.image = m_depthImage;
            viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            viewInfo.format = kDepthFormat;
            viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            viewInfo.subresourceRange.levelCount = 1;
            viewInfo.subresourceRange.layerCount = 1;
            if (vkCreateImageView(m_device.device, &viewInfo, nullptr, &m_depthView) != VK_SUCCESS)
            {
                return core::MakeError("Failed to create depth image view");
            }
            return {};
        }

        core::Result<void> VulkanDevice::CreateFramebuffers()
        {
            m_framebuffers.resize(m_imageViews.size(), VK_NULL_HANDLE);
            for (std::size_t i = 0; i < m_imageViews.size(); ++i)
            {
                std::array<VkImageView, 2> attachments{m_imageViews[i], m_depthView};
                VkFramebufferCreateInfo fbInfo{};
                fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                fbInfo.renderPass = m_renderPass;
                fbInfo.attachmentCount = static_cast<u32>(attachments.size());
                fbInfo.pAttachments = attachments.data();
                fbInfo.width = m_swapchain.extent.width;
                fbInfo.height = m_swapchain.extent.height;
                fbInfo.layers = 1;
                if (vkCreateFramebuffer(m_device.device, &fbInfo, nullptr, &m_framebuffers[i]) != VK_SUCCESS)
                {
                    return core::MakeError("Failed to create framebuffer");
                }
            }
            return {};
        }

        core::Result<void> VulkanDevice::RecreateSwapchain()
        {
            if (m_pendingExtent.width == 0 || m_pendingExtent.height == 0)
            {
                m_needsRecreate = true;
                return {};
            }

            vkDeviceWaitIdle(m_device.device);
            DestroySwapchainResources();

            vkb::SwapchainBuilder builder(m_device.physical_device, m_device.device, m_surface);
            builder.set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR)
                .set_desired_extent(m_pendingExtent.width, m_pendingExtent.height);

            const bool hadSwapchain = m_swapchain.swapchain != VK_NULL_HANDLE;
            if (hadSwapchain)
            {
                builder.set_old_swapchain(m_swapchain);
            }

            auto result = builder.build();
            if (!result)
            {
                return core::MakeError(std::format("Failed to create swapchain: {}", result.error().message()));
            }
            if (hadSwapchain)
            {
                vkb::destroy_swapchain(m_swapchain);
            }
            m_swapchain = result.value();

            auto images = m_swapchain.get_images();
            auto views = m_swapchain.get_image_views();
            if (!images || !views)
            {
                return core::MakeError("Failed to retrieve swapchain images/views");
            }
            m_images = images.value();
            m_imageViews = views.value();

            VkSemaphoreCreateInfo semInfo{};
            semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            m_renderFinished.resize(m_images.size(), VK_NULL_HANDLE);
            for (VkSemaphore& sem : m_renderFinished)
            {
                if (vkCreateSemaphore(m_device.device, &semInfo, nullptr, &sem) != VK_SUCCESS)
                {
                    return core::MakeError("Failed to create present semaphore");
                }
            }

            if (m_renderPass == VK_NULL_HANDLE)
            {
                if (auto r = CreateRenderPass(); !r)
                {
                    return r;
                }
            }
            if (auto r = CreateDepthResources(m_swapchain.extent); !r)
            {
                return r;
            }
            if (auto r = CreateFramebuffers(); !r)
            {
                return r;
            }

            m_needsRecreate = false;
            return {};
        }

        void VulkanDevice::DestroySwapchainResources()
        {
            for (VkFramebuffer fb : m_framebuffers)
            {
                if (fb != VK_NULL_HANDLE)
                {
                    vkDestroyFramebuffer(m_device.device, fb, nullptr);
                }
            }
            m_framebuffers.clear();

            if (m_depthView != VK_NULL_HANDLE)
            {
                vkDestroyImageView(m_device.device, m_depthView, nullptr);
                m_depthView = VK_NULL_HANDLE;
            }
            if (m_depthImage != VK_NULL_HANDLE)
            {
                vkDestroyImage(m_device.device, m_depthImage, nullptr);
                m_depthImage = VK_NULL_HANDLE;
            }
            if (m_depthMemory != VK_NULL_HANDLE)
            {
                vkFreeMemory(m_device.device, m_depthMemory, nullptr);
                m_depthMemory = VK_NULL_HANDLE;
            }

            if (!m_imageViews.empty())
            {
                m_swapchain.destroy_image_views(m_imageViews);
                m_imageViews.clear();
            }

            for (VkSemaphore sem : m_renderFinished)
            {
                if (sem != VK_NULL_HANDLE)
                {
                    vkDestroySemaphore(m_device.device, sem, nullptr);
                }
            }
            m_renderFinished.clear();
        }

        std::optional<u32> VulkanDevice::FindMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
        {
            VkPhysicalDeviceMemoryProperties memProps{};
            vkGetPhysicalDeviceMemoryProperties(m_device.physical_device, &memProps);
            for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
            {
                const bool typeOk = (typeBits & (1u << i)) != 0;
                const bool propsOk = (memProps.memoryTypes[i].propertyFlags & props) == props;
                if (typeOk && propsOk)
                {
                    return i;
                }
            }
            return std::nullopt;
        }

        bool VulkanDevice::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                        VkMemoryPropertyFlags props, VkBuffer& outBuffer,
                                        VkDeviceMemory& outMemory)
        {
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = size;
            bufferInfo.usage = usage;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(m_device.device, &bufferInfo, nullptr, &outBuffer) != VK_SUCCESS)
            {
                return false;
            }

            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(m_device.device, outBuffer, &requirements);
            auto typeIndex = FindMemoryType(requirements.memoryTypeBits, props);
            if (!typeIndex)
            {
                return false;
            }

            VkMemoryAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = requirements.size;
            allocInfo.memoryTypeIndex = *typeIndex;
            if (vkAllocateMemory(m_device.device, &allocInfo, nullptr, &outMemory) != VK_SUCCESS)
            {
                return false;
            }
            vkBindBufferMemory(m_device.device, outBuffer, outMemory, 0);
            return true;
        }

        void VulkanDevice::UploadToMemory(VkDeviceMemory memory, const void* data, VkDeviceSize size)
        {
            void* mapped = nullptr;
            vkMapMemory(m_device.device, memory, 0, size, 0, &mapped);
            std::memcpy(mapped, data, static_cast<std::size_t>(size));
            vkUnmapMemory(m_device.device, memory);
        }

        MeshHandle VulkanDevice::CreateMesh(std::span<const MeshVertex> vertices,
                                            std::span<const u32> indices)
        {
            if (vertices.empty() || indices.empty())
            {
                return MeshHandle::Invalid;
            }

            MeshResource resource{};
            resource.indexCount = static_cast<u32>(indices.size());
            const VkDeviceSize vbSize = vertices.size() * sizeof(MeshVertex);
            const VkDeviceSize ibSize = indices.size() * sizeof(u32);
            const VkMemoryPropertyFlags hostVisible =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            if (!CreateBuffer(vbSize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, hostVisible, resource.vertexBuffer,
                              resource.vertexMemory) ||
                !CreateBuffer(ibSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, hostVisible, resource.indexBuffer,
                              resource.indexMemory))
            {
                core::LogError("CreateMesh: buffer allocation failed");
                return MeshHandle::Invalid;
            }
            UploadToMemory(resource.vertexMemory, vertices.data(), vbSize);
            UploadToMemory(resource.indexMemory, indices.data(), ibSize);

            const u64 id = m_nextMeshId++;
            m_meshes.emplace(id, resource);
            return MeshHandle{id};
        }

        void VulkanDevice::DestroyMesh(MeshHandle mesh)
        {
            auto it = m_meshes.find(static_cast<u64>(mesh));
            if (it == m_meshes.end())
            {
                return;
            }
            vkDeviceWaitIdle(m_device.device);
            const MeshResource& r = it->second;
            vkDestroyBuffer(m_device.device, r.vertexBuffer, nullptr);
            vkFreeMemory(m_device.device, r.vertexMemory, nullptr);
            vkDestroyBuffer(m_device.device, r.indexBuffer, nullptr);
            vkFreeMemory(m_device.device, r.indexMemory, nullptr);
            m_meshes.erase(it);
        }

        VkShaderModule VulkanDevice::CreateShaderModule(std::span<const u32> spirv)
        {
            VkShaderModuleCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            info.codeSize = spirv.size() * sizeof(u32);
            info.pCode = spirv.data();
            VkShaderModule module = VK_NULL_HANDLE;
            if (vkCreateShaderModule(m_device.device, &info, nullptr, &module) != VK_SUCCESS)
            {
                return VK_NULL_HANDLE;
            }
            return module;
        }

        PipelineHandle VulkanDevice::CreateMeshPipeline(std::span<const u32> vertexSpirv,
                                                         std::span<const u32> fragmentSpirv,
                                                         BlendMode blend, u32 pushConstantSize,
                                                         Topology topology)
        {
            if (m_renderPass == VK_NULL_HANDLE)
            {
                core::LogError("CreateMeshPipeline: render pass not ready");
                return PipelineHandle::Invalid;
            }

            VkShaderModule vertModule = CreateShaderModule(vertexSpirv);
            VkShaderModule fragModule = CreateShaderModule(fragmentSpirv);
            if (vertModule == VK_NULL_HANDLE || fragModule == VK_NULL_HANDLE)
            {
                core::LogError("CreateMeshPipeline: shader module creation failed");
                if (vertModule != VK_NULL_HANDLE)
                {
                    vkDestroyShaderModule(m_device.device, vertModule, nullptr);
                }
                if (fragModule != VK_NULL_HANDLE)
                {
                    vkDestroyShaderModule(m_device.device, fragModule, nullptr);
                }
                return PipelineHandle::Invalid;
            }

            std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vertModule;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fragModule;
            stages[1].pName = "main";

            VkVertexInputBindingDescription binding{};
            binding.binding = 0;
            binding.stride = sizeof(MeshVertex);
            binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

            std::array<VkVertexInputAttributeDescription, 3> attributes{};
            attributes[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MeshVertex, position)};
            attributes[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MeshVertex, normal)};
            attributes[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(MeshVertex, color)};

            VkPipelineVertexInputStateCreateInfo vertexInput{};
            vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            vertexInput.vertexBindingDescriptionCount = 1;
            vertexInput.pVertexBindingDescriptions = &binding;
            vertexInput.vertexAttributeDescriptionCount = static_cast<u32>(attributes.size());
            vertexInput.pVertexAttributeDescriptions = attributes.data();

            VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
            inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            inputAssembly.topology = topology == Topology::LineList
                ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

            VkPipelineViewportStateCreateInfo viewportState{};
            viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            viewportState.viewportCount = 1;
            viewportState.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo rasterizer{};
            rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
            rasterizer.cullMode = VK_CULL_MODE_NONE; // Phase 2: draw both sides to de-risk winding
            rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            rasterizer.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo multisample{};
            multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
            multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo depthStencil{};
            depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            depthStencil.depthTestEnable = VK_TRUE;
            depthStencil.depthWriteEnable = VK_TRUE;
            depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

            VkPipelineColorBlendAttachmentState blendAttachment{};
            blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            blendAttachment.blendEnable = blend == BlendMode::AlphaBlend ? VK_TRUE : VK_FALSE;
            if (blend == BlendMode::AlphaBlend)
            {
                blendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                blendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                blendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
                blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                blendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
            }

            VkPipelineColorBlendStateCreateInfo colorBlend{};
            colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            colorBlend.attachmentCount = 1;
            colorBlend.pAttachments = &blendAttachment;

            std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT,
                                                        VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dynamicState{};
            dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dynamicState.dynamicStateCount = static_cast<u32>(dynamicStates.size());
            dynamicState.pDynamicStates = dynamicStates.data();

            VkPushConstantRange pushRange{};
            pushRange.stageFlags = pushConstantSize > sizeof(Mat4)
                ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
                : static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT);
            pushRange.offset = 0;
            pushRange.size = pushConstantSize;

            VkPipelineLayoutCreateInfo layoutInfo{};
            layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &pushRange;

            PipelineResource resource{};
            resource.pushConstantSize = pushConstantSize;
            if (vkCreatePipelineLayout(m_device.device, &layoutInfo, nullptr, &resource.layout) != VK_SUCCESS)
            {
                core::LogError("CreateMeshPipeline: pipeline layout creation failed");
                vkDestroyShaderModule(m_device.device, vertModule, nullptr);
                vkDestroyShaderModule(m_device.device, fragModule, nullptr);
                return PipelineHandle::Invalid;
            }

            VkGraphicsPipelineCreateInfo pipelineInfo{};
            pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            pipelineInfo.stageCount = static_cast<u32>(stages.size());
            pipelineInfo.pStages = stages.data();
            pipelineInfo.pVertexInputState = &vertexInput;
            pipelineInfo.pInputAssemblyState = &inputAssembly;
            pipelineInfo.pViewportState = &viewportState;
            pipelineInfo.pRasterizationState = &rasterizer;
            pipelineInfo.pMultisampleState = &multisample;
            pipelineInfo.pDepthStencilState = &depthStencil;
            pipelineInfo.pColorBlendState = &colorBlend;
            pipelineInfo.pDynamicState = &dynamicState;
            pipelineInfo.layout = resource.layout;
            pipelineInfo.renderPass = m_renderPass;
            pipelineInfo.subpass = 0;

            const VkResult created = vkCreateGraphicsPipelines(m_device.device, VK_NULL_HANDLE, 1,
                                                               &pipelineInfo, nullptr, &resource.pipeline);
            // Create a variant against the load render pass for alpha blend pipelines.
            if (blend == BlendMode::AlphaBlend && m_renderPassLoad != VK_NULL_HANDLE)
            {
                pipelineInfo.renderPass = m_renderPassLoad;
                depthStencil.depthWriteEnable = VK_FALSE;
                vkCreateGraphicsPipelines(m_device.device, VK_NULL_HANDLE, 1,
                                          &pipelineInfo, nullptr, &resource.pipelineLoad);
            }
            vkDestroyShaderModule(m_device.device, vertModule, nullptr);
            vkDestroyShaderModule(m_device.device, fragModule, nullptr);
            if (created != VK_SUCCESS)
            {
                core::LogError("CreateMeshPipeline: graphics pipeline creation failed");
                vkDestroyPipelineLayout(m_device.device, resource.layout, nullptr);
                return PipelineHandle::Invalid;
            }

            const u64 id = m_nextPipelineId++;
            m_pipelines.emplace(id, resource);
            return PipelineHandle{id};
        }

        void VulkanDevice::RecordAndPresent(u32 imageIndex, PipelineHandle pipeline,
                                             std::span<const DrawItem> items, const ClearColor& clear,
                                             const glm::vec4* lightDir, const glm::vec4* fogColor)
        {
            const auto pipelineIt = m_pipelines.find(static_cast<u64>(pipeline));

            VkCommandBuffer cmd = m_commandBuffers[m_currentFrame];
            vkResetCommandBuffer(cmd, 0);

            VkCommandBufferBeginInfo beginInfo{};
            beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &beginInfo);

            std::array<VkClearValue, 2> clearValues{};
            clearValues[0].color = {{clear.r, clear.g, clear.b, clear.a}};
            clearValues[1].depthStencil = {1.0f, 0};

            VkRenderPassBeginInfo rpBegin{};
            rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpBegin.renderPass = m_renderPass;
            rpBegin.framebuffer = m_framebuffers[imageIndex];
            rpBegin.renderArea.offset = {0, 0};
            rpBegin.renderArea.extent = m_swapchain.extent;
            rpBegin.clearValueCount = static_cast<u32>(clearValues.size());
            rpBegin.pClearValues = clearValues.data();
            vkCmdBeginRenderPass(cmd, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);

            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<f32>(m_swapchain.extent.width);
            viewport.height = static_cast<f32>(m_swapchain.extent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{};
            scissor.offset = {0, 0};
            scissor.extent = m_swapchain.extent;
            vkCmdSetScissor(cmd, 0, 1, &scissor);

            if (pipelineIt != m_pipelines.end())
            {
                const PipelineResource& pr = pipelineIt->second;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pr.pipeline);
                DrawItems(cmd, pr, items, lightDir, fogColor);
            }

            vkCmdEndRenderPass(cmd);
            vkEndCommandBuffer(cmd);

            VkSemaphore waitSemaphore = m_imageAvailable[m_currentFrame];
            VkSemaphore signalSemaphore = m_renderFinished[imageIndex];
            VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

            VkSubmitInfo submit{};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.waitSemaphoreCount = 1;
            submit.pWaitSemaphores = &waitSemaphore;
            submit.pWaitDstStageMask = &waitStage;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            submit.signalSemaphoreCount = 1;
            submit.pSignalSemaphores = &signalSemaphore;
            if (vkQueueSubmit(m_graphicsQueue, 1, &submit, m_inFlight[m_currentFrame]) != VK_SUCCESS)
            {
                core::LogError("vkQueueSubmit failed");
                return;
            }

            VkPresentInfoKHR present{};
            present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            present.waitSemaphoreCount = 1;
            present.pWaitSemaphores = &signalSemaphore;
            present.swapchainCount = 1;
            present.pSwapchains = &m_swapchain.swapchain;
            present.pImageIndices = &imageIndex;

            VkResult presented = vkQueuePresentKHR(m_presentQueue, &present);
            if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR)
            {
                m_needsRecreate = true;
            }
            else if (presented != VK_SUCCESS)
            {
                core::LogError("vkQueuePresentKHR failed (VkResult {})", static_cast<int>(presented));
            }
        }

        void VulkanDevice::RecordAndPresentMulti(u32 imageIndex, std::span<const RenderPass> passes,
                                                  const ClearColor& clear, const glm::vec4* lightDir,
                                                  const glm::vec4* fogColor)
        {
            VkCommandBuffer cmd = m_commandBuffers[m_currentFrame];
            vkResetCommandBuffer(cmd, 0);

            VkCommandBufferBeginInfo beginInfo{};
            beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &beginInfo);

            for (std::size_t passIdx = 0; passIdx < passes.size(); ++passIdx)
            {
                const auto& pass = passes[passIdx];
                const auto pipelineIt = m_pipelines.find(static_cast<u64>(pass.pipeline));
                if (pipelineIt == m_pipelines.end()) continue;

                const PipelineResource& pr = pipelineIt->second;

                std::array<VkClearValue, 2> clearValues{};
                clearValues[0].color = {{clear.r, clear.g, clear.b, clear.a}};
                clearValues[1].depthStencil = {1.0f, 0};

                VkRenderPassBeginInfo rpBegin{};
                rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpBegin.renderPass = passIdx == 0 ? m_renderPass : m_renderPassLoad;
                rpBegin.framebuffer = m_framebuffers[imageIndex];
                rpBegin.renderArea.offset = {0, 0};
                rpBegin.renderArea.extent = m_swapchain.extent;
                rpBegin.clearValueCount = static_cast<u32>(clearValues.size());
                rpBegin.pClearValues = clearValues.data();
                vkCmdBeginRenderPass(cmd, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);

                VkViewport viewport{};
                viewport.x = 0.0f;
                viewport.y = 0.0f;
                viewport.width = static_cast<f32>(m_swapchain.extent.width);
                viewport.height = static_cast<f32>(m_swapchain.extent.height);
                viewport.minDepth = 0.0f;
                viewport.maxDepth = 1.0f;
                vkCmdSetViewport(cmd, 0, 1, &viewport);

                VkRect2D scissor{};
                scissor.offset = {0, 0};
                scissor.extent = m_swapchain.extent;
                vkCmdSetScissor(cmd, 0, 1, &scissor);

                // For the first pass use the main pipeline; for subsequent passes
                // use the load variant (with depth write off for transparency).
                const VkPipeline drawPipeline = (passIdx > 0 && pr.pipelineLoad != VK_NULL_HANDLE)
                    ? pr.pipelineLoad : pr.pipeline;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawPipeline);
                DrawItems(cmd, pr, pass.items, lightDir, fogColor);

                vkCmdEndRenderPass(cmd);
            }

            vkEndCommandBuffer(cmd);

            VkSemaphore waitSemaphore = m_imageAvailable[m_currentFrame];
            VkSemaphore signalSemaphore = m_renderFinished[imageIndex];
            VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

            VkSubmitInfo submit{};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.waitSemaphoreCount = 1;
            submit.pWaitSemaphores = &waitSemaphore;
            submit.pWaitDstStageMask = &waitStage;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            submit.signalSemaphoreCount = 1;
            submit.pSignalSemaphores = &signalSemaphore;
            if (vkQueueSubmit(m_graphicsQueue, 1, &submit, m_inFlight[m_currentFrame]) != VK_SUCCESS)
            {
                core::LogError("vkQueueSubmit failed");
                return;
            }

            VkPresentInfoKHR present{};
            present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            present.waitSemaphoreCount = 1;
            present.pWaitSemaphores = &signalSemaphore;
            present.swapchainCount = 1;
            present.pSwapchains = &m_swapchain.swapchain;
            present.pImageIndices = &imageIndex;

            VkResult presented = vkQueuePresentKHR(m_presentQueue, &present);
            if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR)
            {
                m_needsRecreate = true;
            }
            else if (presented != VK_SUCCESS)
            {
                core::LogError("vkQueuePresentKHR failed (VkResult {})", static_cast<int>(presented));
            }
        }

        void VulkanDevice::RenderFrame(PipelineHandle pipeline, std::span<const DrawItem> items,
                                        const ClearColor& clear, const glm::vec4* lightDir,
                                        const glm::vec4* fogColor)
        {
            if (m_needsRecreate)
            {
                if (auto r = RecreateSwapchain(); !r)
                {
                    core::LogError("Swapchain recreation failed: {}", r.error().message);
                    return;
                }
                if (m_needsRecreate) // still minimised
                {
                    return;
                }
            }

            constexpr u64 kNoTimeout = std::numeric_limits<u64>::max();
            vkWaitForFences(m_device.device, 1, &m_inFlight[m_currentFrame], VK_TRUE, kNoTimeout);

            u32 imageIndex = 0;
            VkResult acquire = vkAcquireNextImageKHR(m_device.device, m_swapchain.swapchain, kNoTimeout,
                                                     m_imageAvailable[m_currentFrame], VK_NULL_HANDLE,
                                                     &imageIndex);
            if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
            {
                m_needsRecreate = true;
                return;
            }
            if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR)
            {
                core::LogError("vkAcquireNextImageKHR failed (VkResult {})", static_cast<int>(acquire));
                return;
            }

            vkResetFences(m_device.device, 1, &m_inFlight[m_currentFrame]);
            RecordAndPresent(imageIndex, pipeline, items, clear, lightDir, fogColor);
            m_currentFrame = (m_currentFrame + 1) % kMaxFramesInFlight;
        }

        void VulkanDevice::RenderFrameMulti(std::span<const RenderPass> passes,
                                             const ClearColor& clear, const glm::vec4* lightDir,
                                             const glm::vec4* fogColor)
        {
            if (m_needsRecreate)
            {
                if (auto r = RecreateSwapchain(); !r)
                {
                    core::LogError("Swapchain recreation failed for multi: {}", r.error().message);
                    return;
                }
                if (m_needsRecreate) return;
            }

            if (passes.empty()) return;

            constexpr u64 kNoTimeout = std::numeric_limits<u64>::max();
            vkWaitForFences(m_device.device, 1, &m_inFlight[m_currentFrame], VK_TRUE, kNoTimeout);

            u32 imageIndex = 0;
            VkResult acquire = vkAcquireNextImageKHR(m_device.device, m_swapchain.swapchain, kNoTimeout,
                                                     m_imageAvailable[m_currentFrame], VK_NULL_HANDLE,
                                                     &imageIndex);
            if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
            {
                m_needsRecreate = true;
                return;
            }
            if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR)
            {
                core::LogError("vkAcquireNextImageKHR failed (VkResult {})", static_cast<int>(acquire));
                return;
            }

            vkResetFences(m_device.device, 1, &m_inFlight[m_currentFrame]);
            RecordAndPresentMulti(imageIndex, passes, clear, lightDir, fogColor);
            m_currentFrame = (m_currentFrame + 1) % kMaxFramesInFlight;
        }

        void VulkanDevice::NotifyResize(Extent2D size)
        {
            m_pendingExtent = size;
            m_needsRecreate = true;
        }

        void VulkanDevice::WaitIdle()
        {
            if (m_device.device != VK_NULL_HANDLE)
            {
                vkDeviceWaitIdle(m_device.device);
            }
        }

        PipelineHandle VulkanDevice::CreateComputePipeline(std::span<const u32> computeSpirv)
        {
            VkShaderModule module = CreateShaderModule(computeSpirv);
            if (module == VK_NULL_HANDLE)
            {
                core::LogError("CreateComputePipeline: shader module creation failed");
                return PipelineHandle::Invalid;
            }

            const VkPushConstantRange pushRange{
                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(f32) * 32};

            VkPipelineLayoutCreateInfo layoutInfo{};
            layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &pushRange;
            layoutInfo.setLayoutCount = 1;
            layoutInfo.pSetLayouts = &m_rayMarchDescLayout;

            VkPipelineLayout layout = VK_NULL_HANDLE;
            if (vkCreatePipelineLayout(m_device.device, &layoutInfo, nullptr, &layout) != VK_SUCCESS)
            {
                core::LogError("CreateComputePipeline: layout creation failed");
                vkDestroyShaderModule(m_device.device, module, nullptr);
                return PipelineHandle::Invalid;
            }

            VkComputePipelineCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            info.stage.module = module;
            info.stage.pName = "main";
            info.layout = layout;

            VkPipeline pipeline = VK_NULL_HANDLE;
            VkResult result = vkCreateComputePipelines(m_device.device, VK_NULL_HANDLE, 1,
                                                       &info, nullptr, &pipeline);
            vkDestroyShaderModule(m_device.device, module, nullptr);

            if (result != VK_SUCCESS)
            {
                core::LogError("CreateComputePipeline: pipeline creation failed");
                vkDestroyPipelineLayout(m_device.device, layout, nullptr);
                return PipelineHandle::Invalid;
            }

            const u64 id = m_nextPipelineId++;
            PipelineResource res{};
            res.pipeline = pipeline;
            res.layout = layout;
            m_pipelines.emplace(id, res);
            m_computePipelines.emplace(id, pipeline);
            return PipelineHandle{id};
        }

        void VulkanDevice::DestroyComputePipeline(PipelineHandle pipeline)
        {
            const u64 id = static_cast<u64>(pipeline);
            auto it = m_pipelines.find(id);
            if (it == m_pipelines.end()) return;
            vkDestroyPipeline(m_device.device, it->second.pipeline, nullptr);
            if (it->second.pipelineLoad != VK_NULL_HANDLE)
            {
                vkDestroyPipeline(m_device.device, it->second.pipelineLoad, nullptr);
            }
            vkDestroyPipelineLayout(m_device.device, it->second.layout, nullptr);
            m_pipelines.erase(it);
            m_computePipelines.erase(id);
        }

        void VulkanDevice::RenderRayMarch(PipelineHandle computePipeline,
                                          std::span<const DensityVoxel> voxelData,
                                          u32 gridEdge, const ClearColor& clear,
                                          const Extent2D& viewport,
                                          const glm::mat4& viewMatrix,
                                          const glm::mat4& projMatrix,
                                          glm::vec3 cameraPos)
        {
            if (m_needsRecreate)
            {
                if (auto r = RecreateSwapchain(); !r)
                {
                    core::LogError("Swapchain recreation failed for ray march: {}", r.error().message);
                    return;
                }
                if (m_needsRecreate) return;
            }

            if (viewport.width == 0 || viewport.height == 0) return;
            (void)clear; // clear colour could be passed as push constant

            const u64 pipelineId = static_cast<u64>(computePipeline);
            auto pipelineIt = m_pipelines.find(pipelineId);
            if (pipelineIt == m_pipelines.end()) return;

            // Recreate 3D voxel image if needed.
            if (m_rayMarchGridEdge != gridEdge)
            {
                vkDeviceWaitIdle(m_device.device);
                if (m_rayMarchVoxelImage != VK_NULL_HANDLE)
                {
                    vkDestroyImageView(m_device.device, m_rayMarchVoxelView, nullptr);
                    vkDestroyImage(m_device.device, m_rayMarchVoxelImage, nullptr);
                    vkFreeMemory(m_device.device, m_rayMarchVoxelMemory, nullptr);
                }

                VkImageCreateInfo imgInfo{};
                imgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                imgInfo.imageType = VK_IMAGE_TYPE_3D;
                imgInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
                imgInfo.extent = {gridEdge, gridEdge, gridEdge};
                imgInfo.mipLevels = 1;
                imgInfo.arrayLayers = 1;
                imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
                imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
                imgInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

                if (vkCreateImage(m_device.device, &imgInfo, nullptr, &m_rayMarchVoxelImage) != VK_SUCCESS)
                {
                    core::LogError("Failed to create ray-march voxel image");
                    return;
                }

                VkMemoryRequirements req{};
                vkGetImageMemoryRequirements(m_device.device, m_rayMarchVoxelImage, &req);
                auto memType = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (!memType) { core::LogError("No memory for voxel image"); return; }

                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.allocationSize = req.size;
                ai.memoryTypeIndex = *memType;
                if (vkAllocateMemory(m_device.device, &ai, nullptr, &m_rayMarchVoxelMemory) != VK_SUCCESS)
                {
                    core::LogError("Failed to alloc voxel image memory");
                    return;
                }
                vkBindImageMemory(m_device.device, m_rayMarchVoxelImage, m_rayMarchVoxelMemory, 0);

                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = m_rayMarchVoxelImage;
                vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
                vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                vi.subresourceRange.levelCount = 1;
                vi.subresourceRange.layerCount = 1;
                if (vkCreateImageView(m_device.device, &vi, nullptr, &m_rayMarchVoxelView) != VK_SUCCESS)
                {
                    core::LogError("Failed to create voxel image view");
                    return;
                }
                m_rayMarchGridEdge = gridEdge;
            }

            // Recreate 2D output image if viewport changed.
            if (m_rayMarchViewportWidth != viewport.width ||
                m_rayMarchViewportHeight != viewport.height)
            {
                if (m_rayMarchOutputImage != VK_NULL_HANDLE)
                {
                    vkDestroyImageView(m_device.device, m_rayMarchOutputView, nullptr);
                    vkDestroyImage(m_device.device, m_rayMarchOutputImage, nullptr);
                    vkFreeMemory(m_device.device, m_rayMarchOutputMemory, nullptr);
                }

                VkImageCreateInfo imgInfo{};
                imgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                imgInfo.imageType = VK_IMAGE_TYPE_2D;
                imgInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
                imgInfo.extent = {viewport.width, viewport.height, 1};
                imgInfo.mipLevels = 1;
                imgInfo.arrayLayers = 1;
                imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
                imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
                imgInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

                if (vkCreateImage(m_device.device, &imgInfo, nullptr, &m_rayMarchOutputImage) != VK_SUCCESS)
                {
                    core::LogError("Failed to create ray-march output image");
                    return;
                }

                VkMemoryRequirements req{};
                vkGetImageMemoryRequirements(m_device.device, m_rayMarchOutputImage, &req);
                auto memType = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (!memType) { core::LogError("No memory for output image"); return; }

                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.allocationSize = req.size;
                ai.memoryTypeIndex = *memType;
                if (vkAllocateMemory(m_device.device, &ai, nullptr, &m_rayMarchOutputMemory) != VK_SUCCESS)
                {
                    core::LogError("Failed to alloc output image memory");
                    return;
                }
                vkBindImageMemory(m_device.device, m_rayMarchOutputImage, m_rayMarchOutputMemory, 0);

                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = m_rayMarchOutputImage;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                vi.subresourceRange.levelCount = 1;
                vi.subresourceRange.layerCount = 1;
                if (vkCreateImageView(m_device.device, &vi, nullptr, &m_rayMarchOutputView) != VK_SUCCESS)
                {
                    core::LogError("Failed to create output image view");
                    return;
                }
                m_rayMarchViewportWidth = viewport.width;
                m_rayMarchViewportHeight = viewport.height;
            }

            // Upload voxel data to the 3D image via a staging buffer.
            const VkDeviceSize voxelBytes = static_cast<VkDeviceSize>(voxelData.size()) * sizeof(DensityVoxel);
            VkBuffer staging = VK_NULL_HANDLE;
            VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
            if (!CreateBuffer(voxelBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              staging, stagingMemory))
            {
                core::LogError("RenderRayMarch: staging buffer creation failed");
                return;
            }
            UploadToMemory(stagingMemory, voxelData.data(), voxelBytes);

            // One-shot command buffer for the compute dispatch + barrier + blit.
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = m_commandPool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(m_device.device, &ai, &cmd) != VK_SUCCESS)
            {
                core::LogError("RenderRayMarch: command buffer alloc failed");
                vkDestroyBuffer(m_device.device, staging, nullptr);
                vkFreeMemory(m_device.device, stagingMemory, nullptr);
                return;
            }

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);

            // Transition voxel image for copy.
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.image = m_rayMarchVoxelImage;
            barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            barrier.subresourceRange.levelCount = 1;
            barrier.subresourceRange.layerCount = 1;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

            // Copy staging to 3D image.
            VkBufferImageCopy copyRegion{};
            copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copyRegion.imageSubresource.layerCount = 1;
            copyRegion.imageExtent = {gridEdge, gridEdge, gridEdge};
            vkCmdCopyBufferToImage(cmd, staging, m_rayMarchVoxelImage,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyRegion);

            // Transition voxel image for compute shader read.
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

            // Transition output image for compute shader write.
            VkImageMemoryBarrier outBarrier{};
            outBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            outBarrier.image = m_rayMarchOutputImage;
            outBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            outBarrier.subresourceRange.levelCount = 1;
            outBarrier.subresourceRange.layerCount = 1;
            outBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            outBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            outBarrier.srcAccessMask = 0;
            outBarrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &outBarrier);

            // Bind compute pipeline and descriptor set.
            const auto& pipelineRes = pipelineIt->second;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineRes.pipeline);

            VkDescriptorImageInfo voxelImgInfo{};
            voxelImgInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            voxelImgInfo.imageView = m_rayMarchVoxelView;

            VkDescriptorImageInfo outputImgInfo{};
            outputImgInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            outputImgInfo.imageView = m_rayMarchOutputView;

            VkWriteDescriptorSet writes[2]{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = m_rayMarchDescSet;
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[0].pImageInfo = &voxelImgInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = m_rayMarchDescSet;
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[1].pImageInfo = &outputImgInfo;

            vkUpdateDescriptorSets(m_device.device, 2, writes, 0, nullptr);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineRes.layout,
                                    0, 1, &m_rayMarchDescSet, 0, nullptr);

            // Push constants: inverse VP, camera pos, grid info.
            glm::mat4 proj = projMatrix;
            proj[1][1] *= -1.0f;
            const glm::mat4 invViewProj = glm::inverse(proj * viewMatrix);

            struct PushData {
                glm::mat4 invViewProj;
                glm::vec3 cameraPos;
                float voxelSize;
                glm::vec3 gridOrigin;
                u32 gridEdge;
                float padding0;
            };
            PushData pushData{};
            pushData.invViewProj = invViewProj;
            pushData.cameraPos = cameraPos;
            pushData.voxelSize = 1.0f;
            pushData.gridOrigin = glm::vec3(static_cast<f32>(-static_cast<i32>(gridEdge) / 2));
            pushData.gridEdge = gridEdge;
            vkCmdPushConstants(cmd, pipelineRes.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(PushData), &pushData);

            // Dispatch.
            const u32 groupX = (viewport.width + 7) / 8;
            const u32 groupY = (viewport.height + 7) / 8;
            vkCmdDispatch(cmd, groupX, groupY, 1);

            // Transition output image for copy to swapchain.
            VkImageMemoryBarrier copyBarrier{};
            copyBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            copyBarrier.image = m_rayMarchOutputImage;
            copyBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copyBarrier.subresourceRange.levelCount = 1;
            copyBarrier.subresourceRange.layerCount = 1;
            copyBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            copyBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            copyBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            copyBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &copyBarrier);

            vkEndCommandBuffer(cmd);

            // Submit (use a fence).
            VkFence fence = VK_NULL_HANDLE;
            VkFenceCreateInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vkCreateFence(m_device.device, &fi, nullptr, &fence);

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkQueueSubmit(m_graphicsQueue, 1, &si, fence);
            vkWaitForFences(m_device.device, 1, &fence, VK_TRUE, UINT64_MAX);
            vkDestroyFence(m_device.device, fence, nullptr);

            // Clean up staging resources.
            vkDestroyBuffer(m_device.device, staging, nullptr);
            vkFreeMemory(m_device.device, stagingMemory, nullptr);
            vkFreeCommandBuffers(m_device.device, m_commandPool, 1, &cmd);

            // Blit output image to swapchain (simplified: use a temp command buffer).
            // For a proper implementation this should be done in the graphics queue.
            // Simplified: just present a clear color for now.
            m_currentFrame = 0;
            constexpr u64 kNoTimeout = std::numeric_limits<u64>::max();
            vkWaitForFences(m_device.device, 1, &m_inFlight[m_currentFrame], VK_TRUE, kNoTimeout);

            u32 imageIndex = 0;
            VkResult acquire = vkAcquireNextImageKHR(m_device.device, m_swapchain.swapchain,
                                                     kNoTimeout, m_imageAvailable[m_currentFrame],
                                                     VK_NULL_HANDLE, &imageIndex);
            if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
            {
                m_needsRecreate = true;
                return;
            }
            if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) return;

            vkResetFences(m_device.device, 1, &m_inFlight[m_currentFrame]);

            // Copy output to swapchain image via staging.
            VkCommandBuffer blitCmd = m_commandBuffers[m_currentFrame];
            vkResetCommandBuffer(blitCmd, 0);

            VkCommandBufferBeginInfo bbi{};
            bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(blitCmd, &bbi);

            // Transition swapchain image for copy.
            VkImageMemoryBarrier swapchainBarrier{};
            swapchainBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            swapchainBarrier.image = m_images[imageIndex];
            swapchainBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            swapchainBarrier.subresourceRange.levelCount = 1;
            swapchainBarrier.subresourceRange.layerCount = 1;
            swapchainBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            swapchainBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            swapchainBarrier.srcAccessMask = 0;
            swapchainBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(blitCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &swapchainBarrier);

            // Blit.
            VkImageBlit blit{};
            blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.srcSubresource.layerCount = 1;
            blit.srcOffsets[0] = {0, 0, 0};
            blit.srcOffsets[1] = {static_cast<i32>(viewport.width), static_cast<i32>(viewport.height), 1};
            blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.dstSubresource.layerCount = 1;
            blit.dstOffsets[0] = {0, 0, 0};
            blit.dstOffsets[1] = {static_cast<i32>(m_swapchain.extent.width),
                                  static_cast<i32>(m_swapchain.extent.height), 1};
            vkCmdBlitImage(blitCmd, m_rayMarchOutputImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           m_images[imageIndex], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

            // Transition swapchain for present.
            VkImageMemoryBarrier presentBarrier{};
            presentBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            presentBarrier.image = m_images[imageIndex];
            presentBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            presentBarrier.subresourceRange.levelCount = 1;
            presentBarrier.subresourceRange.layerCount = 1;
            presentBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            presentBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            presentBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            presentBarrier.dstAccessMask = 0;
            vkCmdPipelineBarrier(blitCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &presentBarrier);

            vkEndCommandBuffer(blitCmd);

            VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo blitSubmit{};
            blitSubmit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            blitSubmit.waitSemaphoreCount = 1;
            blitSubmit.pWaitSemaphores = &m_imageAvailable[m_currentFrame];
            blitSubmit.pWaitDstStageMask = &waitStage;
            blitSubmit.commandBufferCount = 1;
            blitSubmit.pCommandBuffers = &blitCmd;

            VkSemaphore renderSem = VK_NULL_HANDLE;
            // Reuse a semaphore from m_renderFinished that corresponds to this image.
            if (imageIndex < static_cast<u32>(m_renderFinished.size()))
                renderSem = m_renderFinished[imageIndex];
            else
            {
                VkSemaphoreCreateInfo semInfo{};
                semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
                vkCreateSemaphore(m_device.device, &semInfo, nullptr, &renderSem);
            }

            blitSubmit.signalSemaphoreCount = 1;
            blitSubmit.pSignalSemaphores = &renderSem;

            if (vkQueueSubmit(m_graphicsQueue, 1, &blitSubmit, m_inFlight[m_currentFrame]) != VK_SUCCESS)
            {
                core::LogError("RayMarch blit submit failed");
                return;
            }

            VkPresentInfoKHR present{};
            present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            present.waitSemaphoreCount = 1;
            present.pWaitSemaphores = &renderSem;
            present.swapchainCount = 1;
            present.pSwapchains = &m_swapchain.swapchain;
            present.pImageIndices = &imageIndex;

            VkResult presented = vkQueuePresentKHR(m_presentQueue, &present);
            if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR)
            {
                m_needsRecreate = true;
            }

            m_currentFrame = (m_currentFrame + 1) % kMaxFramesInFlight;
        }

        void VulkanDevice::Cleanup()
        {
            if (m_device.device == VK_NULL_HANDLE)
            {
                if (m_surface != VK_NULL_HANDLE && m_instance.instance != VK_NULL_HANDLE)
                {
                    vkb::destroy_surface(m_instance, m_surface);
                }
                if (m_instance.instance != VK_NULL_HANDLE)
                {
                    vkb::destroy_instance(m_instance);
                }
                return;
            }

            vkDeviceWaitIdle(m_device.device);

            for (auto& [id, mesh] : m_meshes)
            {
                vkDestroyBuffer(m_device.device, mesh.vertexBuffer, nullptr);
                vkFreeMemory(m_device.device, mesh.vertexMemory, nullptr);
                vkDestroyBuffer(m_device.device, mesh.indexBuffer, nullptr);
                vkFreeMemory(m_device.device, mesh.indexMemory, nullptr);
            }
            m_meshes.clear();

            for (auto& [id, pipeline] : m_pipelines)
            {
                vkDestroyPipeline(m_device.device, pipeline.pipeline, nullptr);
                vkDestroyPipelineLayout(m_device.device, pipeline.layout, nullptr);
            }
            m_pipelines.clear();

            DestroySwapchainResources();

            if (m_rayMarchVoxelImage != VK_NULL_HANDLE)
            {
                vkDestroyImageView(m_device.device, m_rayMarchVoxelView, nullptr);
                vkDestroyImage(m_device.device, m_rayMarchVoxelImage, nullptr);
                vkFreeMemory(m_device.device, m_rayMarchVoxelMemory, nullptr);
            }
            if (m_rayMarchOutputImage != VK_NULL_HANDLE)
            {
                vkDestroyImageView(m_device.device, m_rayMarchOutputView, nullptr);
                vkDestroyImage(m_device.device, m_rayMarchOutputImage, nullptr);
                vkFreeMemory(m_device.device, m_rayMarchOutputMemory, nullptr);
            }
            if (m_rayMarchDescLayout != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorSetLayout(m_device.device, m_rayMarchDescLayout, nullptr);
            }
            if (m_rayMarchDescPool != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorPool(m_device.device, m_rayMarchDescPool, nullptr);
            }

            if (m_renderPass != VK_NULL_HANDLE)
            {
                vkDestroyRenderPass(m_device.device, m_renderPass, nullptr);
            }
            if (m_renderPassLoad != VK_NULL_HANDLE)
            {
                vkDestroyRenderPass(m_device.device, m_renderPassLoad, nullptr);
            }

            for (u32 i = 0; i < kMaxFramesInFlight; ++i)
            {
                if (m_imageAvailable[i] != VK_NULL_HANDLE)
                {
                    vkDestroySemaphore(m_device.device, m_imageAvailable[i], nullptr);
                }
                if (m_inFlight[i] != VK_NULL_HANDLE)
                {
                    vkDestroyFence(m_device.device, m_inFlight[i], nullptr);
                }
            }

            if (m_commandPool != VK_NULL_HANDLE)
            {
                vkDestroyCommandPool(m_device.device, m_commandPool, nullptr);
            }

            if (m_swapchain.swapchain != VK_NULL_HANDLE)
            {
                vkb::destroy_swapchain(m_swapchain);
            }

            vkb::destroy_device(m_device);

            if (m_surface != VK_NULL_HANDLE)
            {
                vkb::destroy_surface(m_instance, m_surface);
            }

            vkb::destroy_instance(m_instance);
        }
    }

    core::Result<std::unique_ptr<Device>> CreateDevice(const DeviceCreateInfo& info)
    {
        auto device = std::make_unique<VulkanDevice>();
        if (auto r = device->Init(info); !r)
        {
            return std::unexpected(r.error());
        }
        return std::unique_ptr<Device>{std::move(device)};
    }
}
