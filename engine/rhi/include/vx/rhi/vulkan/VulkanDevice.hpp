#pragma once

#include <functional>
#include <memory>
#include <span>

#include <vulkan/vulkan.h>

#include "vx/core/Result.hpp"
#include "vx/rhi/Device.hpp"

namespace vx::rhi::vulkan
{
    struct DeviceCreateInfo
    {
        const char* applicationName = "VoxelEngine";
        bool enableValidation = true;

        // Instance extensions the windowing system requires (e.g. the list from
        // glfwGetRequiredInstanceExtensions). Must stay valid for the duration
        // of the CreateDevice call only.
        std::span<const char* const> instanceExtensions;

        // Creates a presentable surface for the given instance. Supplied by the
        // window owner so this layer never depends on a specific windowing
        // library. Should return VK_SUCCESS on success.
        std::function<VkResult(VkInstance, VkSurfaceKHR*)> createSurface;

        // Current framebuffer size in pixels.
        Extent2D framebufferSize;
    };

    core::Result<std::unique_ptr<Device>> CreateDevice(const DeviceCreateInfo& info);
}
