#pragma once

#include <cstring>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "vx/core/Types.hpp"
#include "vx/rhi/Types.hpp"

namespace vx::render
{
    // A simple look-at perspective camera. It produces an rhi::Mat4 view-
    // projection ready for the GPU: glm is configured for Vulkan's [0,1] depth
    // range (GLM_FORCE_DEPTH_ZERO_TO_ONE), and the projection's Y is flipped to
    // match Vulkan's clip-space orientation.
    struct Camera
    {
        glm::vec3 position{0.0f, 0.0f, 5.0f};
        glm::vec3 target{0.0f, 0.0f, 0.0f};
        glm::vec3 up{0.0f, 1.0f, 0.0f};
        f32 fovYRadians = glm::radians(60.0f);
        f32 aspect = 16.0f / 9.0f;
        f32 nearPlane = 0.1f;
        f32 farPlane = 1000.0f;

        [[nodiscard]] glm::mat4 ViewProjectionMatrix() const
        {
            glm::mat4 view = glm::lookAt(position, target, up);
            glm::mat4 proj = glm::perspective(fovYRadians, aspect, nearPlane, farPlane);
            proj[1][1] *= -1.0f; // flip Y for Vulkan
            return proj * view;
        }

        [[nodiscard]] rhi::Mat4 ViewProjection() const
        {
            const glm::mat4 vp = ViewProjectionMatrix();
            rhi::Mat4 out{};
            std::memcpy(out.m, &vp[0][0], sizeof(out.m));
            return out;
        }
    };

    [[nodiscard]] inline rhi::Mat4 ToRhi(const glm::mat4& matrix)
    {
        rhi::Mat4 out{};
        std::memcpy(out.m, &matrix[0][0], sizeof(out.m));
        return out;
    }
}
