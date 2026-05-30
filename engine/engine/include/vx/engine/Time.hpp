#pragma once

#include "vx/core/Types.hpp"

namespace vx::engine
{
    // Frame timing information. Updated once per frame.
    struct Time
    {
        f32 deltaTime = 0.0f;   // Seconds since the last frame.
        f32 totalTime = 0.0f;   // Seconds since the engine started.
        f32 timeScale = 1.0f;   // Multiplier applied to deltaTime.

        [[nodiscard]] f32 ScaledDelta() const
        {
            return deltaTime * timeScale;
        }
    };
}
