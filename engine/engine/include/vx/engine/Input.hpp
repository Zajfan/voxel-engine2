#pragma once

#include <array>

#include "vx/core/Types.hpp"

namespace vx::engine
{
    // Keyboard input state. Tracks which keys are held down this frame.
    // Designed to be updated once per frame from the windowing system's
    // key callback (GLFW etc.).
    struct Input
    {
        static constexpr u32 kKeyCount = 512;

        // Call this from the window's key callback.
        void OnKey(i32 key, bool pressed)
        {
            if (key >= 0 && key < static_cast<i32>(kKeyCount))
            {
                m_keys[static_cast<std::size_t>(key)] = pressed;
            }
        }

        // Returns true while the key is held down.
        [[nodiscard]] bool KeyHeld(i32 key) const
        {
            if (key >= 0 && key < static_cast<i32>(kKeyCount))
            {
                return m_keys[static_cast<std::size_t>(key)];
            }
            return false;
        }

        // Returns true only on the frame the key was first pressed.
        [[nodiscard]] bool KeyPressed(i32 key) const
        {
            if (key >= 0 && key < static_cast<i32>(kKeyCount))
            {
                return m_keys[static_cast<std::size_t>(key)] &&
                       !m_prevKeys[static_cast<std::size_t>(key)];
            }
            return false;
        }

        // Call at the end of each frame to save current state for next frame.
        void EndFrame()
        {
            m_prevKeys = m_keys;
        }

    private:
        std::array<bool, kKeyCount> m_keys{};
        std::array<bool, kKeyCount> m_prevKeys{};
    };
}
