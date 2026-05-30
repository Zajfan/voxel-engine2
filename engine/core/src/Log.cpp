#include "vx/core/Log.hpp"

#include <print>
#include <string_view>

namespace vx::core
{
    namespace
    {
        constexpr std::string_view LevelLabel(LogLevel level)
        {
            switch (level)
            {
            case LogLevel::Trace:
                return "TRACE";
            case LogLevel::Info:
                return "INFO ";
            case LogLevel::Warn:
                return "WARN ";
            case LogLevel::Error:
                return "ERROR";
            }
            return "?????";
        }
    }

    void LogMessage(LogLevel level, std::string_view message)
    {
        std::println("[{}] {}", LevelLabel(level), message);
    }
}
