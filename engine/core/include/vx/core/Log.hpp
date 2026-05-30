#pragma once

#include <format>
#include <string_view>
#include <utility>

namespace vx::core
{
    enum class LogLevel
    {
        Trace,
        Info,
        Warn,
        Error
    };

    // Single sink for formatted messages; implemented in Log.cpp so the format
    // backend can change without recompiling callers.
    void LogMessage(LogLevel level, std::string_view message);

    template <typename... Args>
    void Log(LogLevel level, std::format_string<Args...> fmt, Args&&... args)
    {
        LogMessage(level, std::format(fmt, std::forward<Args>(args)...));
    }

    template <typename... Args>
    void LogTrace(std::format_string<Args...> fmt, Args&&... args)
    {
        Log(LogLevel::Trace, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void LogInfo(std::format_string<Args...> fmt, Args&&... args)
    {
        Log(LogLevel::Info, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void LogWarn(std::format_string<Args...> fmt, Args&&... args)
    {
        Log(LogLevel::Warn, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void LogError(std::format_string<Args...> fmt, Args&&... args)
    {
        Log(LogLevel::Error, fmt, std::forward<Args>(args)...);
    }
}
