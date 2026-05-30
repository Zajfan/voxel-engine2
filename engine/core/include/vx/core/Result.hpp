#pragma once

#include <expected>
#include <string>
#include <utility>

namespace vx::core
{
    // Engine-wide error payload. Intentionally minimal for Phase 0; richer
    // diagnostics (codes, source location) can be layered in later without
    // touching call sites that only read .message.
    struct Error
    {
        std::string message;
    };

    // The canonical fallible-return type. Use Result<void> for operations that
    // either succeed or fail without producing a value.
    template <typename T>
    using Result = std::expected<T, Error>;

    inline std::unexpected<Error> MakeError(std::string message)
    {
        return std::unexpected(Error{std::move(message)});
    }
}
