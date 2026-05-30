#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vx/core/Result.hpp"

TEST_CASE("Result carries a success value")
{
    vx::core::Result<int> ok = 42;
    REQUIRE(ok.has_value());
    CHECK(*ok == 42);
}

TEST_CASE("Result carries an error")
{
    vx::core::Result<int> err = vx::core::MakeError("boom");
    REQUIRE_FALSE(err.has_value());
    CHECK(err.error().message == "boom");
}

TEST_CASE("Result<void> distinguishes success from failure")
{
    vx::core::Result<void> ok{};
    CHECK(ok.has_value());

    vx::core::Result<void> bad = vx::core::MakeError("nope");
    REQUIRE_FALSE(bad.has_value());
    CHECK(bad.error().message == "nope");
}
