#include <doctest/doctest.h>

#include <glm/glm.hpp>

#include "vx/render/Camera.hpp"
#include "vx/render/Culling.hpp"
#include "vx/volume/Coord.hpp"

using vx::render::Aabb;
using vx::render::BrickAabb;
using vx::render::Camera;
using vx::render::Frustum;
using vx::render::SelectLod;
using vx::volume::Coord;

TEST_CASE("BrickAabb spans the brick edge in world units")
{
    const Aabb box = BrickAabb(Coord{0, 0, 0}, 2.0f, 16);
    CHECK(box.min.x == doctest::Approx(0.0f));
    CHECK(box.max.x == doctest::Approx(32.0f)); // 16 voxels * 2.0 units

    const Aabb shifted = BrickAabb(Coord{-16, 0, 0}, 1.0f, 16);
    CHECK(shifted.min.x == doctest::Approx(-16.0f));
    CHECK(shifted.max.x == doctest::Approx(0.0f));
}

TEST_CASE("SelectLod steps up one level per distance doubling")
{
    CHECK(SelectLod(10.0f, 50.0f, 3) == 0);
    CHECK(SelectLod(50.0f, 50.0f, 3) == 0);
    CHECK(SelectLod(100.0f, 50.0f, 3) == 1); // log2(2) == 1
    CHECK(SelectLod(220.0f, 50.0f, 3) == 2); // log2(4.4) -> 2
    CHECK(SelectLod(1.0e6f, 50.0f, 3) == 3); // clamped to maxLod
}

TEST_CASE("Frustum keeps what is in view and culls what is not")
{
    Camera camera;
    camera.position = glm::vec3(0.0f, 0.0f, 5.0f);
    camera.target = glm::vec3(0.0f, 0.0f, 0.0f);
    camera.aspect = 1.0f;
    camera.fovYRadians = glm::radians(60.0f);
    camera.nearPlane = 0.1f;
    camera.farPlane = 100.0f;

    const Frustum frustum = Frustum::FromViewProjection(camera.ViewProjectionMatrix());

    const Aabb inView{glm::vec3(-1.0f), glm::vec3(1.0f)};                  // at origin, ahead
    const Aabb behind{glm::vec3(-1.0f, -1.0f, 49.0f), glm::vec3(1.0f, 1.0f, 51.0f)}; // behind camera
    const Aabb offSide{glm::vec3(990.0f, -1.0f, -1.0f), glm::vec3(1010.0f, 1.0f, 1.0f)};

    CHECK(frustum.Intersects(inView));
    CHECK_FALSE(frustum.Intersects(behind));
    CHECK_FALSE(frustum.Intersects(offSide));
}
