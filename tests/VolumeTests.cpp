#include <doctest/doctest.h>

#include <sstream>

#include "vx/volume/Brick.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Edits.hpp"
#include "vx/volume/Raycast.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

using vx::u16;
using vx::u64;
using vx::volume::Bounds3i;
using vx::volume::Brick;
using vx::volume::Coord;
using vx::volume::MaterialVoxel;
using vx::volume::VolumeConfig;
using vx::volume::VoxelTree;

namespace
{
    constexpr MaterialVoxel Mat(u16 material)
    {
        return MaterialVoxel{material};
    }
}

TEST_CASE("Brick stores and reads voxels")
{
    Brick<MaterialVoxel> brick;
    CHECK(brick.IsEmpty());

    brick.Set(1, 2, 3, Mat(7));
    CHECK(brick.Get(1, 2, 3).material == 7);
    CHECK_FALSE(brick.IsEmpty());

    CHECK(Brick<MaterialVoxel>::LocalIndex(1, 2, 3) == 1 + 2 * 16 + 3 * 256);

#if VX_VOLUME_HAS_MDSPAN
    // Where the toolchain ships <mdspan>, the view addresses the same element.
    auto view = brick.AsView();
    CHECK(view(1, 2, 3).material == 7);
#endif
}

TEST_CASE("Brick uniform and fill")
{
    Brick<MaterialVoxel> brick;
    brick.Fill(Mat(4));

    MaterialVoxel shared{};
    CHECK(brick.IsUniform(shared));
    CHECK(shared.material == 4);
    CHECK_FALSE(brick.IsEmpty());
}

TEST_CASE("Bounds3i is half-open")
{
    Bounds3i box{Coord{0, 0, 0}, Coord{2, 2, 2}};
    CHECK(box.Contains(Coord{0, 0, 0}));
    CHECK(box.Contains(Coord{1, 1, 1}));
    CHECK_FALSE(box.Contains(Coord{2, 0, 0}));
    CHECK(box.VoxelCount() == 8);
}

TEST_CASE("VoxelTree starts empty")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    CHECK(tree.AllocatedBrickCount() == 0);
    CHECK(tree.Get(Coord{0, 0, 0}).material == 0);
}

TEST_CASE("VoxelTree set/get round-trips, including negative coordinates")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4}); // world [-128, 128)
    tree.Set(Coord{0, 0, 0}, Mat(1));
    tree.Set(Coord{-5, 3, -9}, Mat(2));
    tree.Set(Coord{17, 0, 0}, Mat(3));

    CHECK(tree.Get(Coord{0, 0, 0}).material == 1);
    CHECK(tree.Get(Coord{-5, 3, -9}).material == 2);
    CHECK(tree.Get(Coord{17, 0, 0}).material == 3);
    CHECK(tree.Get(Coord{1, 1, 1}).material == 0); // untouched neighbour
}

TEST_CASE("VoxelTree allocates bricks sparsely")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    // Two voxels in the same 16^3 brick -> a single allocation.
    tree.Set(Coord{0, 0, 0}, Mat(1));
    tree.Set(Coord{1, 2, 3}, Mat(1));
    CHECK(tree.AllocatedBrickCount() == 1);

    // A voxel in a neighbouring brick -> a second allocation.
    tree.Set(Coord{16, 0, 0}, Mat(1));
    CHECK(tree.AllocatedBrickCount() == 2);
}

TEST_CASE("VoxelTree ignores out-of-bounds and never allocates for empty")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4}); // world [-128, 128)
    CHECK(tree.Contains(Coord{-128, 0, 0}));
    CHECK_FALSE(tree.Contains(Coord{128, 0, 0}));

    tree.Set(Coord{1000, 0, 0}, Mat(1)); // out of bounds -> ignored
    CHECK(tree.AllocatedBrickCount() == 0);

    tree.Set(Coord{0, 0, 0}, Mat(0)); // empty into void -> no allocation
    CHECK(tree.AllocatedBrickCount() == 0);
}

TEST_CASE("VoxelTree prune drops emptied bricks")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{0, 0, 0}, Mat(5));
    CHECK(tree.AllocatedBrickCount() == 1);

    tree.Set(Coord{0, 0, 0}, Mat(0)); // clear; brick is now uniformly empty
    CHECK(tree.AllocatedBrickCount() == 1);

    tree.Prune();
    CHECK(tree.AllocatedBrickCount() == 0);
}

TEST_CASE("FillBox fills exactly the half-open range")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    vx::volume::FillBox(tree, Bounds3i{Coord{0, 0, 0}, Coord{4, 4, 4}}, Mat(9));

    int solid = 0;
    for (int z = 0; z < 4; ++z)
    {
        for (int y = 0; y < 4; ++y)
        {
            for (int x = 0; x < 4; ++x)
            {
                if (tree.Get(Coord{x, y, z}).material == 9)
                {
                    ++solid;
                }
            }
        }
    }
    CHECK(solid == 64);
    CHECK(tree.Get(Coord{4, 0, 0}).material == 0); // max is exclusive
}

TEST_CASE("FillSphere fills voxels within the radius")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 5});
    vx::volume::FillSphere(tree, Coord{0, 0, 0}, 5, Mat(2));

    CHECK(tree.Get(Coord{0, 0, 0}).material == 2);
    CHECK(tree.Get(Coord{5, 0, 0}).material == 2); // 5^2 <= 5^2, on the surface
    CHECK(tree.Get(Coord{6, 0, 0}).material == 0); // just outside
}

TEST_CASE("VoxelTree serialization round-trips")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4, .voxelSize = 0.25f});
    tree.Set(Coord{0, 0, 0}, Mat(1));
    tree.Set(Coord{-20, 5, 30}, Mat(42));
    tree.Set(Coord{16, 16, 16}, Mat(7));
    const u64 originalBricks = tree.AllocatedBrickCount();

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    auto written = tree.Serialize(stream);
    REQUIRE(written.has_value());

    auto restored = VoxelTree<MaterialVoxel>::Deserialize(stream);
    REQUIRE(restored.has_value());
    CHECK(restored->AllocatedBrickCount() == originalBricks);
    CHECK(restored->depth() == 4);
    CHECK(restored->voxelSize() == doctest::Approx(0.25f));
    CHECK(restored->Get(Coord{0, 0, 0}).material == 1);
    CHECK(restored->Get(Coord{-20, 5, 30}).material == 42);
    CHECK(restored->Get(Coord{16, 16, 16}).material == 7);
}

TEST_CASE("Deserialize rejects non-voxel data")
{
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    stream << "not a voxel file at all";
    auto restored = VoxelTree<MaterialVoxel>::Deserialize(stream);
    CHECK_FALSE(restored.has_value());
}

TEST_CASE("Raycast hits a single voxel")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{0, 0, 0}, Mat(5));

    auto hit = vx::volume::Raycast(tree, glm::vec3(-10.0f, 0.0f, 0.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    REQUIRE(hit.has_value());
    CHECK(hit->voxel.x == 0);
    CHECK(hit->voxel.y == 0);
    CHECK(hit->voxel.z == 0);
    CHECK(hit->material == 5);
}

TEST_CASE("Raycast misses empty space")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{10, 0, 0}, Mat(5));

    // Ray fired in opposite direction should miss.
    auto hit = vx::volume::Raycast(tree, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(-1.0f, 0.0f, 0.0f));
    CHECK_FALSE(hit.has_value());
}

TEST_CASE("Raycast hits at an angle")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{3, 5, 7}, Mat(9));

    auto hit = vx::volume::Raycast(tree, glm::vec3(0.0f, 0.0f, 0.0f),
                                   glm::normalize(glm::vec3(3.0f, 5.0f, 7.0f)));
    REQUIRE(hit.has_value());
    CHECK(hit->voxel.x == 3);
    CHECK(hit->voxel.y == 5);
    CHECK(hit->voxel.z == 7);
}

TEST_CASE("Raycast previous voxel is correct")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{5, 0, 0}, Mat(3));

    // Fire from +x toward origin: hits at (5,0,0), previous should be (4,0,0).
    auto hit = vx::volume::Raycast(tree, glm::vec3(10.0f, 0.0f, 0.0f), glm::vec3(-1.0f, 0.0f, 0.0f));
    REQUIRE(hit.has_value());
    CHECK(hit->previous.x == 6);
}
