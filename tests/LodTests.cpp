#include <doctest/doctest.h>

#include "vx/volume/Coord.hpp"
#include "vx/volume/Edits.hpp"
#include "vx/volume/Lod.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

using vx::volume::Bounds3i;
using vx::volume::BuildLodPyramid;
using vx::volume::Coord;
using vx::volume::DownsampleTree;
using vx::volume::MaterialVoxel;
using vx::volume::VolumeConfig;
using vx::volume::VoxelTree;

TEST_CASE("Downsample halves resolution and doubles voxel size")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4, .voxelSize = 1.0f});
    vx::volume::FillBox(tree, Bounds3i{Coord{0, 0, 0}, Coord{2, 2, 2}}, MaterialVoxel{1});

    const auto down = DownsampleTree(tree);
    CHECK(down.depth() == 3);
    CHECK(down.voxelSize() == doctest::Approx(2.0f));
    // The 2x2x2 source block collapses to a single coarse voxel.
    CHECK(down.Get(Coord{0, 0, 0}).material == 1);
    CHECK(down.Get(Coord{1, 0, 0}).material == 0);
    CHECK(down.AllocatedBrickCount() == 1);
}

TEST_CASE("Downsample groups voxels in pairs along each axis")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{5});
    tree.Set(Coord{2, 0, 0}, MaterialVoxel{6});

    const auto down = DownsampleTree(tree);
    CHECK(down.Get(Coord{0, 0, 0}).material == 5); // 0 >> 1 == 0
    CHECK(down.Get(Coord{1, 0, 0}).material == 6); // 2 >> 1 == 1
}

TEST_CASE("Downsample floors negative coordinates")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{-1, 0, 0}, MaterialVoxel{7});

    const auto down = DownsampleTree(tree);
    CHECK(down.Get(Coord{-1, 0, 0}).material == 7); // -1 >> 1 == -1
}

TEST_CASE("LOD pyramid has the expected levels and scales")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4, .voxelSize = 1.0f});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const auto pyramid = BuildLodPyramid(std::move(tree), 2);
    REQUIRE(pyramid.size() == 3); // base + 2 coarser
    CHECK(pyramid[0].depth() == 4);
    CHECK(pyramid[1].depth() == 3);
    CHECK(pyramid[2].depth() == 2);
    CHECK(pyramid[0].voxelSize() == doctest::Approx(1.0f));
    CHECK(pyramid[2].voxelSize() == doctest::Approx(4.0f));
}

TEST_CASE("LOD pyramid stops when depth bottoms out")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 2});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    // depth 2 -> 1, then it cannot get coarser, so only 2 levels despite asking 5.
    const auto pyramid = BuildLodPyramid(std::move(tree), 5);
    CHECK(pyramid.size() == 2);
    CHECK(pyramid.back().depth() == 1);
}
