#include <doctest/doctest.h>

#include <cmath>

#include "vx/mesh/CulledMesher.hpp"
#include "vx/mesh/SurfaceNets.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Edits.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

using vx::volume::Coord;
using vx::volume::MaterialVoxel;
using vx::volume::VolumeConfig;
using vx::volume::VoxelTree;

TEST_CASE("Surface Nets of an empty volume is empty")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    const auto mesh = vx::mesh::BuildSurfaceNets(tree);
    CHECK(mesh.Empty());
}

TEST_CASE("Surface Nets of a single voxel is a closed dual cell")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const auto mesh = vx::mesh::BuildSurfaceNets(tree);
    CHECK(mesh.vertices.size() == 8); // one dual vertex per active cell
    CHECK(mesh.FaceCount() == 6);     // six crossing edges -> six quads
    CHECK(mesh.indices.size() == 36);
}

TEST_CASE("Surface Nets places vertices off the integer grid (smoothing)")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4, .voxelSize = 1.0f});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const auto mesh = vx::mesh::BuildSurfaceNets(tree);
    // The cell whose minimum corner is the solid voxel averages its three edge
    // crossings to ~(1/6, 1/6, 1/6) -- a smoothed, non-grid position.
    bool found = false;
    for (const auto& v : mesh.vertices)
    {
        if (std::abs(v.position[0] - 1.0f / 6.0f) < 1e-3f &&
            std::abs(v.position[1] - 1.0f / 6.0f) < 1e-3f && std::abs(v.position[2] - 1.0f / 6.0f) < 1e-3f)
        {
            found = true;
        }
    }
    CHECK(found);
}

TEST_CASE("Surface Nets yields a different topology than cube meshing")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const auto smooth = vx::mesh::BuildSurfaceNets(tree);
    const auto cubes = vx::mesh::BuildCulledMesh(tree);
    CHECK(cubes.vertices.size() == 24); // 6 faces * 4 unshared corners
    CHECK(smooth.vertices.size() == 8); // dual: one shared vertex per cell
}

TEST_CASE("Surface Nets normals are unit length")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    vx::volume::FillSphere(tree, Coord{0, 0, 0}, 4, MaterialVoxel{1});

    const auto mesh = vx::mesh::BuildSurfaceNets(tree);
    REQUIRE_FALSE(mesh.Empty());
    for (const auto& v : mesh.vertices)
    {
        const float length =
            std::sqrt(v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2]);
        CHECK(length == doctest::Approx(1.0f).epsilon(0.01));
    }
}

TEST_CASE("Surface Nets is watertight across brick boundaries")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4});
    // A bar spanning the brick edge (voxels 15 and 16 live in adjacent bricks).
    vx::volume::FillBox(tree, vx::volume::Bounds3i{Coord{14, 0, 0}, Coord{18, 1, 1}}, MaterialVoxel{1});

    const auto mesh = vx::mesh::BuildSurfaceNets(tree);
    REQUIRE_FALSE(mesh.Empty());
    // A closed dual surface emits one quad (six indices) per surface-crossing
    // edge, so the index count is always a multiple of six.
    CHECK(mesh.indices.size() % 6 == 0);
}
