#include <doctest/doctest.h>

#include <algorithm>

#include "vx/mesh/CulledMesher.hpp"
#include "vx/mesh/Mesh.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Edits.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

using vx::volume::Bounds3i;
using vx::volume::Coord;
using vx::volume::MaterialVoxel;
using vx::volume::VolumeConfig;
using vx::volume::VoxelTree;

namespace
{
    VoxelTree<MaterialVoxel> MakeTree()
    {
        return VoxelTree<MaterialVoxel>(VolumeConfig{.depth = 4});
    }
}

TEST_CASE("Empty volume meshes to nothing")
{
    auto tree = MakeTree();
    const vx::mesh::Mesh mesh = vx::mesh::BuildCulledMesh(tree);
    CHECK(mesh.Empty());
    CHECK(mesh.FaceCount() == 0);
}

TEST_CASE("A single voxel produces six faces")
{
    auto tree = MakeTree();
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh mesh = vx::mesh::BuildCulledMesh(tree);
    CHECK(mesh.FaceCount() == 6);
    CHECK(mesh.vertices.size() == 24); // 4 verts per face
    CHECK(mesh.indices.size() == 36);  // 6 indices per face
}

TEST_CASE("Adjacent voxels cull their shared faces")
{
    auto tree = MakeTree();
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{1, 0, 0}, MaterialVoxel{1});

    // Two cubes share one internal face, hidden from both sides: 12 - 2 = 10.
    const vx::mesh::Mesh mesh = vx::mesh::BuildCulledMesh(tree);
    CHECK(mesh.FaceCount() == 10);
}

TEST_CASE("A 2x2x2 solid block exposes only its surface")
{
    auto tree = MakeTree();
    vx::volume::FillBox(tree, Bounds3i{Coord{0, 0, 0}, Coord{2, 2, 2}}, MaterialVoxel{1});

    // Six sides, each a 2x2 patch of quads: 6 * 4 = 24 faces.
    const vx::mesh::Mesh mesh = vx::mesh::BuildCulledMesh(tree);
    CHECK(mesh.FaceCount() == 24);
}

TEST_CASE("Culling works across brick boundaries")
{
    auto tree = MakeTree();
    // Voxel 15 and voxel 16 sit in adjacent bricks (brick edge is 16).
    tree.Set(Coord{15, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{16, 0, 0}, MaterialVoxel{1});

    // Their touching faces must still be culled despite living in different
    // bricks, proving the mesher samples neighbours through the tree.
    const vx::mesh::Mesh mesh = vx::mesh::BuildCulledMesh(tree);
    CHECK(mesh.FaceCount() == 10);
}

TEST_CASE("voxelSize scales vertex positions")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4, .voxelSize = 2.0f});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh mesh = vx::mesh::BuildCulledMesh(tree);
    float maxCoord = 0.0f;
    for (const auto& v : mesh.vertices)
    {
        maxCoord = std::max({maxCoord, v.position[0], v.position[1], v.position[2]});
    }
    // The voxel spans [0, 2] in world units at voxelSize 2.
    CHECK(maxCoord == doctest::Approx(2.0f));
}
