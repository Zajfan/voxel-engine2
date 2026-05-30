#include <doctest/doctest.h>

#include <algorithm>
#include <set>

#include "vx/mesh/GreedyMesher.hpp"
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

TEST_CASE("Greedy: empty volume meshes to nothing")
{
    auto tree = MakeTree();
    const vx::mesh::Mesh mesh = vx::mesh::BuildGreedyMesh(tree);
    CHECK(mesh.Empty());
    CHECK(mesh.FaceCount() == 0);
}

TEST_CASE("Greedy: single voxel produces six faces")
{
    auto tree = MakeTree();
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh mesh = vx::mesh::BuildGreedyMesh(tree);
    CHECK(mesh.FaceCount() == 6);
    CHECK(mesh.vertices.size() == 24);
    CHECK(mesh.indices.size() == 36);
}

TEST_CASE("Greedy: adjacent voxels cull shared faces")
{
    auto tree = MakeTree();
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{1, 0, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh mesh = vx::mesh::BuildGreedyMesh(tree);
    // Greedy merges the coplanar +Y, -Y, +Z, -Z faces => only 6 merged quads
    CHECK(mesh.FaceCount() == 6);
}

TEST_CASE("Greedy: 2x2x2 block merges into fewer faces than culled mesher")
{
    auto tree = MakeTree();
    vx::volume::FillBox(tree, Bounds3i{Coord{0, 0, 0}, Coord{2, 2, 2}}, MaterialVoxel{1});

    const vx::mesh::Mesh greedy = vx::mesh::BuildGreedyMesh(tree);
    const vx::mesh::Mesh culled = vx::mesh::BuildCulledMesh(tree);

    // Both must produce the same surface appearance (6 sides)
    // Greedy merges the 4 faces per side into 1 quad per side = 6 faces
    // Culled produces 4 faces per side = 24 faces
    CHECK(greedy.FaceCount() == 6);
    CHECK(culled.FaceCount() == 24);

    // Greedy should have fewer or equal vertices
    CHECK(greedy.vertices.size() < culled.vertices.size());
}

TEST_CASE("Greedy: 4x4x4 slab merges large surfaces")
{
    auto tree = MakeTree();
    vx::volume::FillBox(tree, Bounds3i{Coord{0, 0, 0}, Coord{4, 4, 4}}, MaterialVoxel{1});

    const vx::mesh::Mesh greedy = vx::mesh::BuildGreedyMesh(tree);
    const vx::mesh::Mesh culled = vx::mesh::BuildCulledMesh(tree);

    // Greedy: each face is a single 4x4 quad = 6 faces
    CHECK(greedy.FaceCount() == 6);
    // Culled: each face has 16 unit quads = 96 faces
    CHECK(culled.FaceCount() == 6 * 4 * 4);

    // Vertex count comparison
    CHECK(greedy.vertices.size() < culled.vertices.size());
}

TEST_CASE("Greedy: voxelSize scales vertex positions")
{
    VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 4, .voxelSize = 2.0f});
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh mesh = vx::mesh::BuildGreedyMesh(tree);
    float maxCoord = 0.0f;
    for (const auto& v : mesh.vertices)
    {
        maxCoord = std::max({maxCoord, v.position[0], v.position[1], v.position[2]});
    }
    CHECK(maxCoord == doctest::Approx(2.0f));
}

TEST_CASE("Greedy: L-shaped region merges correctly")
{
    auto tree = MakeTree();
    // L-shape: 3x1 horizontal bar + 1x3 vertical bar at (0,0,0)-(1,0,0)-(2,0,0) and (0,1,0)-(0,2,0)
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{1, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{2, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{0, 1, 0}, MaterialVoxel{1});
    tree.Set(Coord{0, 2, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh greedy = vx::mesh::BuildGreedyMesh(tree);
    const vx::mesh::Mesh culled = vx::mesh::BuildCulledMesh(tree);

    // Same visual result (same number of exposed faces)
    // Greedy merges some faces together, so fewer vertices
    CHECK(greedy.vertices.size() <= culled.vertices.size());
}

TEST_CASE("Greedy: culling works across brick boundaries")
{
    auto tree = MakeTree();
    tree.Set(Coord{15, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{16, 0, 0}, MaterialVoxel{1});

    const vx::mesh::Mesh mesh = vx::mesh::BuildGreedyMesh(tree);
    CHECK(mesh.FaceCount() == 10);
}

TEST_CASE("Greedy: different materials stay separate")
{
    auto tree = MakeTree();
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{1, 0, 0}, MaterialVoxel{2});

    const vx::mesh::Mesh mesh = vx::mesh::BuildGreedyMesh(tree);
    // Two adjacent voxels of different materials must not merge across material
    // boundary. Each has 5 exposed faces (the shared face has different materials
    // so it's NOT culled — it's a material boundary, not an air boundary).
    // Both voxels are solid, so the shared face is culled.
    // Each has 5 exposed faces = 10 total.
    CHECK(mesh.FaceCount() == 10);
}

TEST_CASE("Greedy: per-brick mesher matches full-volume mesher")
{
    auto tree = MakeTree();
    tree.Set(Coord{0, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{1, 0, 0}, MaterialVoxel{1});
    tree.Set(Coord{0, 1, 0}, MaterialVoxel{1});
    tree.Set(Coord{8, 8, 8}, MaterialVoxel{2});

    const vx::mesh::Mesh full = vx::mesh::BuildGreedyMesh(tree);

    vx::mesh::Mesh combined;
    combined.vertices.clear();
    combined.indices.clear();
    tree.ForEachBrick([&](Coord origin, const vx::volume::Brick<MaterialVoxel>& brick) {
        vx::mesh::Mesh part = vx::mesh::BuildGreedyMeshForBrick(tree, origin, brick);
        if (part.Empty()) return;
        const vx::u32 vertexOffset = static_cast<vx::u32>(combined.vertices.size());
        combined.vertices.insert(combined.vertices.end(), part.vertices.begin(), part.vertices.end());
        for (vx::u32 idx : part.indices)
        {
            combined.indices.push_back(idx + vertexOffset);
        }
    });

    // Both approaches should produce the same total geometry
    CHECK(full.FaceCount() == combined.FaceCount());
    CHECK(full.vertices.size() == combined.vertices.size());
}
