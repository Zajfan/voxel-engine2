#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <vector>

// GLFW only declares its Vulkan helpers (glfwCreateWindowSurface,
// glfwGetRequiredInstanceExtensions) when Vulkan types are already visible.
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include "vx/core/Log.hpp"
#include "vx/mesh/Mesh.hpp"
#include "vx/mesh/SurfaceNets.hpp"
#include "vx/render/Camera.hpp"
#include "vx/render/Pipeline.hpp"
#include "vx/render/RayMarchRenderer.hpp"
#include "vx/render/VoxelSceneRenderer.hpp"
#include "vx/volume/Raycast.hpp"
#include "vx/rhi/Types.hpp"
#include "vx/rhi/vulkan/VulkanDevice.hpp"
#include "vx/volume/Edits.hpp"
#include "vx/volume/Terrain.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

static_assert(sizeof(vx::mesh::Vertex) == sizeof(vx::rhi::MeshVertex),
              "mesh and rhi vertex layouts must match for a zero-conversion upload");

namespace
{
    enum class RenderMode : vx::u8
    {
        Smooth,
        BlockyCulled,
        BlockyGreedy,
        RayMarch,
    };

    struct FlyState
    {
        glm::vec3 position{0.0f, 50.0f, 90.0f};
        double yaw = 0.0;
        double pitch = -0.4;
        float moveSpeed = 40.0f;
        bool mouseCaptured = false;
        double lastMouseX = 0.0;
        double lastMouseY = 0.0;
    };

    struct Particle;
    struct Particle
    {
        glm::vec3 position;
        glm::vec3 velocity;
        float life = 0.0f;
        float maxLife = 0.0f;
    };

    struct AppState
    {
        vx::rhi::Device* device = nullptr;
        RenderMode renderMode = RenderMode::Smooth;
        vx::render::VoxelSceneRenderer* scene = nullptr;
        vx::render::RayMarchRenderer* rayMarch = nullptr;
        vx::volume::VoxelTree<vx::volume::MaterialVoxel>* volume = nullptr;
        FlyState fly;
        bool needsRebuild = false;
        vx::volume::Coord highlight{-1, -1, -1};
        int currentMaterial = 1;
        int toolMode = 0; // 0=single, 1=box fill, 2=sphere fill
        std::vector<Particle>* particles = nullptr;
        vx::rhi::MeshHandle particleMesh = vx::rhi::MeshHandle::Invalid;
    };

    void GlfwErrorCallback(int code, const char* description)
    {
        vx::core::LogError("GLFW error {}: {}", code, description);
    }

    void FramebufferResizeCallback(GLFWwindow* window, int width, int height)
    {
        auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
        state->device->NotifyResize({static_cast<vx::u32>(width), static_cast<vx::u32>(height)});
    }

    void KeyCallback(GLFWwindow* window, int key, int /*scancode*/, int action, int /*mods*/)
    {
        auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
        if (key == GLFW_KEY_M && action == GLFW_PRESS)
        {
            switch (state->renderMode)
            {
            case RenderMode::Smooth:
                state->renderMode = RenderMode::BlockyCulled;
                state->needsRebuild = true;
                vx::core::LogInfo("Render mode: blocky culled");
                break;
            case RenderMode::BlockyCulled:
                state->renderMode = RenderMode::BlockyGreedy;
                state->needsRebuild = true;
                vx::core::LogInfo("Render mode: blocky greedy");
                break;
            case RenderMode::BlockyGreedy:
                state->renderMode = RenderMode::RayMarch;
                vx::core::LogInfo("Render mode: ray-march");
                break;
            case RenderMode::RayMarch:
                state->renderMode = RenderMode::Smooth;
                vx::core::LogInfo("Render mode: smooth (Surface Nets)");
                break;
            }
        }
        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
        {
            if (state->fly.mouseCaptured)
            {
                state->fly.mouseCaptured = false;
                glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            }
        }
        // Material selection: number keys 1-9 (grass=1, dirt=2, stone=7, etc.)
        if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9 && action == GLFW_PRESS)
        {
            state->currentMaterial = key - GLFW_KEY_1 + 1;
            vx::core::LogInfo("Selected material {}", state->currentMaterial);
        }
        // Tool modes: B cycles through single/box/sphere fill.
        if (key == GLFW_KEY_B && action == GLFW_PRESS)
        {
            state->toolMode = (state->toolMode + 1) % 3;
            static const char* kToolNames[] = {"single", "box fill", "sphere fill"};
            vx::core::LogInfo("Tool: {}", kToolNames[state->toolMode]);
        }
        // Save: K key writes world to disk.
        if (key == GLFW_KEY_K && action == GLFW_PRESS && state->volume)
        {
            std::ofstream ofs("world.vox", std::ios::binary);
            if (ofs)
            {
                auto result = state->volume->Serialize(ofs);
                if (result)
                    vx::core::LogInfo("World saved to world.vox");
                else
                    vx::core::LogError("Save failed: {}", result.error().message);
            }
        }
        // Load: L key reads world from disk.
        if (key == GLFW_KEY_L && action == GLFW_PRESS && state->scene)
        {
            std::ifstream ifs("world.vox", std::ios::binary);
            if (ifs)
            {
                auto result = vx::volume::VoxelTree<vx::volume::MaterialVoxel>::Deserialize(ifs);
                if (result)
                {
                    state->device->WaitIdle();
                    state->scene->ClearResident(*state->device);
                    state->scene->SetVolume(std::move(*result), 3);
                    state->scene->SetLodBaseDistance(60.0f);
                    state->scene->SetGreedyMeshing(state->renderMode == RenderMode::BlockyGreedy);
                    state->volume = state->scene->Tree();
                    state->needsRebuild = false;
                    vx::core::LogInfo("World loaded from world.vox");
                }
                else
                {
                    vx::core::LogError("Load failed: {}", result.error().message);
                }
            }
        }
    }

    void ScrollCallback(GLFWwindow* window, double /*xoffset*/, double yoffset)
    {
        auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
        if (state->fly.mouseCaptured)
        {
            state->currentMaterial = std::clamp(state->currentMaterial + static_cast<int>(yoffset), 1, 9);
            vx::core::LogInfo("Selected material {}", state->currentMaterial);
        }
    }

    // Forward declaration (defined below).
    glm::vec3 LookDir(double pitch, double yaw);

    void MouseButtonCallback(GLFWwindow* window, int button, int action, int /*mods*/)
    {
        auto* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
        if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS)
        {
            if (!state->fly.mouseCaptured)
            {
                // Capture mouse for look control.
                state->fly.mouseCaptured = true;
                glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
                glfwGetCursorPos(window, &state->fly.lastMouseX, &state->fly.lastMouseY);
            }
            else if (state->volume && (state->renderMode == RenderMode::BlockyCulled ||
                                        state->renderMode == RenderMode::BlockyGreedy))
            {
                // Place a voxel where the player is looking.
                const glm::vec3 lookDir = LookDir(state->fly.pitch, state->fly.yaw);
                auto hit = vx::volume::Raycast(*state->volume, state->fly.position, lookDir, 150.0f);
                if (hit)
                {
                    const vx::volume::Coord place = hit->voxel + vx::volume::Coord{
                        static_cast<int>(std::round(hit->normal.x)),
                        static_cast<int>(std::round(hit->normal.y)),
                        static_cast<int>(std::round(hit->normal.z))};
                    const vx::volume::MaterialVoxel mv{
                        static_cast<vx::u8>(state->currentMaterial)};
                    if (state->toolMode == 0)
                    {
                        state->volume->Set(place, mv);
                    }
                    else if (state->toolMode == 1)
                    {
                        // Box fill (5x5x5 centered on placement).
                        const int h = 2;
                        vx::volume::FillBox(*state->volume,
                            vx::volume::Bounds3i{
                                {place.x - h, place.y - h, place.z - h},
                                {place.x + h + 1, place.y + h + 1, place.z + h + 1}}, mv);
                    }
                    else
                    {
                        // Sphere fill (radius 3 centered on placement).
                        vx::volume::FillSphere(*state->volume, place, 3, mv);
                    }
                    state->needsRebuild = true;
                    vx::core::LogInfo("Placed voxel at ({},{},{})",
                                      place.x, place.y, place.z);
                }
            }
        }
        // Middle-click picks the targeted block's material.
        if (button == GLFW_MOUSE_BUTTON_MIDDLE && action == GLFW_PRESS && state->volume && state->fly.mouseCaptured)
        {
            const glm::vec3 lookDir = LookDir(state->fly.pitch, state->fly.yaw);
            auto hit = vx::volume::Raycast(*state->volume, state->fly.position, lookDir, 150.0f);
            if (hit)
            {
                const auto mat = state->volume->Get(hit->voxel).material;
                if (mat != 0 && mat <= 9)
                {
                    state->currentMaterial = mat;
                    vx::core::LogInfo("Picked material {}", mat);
                }
            }
        }
        if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS && state->volume)
        {
            if (state->renderMode == RenderMode::BlockyCulled ||
                state->renderMode == RenderMode::BlockyGreedy)
            {
                // Remove the voxel the player is looking at.
                const glm::vec3 lookDir = LookDir(state->fly.pitch, state->fly.yaw);
                auto hit = vx::volume::Raycast(*state->volume, state->fly.position, lookDir, 150.0f);
                if (hit)
                {
                    state->volume->Set(hit->voxel, vx::volume::MaterialVoxel{0});
                    state->volume->Prune();
                    state->needsRebuild = true;

                    // Spawn block break particles.
                    if (state->particles)
                    {
                        const float vs = state->volume->voxelSize();
                        const glm::vec3 center(
                            static_cast<float>(hit->voxel.x) * vs + vs * 0.5f,
                            static_cast<float>(hit->voxel.y) * vs + vs * 0.5f,
                            static_cast<float>(hit->voxel.z) * vs + vs * 0.5f);
                        for (int i = 0; i < 8; ++i)
                        {
                            Particle p;
                            p.position = center;
                            p.velocity = glm::vec3(
                                (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 8.0f,
                                static_cast<float>(std::rand()) / RAND_MAX * 6.0f + 2.0f,
                                (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 8.0f);
                            p.life = 0.8f + static_cast<float>(std::rand()) / RAND_MAX * 0.6f;
                            p.maxLife = p.life;
                            state->particles->push_back(p);
                        }
                    }
                    vx::core::LogInfo("Removed voxel at ({},{},{})",
                                      hit->voxel.x, hit->voxel.y, hit->voxel.z);
                }
            }
        }
    }

    // Computes look direction from pitch/yaw. Yaw=0 means +Z (into the screen
    // at default camera position).
    glm::vec3 LookDir(double pitch, double yaw)
    {
        return glm::vec3(
            static_cast<float>(std::cos(pitch) * std::sin(yaw)),
            static_cast<float>(std::sin(pitch)),
            static_cast<float>(std::cos(pitch) * std::cos(yaw)));
    }

    void UpdateFly(FlyState& fly, GLFWwindow* window, float dt)
    {
        if (fly.mouseCaptured)
        {
            double mx, my;
            glfwGetCursorPos(window, &mx, &my);
            const double dx = mx - fly.lastMouseX;
            const double dy = my - fly.lastMouseY;
            fly.lastMouseX = mx;
            fly.lastMouseY = my;

            constexpr double kSensitivity = 0.003;
            fly.yaw += dx * kSensitivity;
            fly.pitch += dy * kSensitivity;
            fly.pitch = std::clamp(fly.pitch, -1.5, 1.5);
        }

        const glm::vec3 forward = LookDir(fly.pitch, fly.yaw);
        const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
        const glm::vec3 right = glm::normalize(glm::cross(forward, worldUp));
        const glm::vec3 up = glm::normalize(glm::cross(right, forward));

        float speed = fly.moveSpeed * dt;
        if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
            glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS)
        {
            speed *= 3.0f;
        }
        if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS ||
            glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS)
        {
            speed *= 0.3f;
        }

        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
            fly.position += forward * speed;
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
            fly.position -= forward * speed;
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
            fly.position -= right * speed;
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
            fly.position += right * speed;
        if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
            fly.position += up * speed;
        if (glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS)
            fly.position -= up * speed;

        // Scroll wheel would need a separate callback; use +/- as fallback.
        if (glfwGetKey(window, GLFW_KEY_EQUAL) == GLFW_PRESS)
            fly.moveSpeed = std::min(200.0f, fly.moveSpeed * 1.02f);
        if (glfwGetKey(window, GLFW_KEY_MINUS) == GLFW_PRESS)
            fly.moveSpeed = std::max(1.0f, fly.moveSpeed * 0.98f);
    }

    vx::volume::VoxelTree<vx::volume::MaterialVoxel> BuildScene()
    {
        using namespace vx::volume;
        VoxelTree<MaterialVoxel> tree(VolumeConfig{.depth = 6, .voxelSize = 1.0f});
        TerrainParams tp;
        tp.seed = 12345;
        tp.minHeight = -10;
        tp.maxHeight = 35;
        tp.seaLevel = -1;
        tp.heightScale = 22.0f;
        tp.heightFrequency = 0.035f;
        tp.enableCaves = true;
        GenerateTerrain(tree, tp, Bounds3i{Coord{-60, -12, -60}, Coord{60, 40, 60}});

        // Place a few box features on the surface for visual interest.
        FillBox(tree, Bounds3i{Coord{-5, 5, -5}, Coord{5, 10, 5}}, MaterialVoxel{6});
        FillBox(tree, Bounds3i{Coord{-3, 10, -3}, Coord{3, 14, 3}}, MaterialVoxel{7});

        // Simple tree generation: scan the surface for candidates and place trees.
        auto isSolid = [&](int x, int y, int z) -> bool {
            return tree.Get(Coord{x, y, z}).material != 0;
        };
        std::srand(12345);
        for (int x = -50; x <= 50; x += 2)
        {
            for (int z = -50; z <= 50; z += 2)
            {
                // Find surface height at (x, z).
                int topY = tp.minHeight - 1;
                for (int y = tp.maxHeight; y >= tp.minHeight; --y)
                {
                    if (isSolid(x, y, z))
                    {
                        topY = y;
                        break;
                    }
                }
                if (topY < tp.seaLevel + 2) continue;
                if (std::rand() % 10 != 0) continue;

                // Trunk: 4-6 blocks tall.
                const int trunkH = 4 + std::rand() % 3;
                for (int ty = topY + 1; ty <= topY + trunkH; ++ty)
                    tree.Set(Coord{x, ty, z}, MaterialVoxel{4});
                // Canopy: sphere of leaves at the top.
                const int crownR = 2 + std::rand() % 2;
                FillSphere(tree, Coord{x, topY + trunkH + 1, z}, crownR, MaterialVoxel{5});
                FillSphere(tree, Coord{x, topY + trunkH, z}, crownR - 1, MaterialVoxel{5});
            }
        }

        return tree;
    }

    std::vector<vx::rhi::MeshVertex> ToGpuVertices(const vx::mesh::Mesh& mesh)
    {
        std::vector<vx::rhi::MeshVertex> gpu(mesh.vertices.size());
        std::memcpy(gpu.data(), mesh.vertices.data(), mesh.vertices.size() * sizeof(vx::rhi::MeshVertex));
        return gpu;
    }

    // Builds an inverted unit cube with per-vertex sky gradient colors.
    // All normals point toward the light direction so the existing shader's
    // lighting term is always 1.0 (max diffuse), making vertex colors render
    // exactly as specified.
    std::pair<std::vector<vx::rhi::MeshVertex>, std::vector<vx::u32>> BuildSkyboxCube()
    {
        const float vs = 1.0f;
        const float lx = 0.43f, ly = 0.86f, lz = 0.26f; // light direction (normalized)

        struct Vec3 { float x, y, z; };
        const Vec3 corners[8] = {
            {0,0,0}, {vs,0,0}, {vs,vs,0}, {0,vs,0},
            {0,0,vs}, {vs,0,vs}, {vs,vs,vs}, {0,vs,vs},
        };

        // Face corner indices (order: -Z, +X, +Z, -X, +Y, -Y).
        const vx::u32 faceVerts[6][4] = {
            {0,1,2,3}, {1,5,6,2}, {5,4,7,6}, {4,0,3,7}, {3,2,6,7}, {4,5,1,0},
        };

        auto skyColor = [](float y) {
            // y in [0,1]; 0=bottom of cube, 1=top of cube
            // Center of cube at y=0.5 maps to horizon
            if (y > 0.5f) {
                // Sky: gradient from horizon to zenith
                float t = (y - 0.5f) * 2.0f; // 0..1 above horizon
                return std::array<float, 4>{
                    0.45f - t * 0.37f,
                    0.55f - t * 0.43f,
                    0.70f - t * 0.35f,
                    1.0f
                };
            } else {
                // Ground
                float t = (0.5f - y) * 2.0f; // 0..1 below horizon
                return std::array<float, 4>{
                    0.45f - t * 0.20f,
                    0.35f - t * 0.15f,
                    0.20f - t * 0.10f,
                    1.0f
                };
            }
        };

        std::vector<vx::rhi::MeshVertex> verts;
        std::vector<vx::u32> idx;
        verts.reserve(24);
        idx.reserve(36);

        for (int f = 0; f < 6; ++f)
        {
            const vx::u32 base = static_cast<vx::u32>(verts.size());
            for (int c = 0; c < 4; ++c)
            {
                const auto& p = corners[faceVerts[f][c]];
                vx::rhi::MeshVertex v;
                v.position[0] = p.x; v.position[1] = p.y; v.position[2] = p.z;
                v.normal[0] = lx; v.normal[1] = ly; v.normal[2] = lz;
                auto col = skyColor(p.y);
                v.color[0] = col[0]; v.color[1] = col[1]; v.color[2] = col[2]; v.color[3] = col[3];
                verts.push_back(v);
            }
            idx.push_back(base);
            idx.push_back(base + 1);
            idx.push_back(base + 2);
            idx.push_back(base);
            idx.push_back(base + 2);
            idx.push_back(base + 3);
        }

        return {verts, idx};
    }

    // Builds a unit cube mesh with the given RGBA color for block highlight / placement.
    std::pair<std::vector<vx::rhi::MeshVertex>, std::vector<vx::u32>> BuildColoredCube(const float color[4])
    {
        const float vs = 1.0f;

        struct Vec3 { float x, y, z; };
        const Vec3 corners[8] = {
            {0,0,0}, {vs,0,0}, {vs,vs,0}, {0,vs,0},
            {0,0,vs}, {vs,0,vs}, {vs,vs,vs}, {0,vs,vs},
        };

        const vx::u32 faceVerts[6][4] = {
            {0,1,2,3}, {1,5,6,2}, {5,4,7,6}, {4,0,3,7}, {3,2,6,7}, {4,5,1,0},
        };
        const Vec3 normals[6] = {
            {0,0,-1}, {1,0,0}, {0,0,1}, {-1,0,0}, {0,1,0}, {0,-1,0},
        };

        std::vector<vx::rhi::MeshVertex> verts;
        std::vector<vx::u32> idx;
        verts.reserve(24);
        idx.reserve(36);

        for (int f = 0; f < 6; ++f)
        {
            const vx::u32 base = static_cast<vx::u32>(verts.size());
            for (int c = 0; c < 4; ++c)
            {
                const auto& p = corners[faceVerts[f][c]];
                vx::rhi::MeshVertex v;
                v.position[0] = p.x; v.position[1] = p.y; v.position[2] = p.z;
                v.normal[0] = normals[f].x; v.normal[1] = normals[f].y; v.normal[2] = normals[f].z;
                v.color[0] = color[0]; v.color[1] = color[1]; v.color[2] = color[2]; v.color[3] = color[3];
                verts.push_back(v);
            }
            idx.push_back(base);
            idx.push_back(base + 1);
            idx.push_back(base + 2);
            idx.push_back(base);
            idx.push_back(base + 2);
            idx.push_back(base + 3);
        }

        return {verts, idx};
    }

    // Builds a wireframe unit cube (12 edges) with the given color.
    // Returns a line-list mesh suitable for the wireframe pipeline.
    std::pair<std::vector<vx::rhi::MeshVertex>, std::vector<vx::u32>> BuildWireframeCube(const float color[4])
    {
        const float vs = 1.0f;
        // 12 edges of a cube: each is (start, end) as a pair of corner indices.
        const vx::u32 edgePairs[12][2] = {
            {0,1}, {1,2}, {2,3}, {3,0},
            {4,5}, {5,6}, {6,7}, {7,4},
            {0,4}, {1,5}, {2,6}, {3,7},
        };
        const struct { float x, y, z; } corners[8] = {
            {0,0,0}, {vs,0,0}, {vs,vs,0}, {0,vs,0},
            {0,0,vs}, {vs,0,vs}, {vs,vs,vs}, {0,vs,vs},
        };

        std::vector<vx::rhi::MeshVertex> verts(24);
        std::vector<vx::u32> idx(24);
        for (int e = 0; e < 12; ++e)
        {
            for (int k = 0; k < 2; ++k)
            {
                const int vi = e * 2 + k;
                const int ci = edgePairs[e][k];
                verts[vi].position[0] = corners[ci].x;
                verts[vi].position[1] = corners[ci].y;
                verts[vi].position[2] = corners[ci].z;
                verts[vi].normal[0] = 0.0f; verts[vi].normal[1] = 1.0f; verts[vi].normal[2] = 0.0f;
                verts[vi].color[0] = color[0]; verts[vi].color[1] = color[1];
                verts[vi].color[2] = color[2]; verts[vi].color[3] = color[3];
                idx[vi] = static_cast<vx::u32>(vi);
            }
        }
        return {verts, idx};
    }

    // Builds a crosshair mesh in NDC space (always on top, identity MVP).
    std::pair<std::vector<vx::rhi::MeshVertex>, std::vector<vx::u32>> BuildCrosshair()
    {
        const float z = -1.0f; // nearest depth
        const float col[4] = {1.0f, 1.0f, 1.0f, 0.85f};
        const float hw = 0.020f, ht = 0.002f;
        const float vw = 0.002f, vh = 0.020f;

        struct V { float x, y, z; };
        const V positions[8] = {
            {-hw, -ht, z}, {hw, -ht, z}, {hw, ht, z}, {-hw, ht, z},
            {-vw, -vh, z}, {vw, -vh, z}, {vw, vh, z}, {-vw, vh, z},
        };
        const vx::u32 idxIn[12] = {0,1,2, 0,2,3, 4,5,6, 4,6,7};

        std::vector<vx::rhi::MeshVertex> verts(8);
        std::vector<vx::u32> idx(12);
        for (int i = 0; i < 8; ++i)
        {
            verts[i].position[0] = positions[i].x;
            verts[i].position[1] = positions[i].y;
            verts[i].position[2] = positions[i].z;
            verts[i].normal[0] = 0.0f; verts[i].normal[1] = 0.0f; verts[i].normal[2] = 1.0f;
            verts[i].color[0] = col[0]; verts[i].color[1] = col[1];
            verts[i].color[2] = col[2]; verts[i].color[3] = col[3];
        }
        std::memcpy(idx.data(), idxIn, sizeof(idxIn));
        return {verts, idx};
    }

    // Builds inventory bar quads in NDC (9 material slots at the bottom).
    std::pair<std::vector<vx::rhi::MeshVertex>, std::vector<vx::u32>> BuildInventorySlots()
    {
        const float z = -1.0f;
        const float slotW = 0.055f, slotH = 0.045f;
        const float gap = 0.005f;
        const float totalW = 9.0f * slotW + 8.0f * gap;
        const float startX = -totalW * 0.5f;
        const float yBottom = -0.85f;

        struct V { float x, y; };
        std::vector<vx::rhi::MeshVertex> verts;
        std::vector<vx::u32> idx;
        verts.reserve(9 * 4);
        idx.reserve(9 * 6);

        for (int m = 1; m <= 9; ++m)
        {
            auto mc = vx::mesh::MaterialColor(static_cast<vx::u16>(m));
            const float x0 = startX + static_cast<float>(m - 1) * (slotW + gap);
            const float x1 = x0 + slotW;

            const vx::u32 base = static_cast<vx::u32>(verts.size());
            const V corners[4] = {{x0, yBottom}, {x1, yBottom}, {x1, yBottom + slotH}, {x0, yBottom + slotH}};
            for (int c = 0; c < 4; ++c)
            {
                vx::rhi::MeshVertex v{};
                v.position[0] = corners[c].x; v.position[1] = corners[c].y; v.position[2] = z;
                v.normal[0] = 0.0f; v.normal[1] = 0.0f; v.normal[2] = 1.0f;
                v.color[0] = mc.r; v.color[1] = mc.g; v.color[2] = mc.b; v.color[3] = mc.a;
                verts.push_back(v);
            }
            idx.push_back(base); idx.push_back(base + 1); idx.push_back(base + 2);
            idx.push_back(base); idx.push_back(base + 2); idx.push_back(base + 3);
        }
        return {verts, idx};
    }

    // Builds a white rectangle for the inventory selection indicator.
    std::pair<std::vector<vx::rhi::MeshVertex>, std::vector<vx::u32>> BuildSlotSelector()
    {
        const float z = -1.0f;
        const float borderW = 0.059f, borderH = 0.049f;

        const struct { float x, y; } corners[4] = {
            {-borderW * 0.5f, -borderH * 0.5f},
            { borderW * 0.5f, -borderH * 0.5f},
            { borderW * 0.5f,  borderH * 0.5f},
            {-borderW * 0.5f,  borderH * 0.5f},
        };
        const vx::u32 idxIn[6] = {0,1,2, 0,2,3};
        const float col[4] = {1.0f, 1.0f, 1.0f, 0.9f};

        std::vector<vx::rhi::MeshVertex> verts(4);
        std::vector<vx::u32> idx(6);
        for (int i = 0; i < 4; ++i)
        {
            verts[i].position[0] = corners[i].x; verts[i].position[1] = corners[i].y; verts[i].position[2] = z;
            verts[i].normal[0] = 0.0f; verts[i].normal[1] = 0.0f; verts[i].normal[2] = 1.0f;
            verts[i].color[0] = col[0]; verts[i].color[1] = col[1]; verts[i].color[2] = col[2]; verts[i].color[3] = col[3];
        }
        std::memcpy(idx.data(), idxIn, sizeof(idxIn));
        return {verts, idx};
    }

} // namespace

int main()
{
    glfwSetErrorCallback(GlfwErrorCallback);
    if (glfwInit() != GLFW_TRUE)
    {
        vx::core::LogError("Failed to initialise GLFW");
        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1280, 720,
        "Voxel Engine - M: mode | LClick: remove | RClick: look/place | WASD: move | Esc: release", nullptr, nullptr);
    if (window == nullptr)
    {
        vx::core::LogError("Failed to create window");
        glfwTerminate();
        return EXIT_FAILURE;
    }

    auto tree = BuildScene();
    const vx::mesh::Mesh smoothMesh = vx::mesh::BuildSurfaceNets(tree);
    vx::core::LogInfo("Surface Nets: {} faces, {} vertices", smoothMesh.FaceCount(),
                      smoothMesh.vertices.size());

    vx::u32 extensionCount = 0;
    const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&extensionCount);

    vx::rhi::vulkan::DeviceCreateInfo createInfo;
    createInfo.applicationName = "Voxel Engine Sandbox";
#ifdef VX_ENABLE_VALIDATION
    createInfo.enableValidation = true;
#else
    createInfo.enableValidation = false;
#endif
    createInfo.instanceExtensions = std::span<const char* const>(glfwExtensions, extensionCount);
    createInfo.createSurface = [window](VkInstance instance, VkSurfaceKHR* surface) {
        return glfwCreateWindowSurface(instance, window, nullptr, surface);
    };
    int framebufferWidth = 0;
    int framebufferHeight = 0;
    glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
    createInfo.framebufferSize = {static_cast<vx::u32>(framebufferWidth),
                                  static_cast<vx::u32>(framebufferHeight)};

    auto deviceResult = vx::rhi::vulkan::CreateDevice(createInfo);
    if (!deviceResult)
    {
        vx::core::LogError("Failed to create RHI device: {}", deviceResult.error().message);
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    std::unique_ptr<vx::rhi::Device> device = std::move(*deviceResult);

    vx::render::VoxelSceneRenderer scene;
    vx::render::RayMarchRenderer rayMarchRenderer;
    AppState appState;
    appState.device = device.get();
    appState.scene = &scene;
    appState.rayMarch = &rayMarchRenderer;
    glfwSetWindowUserPointer(window, &appState);
    glfwSetFramebufferSizeCallback(window, FramebufferResizeCallback);
    glfwSetKeyCallback(window, KeyCallback);
    glfwSetMouseButtonCallback(window, MouseButtonCallback);
    glfwSetScrollCallback(window, ScrollCallback);

    // Skybox / overlay / smooth-mesh pipeline (no dynamic lighting).
    auto pipeline = vx::render::CreateCubePipeline(*device, vx::rhi::Device::BlendMode::Opaque);
    if (!pipeline)
    {
        vx::core::LogError("Failed to create cube pipeline: {}", pipeline.error().message);
        device.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    auto alphaPipeline = vx::render::CreateCubePipeline(*device, vx::rhi::Device::BlendMode::AlphaBlend);
    if (!alphaPipeline)
    {
        vx::core::LogError("Failed to create alpha pipeline: {}", alphaPipeline.error().message);
        device.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    // Lit pipelines for chunk rendering with dynamic light direction.
    auto litOpaque = vx::render::CreateLightPipeline(*device, vx::rhi::Device::BlendMode::Opaque);
    if (!litOpaque)
    {
        vx::core::LogError("Failed to create light opaque pipeline: {}", litOpaque.error().message);
        device.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    auto litAlpha = vx::render::CreateLightPipeline(*device, vx::rhi::Device::BlendMode::AlphaBlend);
    if (!litAlpha)
    {
        vx::core::LogError("Failed to create light alpha pipeline: {}", litAlpha.error().message);
        device.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    auto wirePipeline = vx::render::CreateWireframePipeline(*device);
    if (!wirePipeline)
    {
        vx::core::LogError("Failed to create wireframe pipeline: {}", wirePipeline.error().message);
        device.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    if (!rayMarchRenderer.Init(*device))
    {
        vx::core::LogError("Failed to initialise ray-march renderer");
        rayMarchRenderer.Release(*device);
        device.reset();
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    rayMarchRenderer.SetVolume(tree, appState.fly.position, 64);

    // Create block highlight wireframe (bright gold edges).
    const float hlColor[4] = {1.0f, 0.85f, 0.1f, 1.0f};
    auto [hlVerts, hlIdx] = BuildWireframeCube(hlColor);
    const vx::rhi::MeshHandle highlightMesh = device->CreateMesh(hlVerts, hlIdx);

    // Create placement preview mesh (green, alpha 0.35).
    const float placeColor[4] = {0.2f, 0.8f, 0.2f, 0.35f};
    auto [plVerts, plIdx] = BuildColoredCube(placeColor);
    const vx::rhi::MeshHandle placementMesh = device->CreateMesh(plVerts, plIdx);

    // Create crosshair mesh (NDC overlay).
    auto [chVerts, chIdx] = BuildCrosshair();
    const vx::rhi::MeshHandle crosshairMesh = device->CreateMesh(chVerts, chIdx);

    // Create inventory bar meshes.
    auto [invVerts, invIdx] = BuildInventorySlots();
    const vx::rhi::MeshHandle invSlotsMesh = device->CreateMesh(invVerts, invIdx);
    auto [selVerts, selIdx] = BuildSlotSelector();
    const vx::rhi::MeshHandle slotSelectMesh = device->CreateMesh(selVerts, selIdx);

    // Create skybox mesh (inverted cube with gradient colors).
    auto [skyVerts, skyIdx] = BuildSkyboxCube();
    const vx::rhi::MeshHandle skyboxMesh = device->CreateMesh(skyVerts, skyIdx);

    // Create particle cube mesh for block break effects.
    const float partColor[4] = {0.8f, 0.8f, 0.8f, 1.0f};
    auto [partVerts, partIdx] = BuildColoredCube(partColor);
    const vx::rhi::MeshHandle particleMesh = device->CreateMesh(partVerts, partIdx);
    std::vector<Particle> particles;
    appState.particles = &particles;
    appState.particleMesh = particleMesh;

    // Smooth path: one static mesh for the whole scene.
    const std::vector<vx::rhi::MeshVertex> smoothVertices = ToGpuVertices(smoothMesh);
    const vx::rhi::MeshHandle smoothHandle = device->CreateMesh(smoothVertices, smoothMesh.indices);

    // Blocky path: the chunked LOD/streaming renderer (consumes the tree).
    scene.SetVolume(std::move(tree), 3);
    scene.SetLodBaseDistance(60.0f);
    appState.volume = scene.Tree();

    // Dynamic sky clear color (used by skybox shader; set to black since skybox fills it).
    vx::rhi::ClearColor clear{0.0f, 0.0f, 0.0f, 1.0f};

    double lightAngle = 0.0;

    double lastTime = glfwGetTime();
    double fpsAccum = 0.0;
    int fpsFrames = 0;

    while (glfwWindowShouldClose(window) == GLFW_FALSE)
    {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - lastTime, 0.1));
        lastTime = now;

        glfwPollEvents();

        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        const float aspect = height > 0 ? static_cast<vx::f32>(width) / static_cast<vx::f32>(height) : 1.0f;

        UpdateFly(appState.fly, window, dt);

        vx::render::Camera camera;
        camera.position = appState.fly.position;
        camera.target = appState.fly.position + LookDir(appState.fly.pitch, appState.fly.yaw);
        camera.aspect = aspect;

        if (appState.needsRebuild)
        {
            device->WaitIdle();
            scene.ClearResident(*device);
            if (appState.volume)
            {
                scene.RebuildLods(*device, 3);
                appState.volume = scene.Tree();
            }
            scene.SetGreedyMeshing(appState.renderMode == RenderMode::BlockyGreedy);
            vx::core::LogInfo("Rebuilt chunk meshes (greedy={})",
                              appState.renderMode == RenderMode::BlockyGreedy);
            appState.needsRebuild = false;
        }

        // Per-frame raycast for block highlight and placement preview (only in blocky modes).
        appState.highlight = vx::volume::Coord{-1, -1, -1};
        std::array<vx::rhi::DrawItem, 1> hlItems{};
        std::array<vx::rhi::DrawItem, 1> placeItems{};
        if (appState.volume && (appState.renderMode == RenderMode::BlockyCulled ||
                                appState.renderMode == RenderMode::BlockyGreedy))
        {
            const glm::vec3 lookDir = LookDir(appState.fly.pitch, appState.fly.yaw);
            auto hit = vx::volume::Raycast(*appState.volume, appState.fly.position, lookDir, 150.0f);
            if (hit)
            {
                const float vs = appState.volume->voxelSize();
                const glm::mat4 vp = camera.ViewProjectionMatrix();

                // Highlight at the hit voxel.
                appState.highlight = hit->voxel;
                const float highlightPad = 0.02f * vs;
                glm::mat4 hlModel = glm::translate(glm::mat4(1.0f),
                    glm::vec3(static_cast<float>(hit->voxel.x) * vs - highlightPad,
                              static_cast<float>(hit->voxel.y) * vs - highlightPad,
                              static_cast<float>(hit->voxel.z) * vs - highlightPad))
                    * glm::scale(glm::mat4(1.0f), glm::vec3(vs + 2.0f * highlightPad));
                glm::mat4 hlMvp = vp * hlModel;
                vx::rhi::Mat4 rhi{};
                std::memcpy(rhi.m, &hlMvp[0][0], sizeof(rhi.m));
                hlItems[0] = vx::rhi::DrawItem{highlightMesh, rhi};

                // Placement preview at hit->voxel + face normal.
                const vx::volume::Coord place = hit->voxel + vx::volume::Coord{
                    static_cast<int>(std::round(hit->normal.x)),
                    static_cast<int>(std::round(hit->normal.y)),
                    static_cast<int>(std::round(hit->normal.z))};
                glm::mat4 plModel = glm::translate(glm::mat4(1.0f),
                    glm::vec3(static_cast<float>(place.x) * vs,
                              static_cast<float>(place.y) * vs,
                              static_cast<float>(place.z) * vs))
                    * glm::scale(glm::mat4(1.0f), glm::vec3(vs));
                glm::mat4 plMvp = vp * plModel;
                std::memcpy(rhi.m, &plMvp[0][0], sizeof(rhi.m));
                placeItems[0] = vx::rhi::DrawItem{placementMesh, rhi};
            }
        }

        // Skybox: large inverted cube centered on camera.
        std::array<vx::rhi::DrawItem, 1> skyItems{};
        const float skyScale = 500.0f;
        glm::mat4 skyModel = glm::translate(glm::mat4(1.0f), camera.position)
                           * glm::scale(glm::mat4(1.0f), glm::vec3(skyScale));
        const glm::mat4 skyMvp = camera.ViewProjectionMatrix() * skyModel;
        vx::rhi::Mat4 rhiSkyMvp{};
        std::memcpy(rhiSkyMvp.m, &skyMvp[0][0], sizeof(rhiSkyMvp.m));
        skyItems[0] = vx::rhi::DrawItem{skyboxMesh, rhiSkyMvp};

        // Update and render block break particles.
        std::vector<vx::rhi::DrawItem> particleItems;
        {
            const float gravity = -20.0f;
            const glm::mat4 vp = camera.ViewProjectionMatrix();
            for (auto it = particles.begin(); it != particles.end(); )
            {
                it->velocity.y += gravity * dt;
                it->position += it->velocity * dt;
                it->life -= dt;
                if (it->life <= 0.0f)
                {
                    it = particles.erase(it);
                    continue;
                }
                const float scale = 0.3f * (it->life / it->maxLife);
                glm::mat4 model = glm::translate(glm::mat4(1.0f), it->position)
                                * glm::scale(glm::mat4(1.0f), glm::vec3(scale));
                glm::mat4 mvp = vp * model;
                vx::rhi::Mat4 rhi{};
                std::memcpy(rhi.m, &mvp[0][0], sizeof(rhi.m));
                particleItems.push_back(vx::rhi::DrawItem{particleMesh, rhi});
                ++it;
            }
        }
        // Build the wireframe overlay (block highlight) and extra alpha items.
        std::vector<vx::rhi::DrawItem> overlayItems;
        std::vector<vx::rhi::DrawItem> extraAlpha;
        extraAlpha.reserve(particleItems.size() + 1 + 2);
        if (hlItems[0].mesh != vx::rhi::MeshHandle::Invalid) overlayItems.push_back(hlItems[0]);
        if (placeItems[0].mesh != vx::rhi::MeshHandle::Invalid) extraAlpha.push_back(placeItems[0]);
        extraAlpha.insert(extraAlpha.end(), particleItems.begin(), particleItems.end());
        // Crosshair
        {
            vx::rhi::Mat4 ident{};
            ident.m[0] = 1.0f; ident.m[5] = 1.0f; ident.m[10] = 1.0f; ident.m[15] = 1.0f;
            extraAlpha.push_back(vx::rhi::DrawItem{crosshairMesh, ident});
        }
        // Inventory bar + slot selector
        {
            vx::rhi::Mat4 ident{};
            ident.m[0] = 1.0f; ident.m[5] = 1.0f; ident.m[10] = 1.0f; ident.m[15] = 1.0f;
            extraAlpha.push_back(vx::rhi::DrawItem{invSlotsMesh, ident});
            // Slot selector translated to the current material position.
            const float slotW = 0.055f, gap = 0.005f;
            const float totalW = 9.0f * slotW + 8.0f * gap;
            const float startX = -totalW * 0.5f;
            const float selX = startX + static_cast<float>(appState.currentMaterial - 1) * (slotW + gap) + slotW * 0.5f;
            const float selY = -0.85f + 0.045f * 0.5f;
            glm::mat4 selModel = glm::translate(glm::mat4(1.0f), glm::vec3(selX, selY, -1.0f));
            vx::rhi::Mat4 selMvp{};
            std::memcpy(selMvp.m, &selModel[0][0], sizeof(selMvp.m));
            extraAlpha.push_back(vx::rhi::DrawItem{slotSelectMesh, selMvp});
        }

        // Frame stats for the window title.
        int drawnChunks = 0, residentChunks = 0;

        // Orbiting light direction for chunk rendering.
        lightAngle += dt * 0.15;
        const glm::vec4 lightDirRaw(
            std::sin(lightAngle) * 0.6f,
            0.6f + 0.4f * std::cos(lightAngle * 0.5f),
            std::cos(lightAngle) * 0.6f,
            0.0f);
        const float len = std::sqrt(lightDirRaw.x * lightDirRaw.x
                                  + lightDirRaw.y * lightDirRaw.y
                                  + lightDirRaw.z * lightDirRaw.z);
        const glm::vec4 lightDirN = lightDirRaw / len;

        // Dynamic fog: colour shifts with sun angle (warm at dawn/dusk, cool at noon).
        const float sunY = lightDirN.y;
        const float sunHeight = std::max(sunY, 0.0f);
        const glm::vec4 dayFog(0.55f, 0.65f, 0.75f, 0.008f);
        const glm::vec4 duskFog(0.85f, 0.50f, 0.25f, 0.012f);
        const glm::vec4 currentFog = glm::mix(duskFog, dayFog, std::min(sunHeight * 2.0f, 1.0f));

        switch (appState.renderMode)
        {
        case RenderMode::Smooth:
        {
            // Multi-pass: skybox first, then smooth mesh + particles on top.
            std::vector<vx::rhi::DrawItem> smoothItems;
            smoothItems.reserve(1 + extraAlpha.size());
            smoothItems.push_back(vx::rhi::DrawItem{smoothHandle, camera.ViewProjection()});
            smoothItems.insert(smoothItems.end(), extraAlpha.begin(), extraAlpha.end());
            const std::array<vx::rhi::Device::RenderPass, 2> passes{
                vx::rhi::Device::RenderPass{*pipeline, skyItems},
                vx::rhi::Device::RenderPass{*alphaPipeline, smoothItems},
            };
            device->RenderFrameMulti(passes, clear);
            break;
        }
        case RenderMode::BlockyCulled:
        {
            auto stats = scene.Render(*device, *litOpaque, *litAlpha, camera, 600.0f, clear,
                                      extraAlpha, skyItems, &lightDirN, &currentFog,
                                      *wirePipeline, overlayItems);
            drawnChunks = static_cast<int>(stats.drawnChunks);
            residentChunks = static_cast<int>(stats.residentChunks);
            break;
        }
        case RenderMode::BlockyGreedy:
        {
            auto stats = scene.Render(*device, *litOpaque, *litAlpha, camera, 600.0f, clear,
                                      extraAlpha, skyItems, &lightDirN, &currentFog,
                                      *wirePipeline, overlayItems);
            drawnChunks = static_cast<int>(stats.drawnChunks);
            residentChunks = static_cast<int>(stats.residentChunks);
            break;
        }
        case RenderMode::RayMarch:
        {
            // Refresh voxel data each frame so the camera region follows the player.
            rayMarchRenderer.SetVolume(*appState.volume, appState.fly.position, 64);
            const glm::mat4 viewMat = glm::lookAt(camera.position, camera.target, camera.up);
            const glm::mat4 projMat = glm::perspective(
                glm::radians(60.0f), aspect, 0.1f, 500.0f);
            rayMarchRenderer.Render(*device, clear,
                                    {static_cast<vx::u32>(width), static_cast<vx::u32>(height)},
                                    viewMat, projMat, camera.position);
            break;
        }
        }

        // Update FPS counter once per second.
        fpsAccum += dt;
        ++fpsFrames;
        if (fpsAccum >= 1.0)
        {
            const int fps = static_cast<int>(std::round(static_cast<double>(fpsFrames) / fpsAccum));
            std::string title = std::to_string(fps) + " FPS";
            if (drawnChunks > 0)
                title += " | " + std::to_string(drawnChunks) + "/" + std::to_string(residentChunks) + " chunks";
            title += " | Mat " + std::to_string(appState.currentMaterial);
            static const char* kToolNames[] = {"single", "box", "sphere"};
            title += std::string(" | ") + kToolNames[appState.toolMode];
            glfwSetWindowTitle(window, title.c_str());
            fpsAccum = 0.0;
            fpsFrames = 0;
        }
    }

    device->WaitIdle();
    rayMarchRenderer.Release(*device);
    scene.Release(*device);
    device->DestroyMesh(highlightMesh);
    device->DestroyMesh(placementMesh);
    device->DestroyMesh(skyboxMesh);
    device->DestroyMesh(particleMesh);
    device->DestroyMesh(crosshairMesh);
    device->DestroyMesh(invSlotsMesh);
    device->DestroyMesh(slotSelectMesh);
    device->DestroyMesh(smoothHandle);
    device.reset();

    glfwDestroyWindow(window);
    glfwTerminate();
    return EXIT_SUCCESS;
}
