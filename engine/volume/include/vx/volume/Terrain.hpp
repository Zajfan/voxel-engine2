#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "vx/core/Types.hpp"
#include "vx/volume/Coord.hpp"
#include "vx/volume/Edits.hpp"
#include "vx/volume/Voxel.hpp"
#include "vx/volume/VoxelTree.hpp"

namespace vx::volume
{
    namespace detail
    {
        // Simple 3D value noise with smooth interpolation.
        // Uses a hash-based lattice for deterministic output.
        class ValueNoise3D
        {
        public:
            explicit ValueNoise3D(u64 seed = 0)
            {
                m_perm = BuildPermutation(seed);
            }

            // Returns a value in [-1, 1].
            [[nodiscard]] f32 Noise(f32 x, f32 y, f32 z) const
            {
                const i32 ix = static_cast<i32>(std::floor(x));
                const i32 iy = static_cast<i32>(std::floor(y));
                const i32 iz = static_cast<i32>(std::floor(z));
                const f32 fx = x - std::floor(x);
                const f32 fy = y - std::floor(y);
                const f32 fz = z - std::floor(z);

                const f32 ux = fx * fx * (3.0f - 2.0f * fx);
                const f32 uy = fy * fy * (3.0f - 2.0f * fy);
                const f32 uz = fz * fz * (3.0f - 2.0f * fz);

                const f32 v000 = Lattice(ix, iy, iz);
                const f32 v100 = Lattice(ix + 1, iy, iz);
                const f32 v010 = Lattice(ix, iy + 1, iz);
                const f32 v110 = Lattice(ix + 1, iy + 1, iz);
                const f32 v001 = Lattice(ix, iy, iz + 1);
                const f32 v101 = Lattice(ix + 1, iy, iz + 1);
                const f32 v011 = Lattice(ix, iy + 1, iz + 1);
                const f32 v111 = Lattice(ix + 1, iy + 1, iz + 1);

                f32 result = Lerp(Lerp(Lerp(v000, v100, ux), Lerp(v010, v110, ux), uy),
                                  Lerp(Lerp(v001, v101, ux), Lerp(v011, v111, ux), uy), uz);
                return result;
            }

            // Fractal Brownian Motion: sum of octaves with decreasing amplitude.
            [[nodiscard]] f32 Fbm(f32 x, f32 y, f32 z, u32 octaves = 4, f32 lacunarity = 2.0f,
                                  f32 persistence = 0.5f) const
            {
                f32 value = 0.0f;
                f32 amplitude = 1.0f;
                f32 frequency = 1.0f;
                f32 maxAmplitude = 0.0f;
                for (u32 i = 0; i < octaves; ++i)
                {
                    value += amplitude * Noise(x * frequency, y * frequency, z * frequency);
                    maxAmplitude += amplitude;
                    amplitude *= persistence;
                    frequency *= lacunarity;
                }
                return value / maxAmplitude;
            }

        private:
            [[nodiscard]] static std::array<u8, 512> BuildPermutation(u64 seed)
            {
                std::array<u8, 256> base{};
                for (u32 i = 0; i < 256; ++i)
                {
                    base[i] = static_cast<u8>(i);
                }

                std::mt19937_64 rng(seed);
                for (u32 i = 255; i > 0; --i)
                {
                    std::swap(base[i], base[static_cast<std::size_t>(rng() % (i + 1))]);
                }

                std::array<u8, 512> perm{};
                for (u32 i = 0; i < 512; ++i)
                {
                    perm[i] = base[i & 255];
                }
                return perm;
            }

            [[nodiscard]] f32 Lattice(i32 x, i32 y, i32 z) const
            {
                const u32 index = m_perm[static_cast<std::size_t>(
                    m_perm[static_cast<std::size_t>(
                        m_perm[static_cast<std::size_t>(x & 255)] + (y & 255))] + (z & 255))];
                return static_cast<f32>(index) / 127.5f - 1.0f;
            }

            [[nodiscard]] static f32 Lerp(f32 a, f32 b, f32 t)
            {
                return a + t * (b - a);
            }

            std::array<u8, 512> m_perm{};
        };
    }

    // Parameters for procedural terrain generation.
    struct TerrainParams
    {
        u64 seed = 42;
        // Height range in voxels.
        i32 minHeight = -10;
        i32 maxHeight = 30;
        // Sea level (voxels below this get sand/waterbed material).
        i32 seaLevel = 0;
        // Noise parameters for the base heightfield.
        f32 heightScale = 20.0f;
        f32 heightFrequency = 0.04f;
        // Cave noise parameters.
        f32 caveFrequency = 0.08f;
        f32 caveThreshold = 0.25f;
        bool enableCaves = true;
        // Materials.
        u16 grassMaterial = 1;
        u16 dirtMaterial = 3;
        u16 stoneMaterial = 7;
        u16 sandMaterial = 5;
        u16 waterMaterial = 8;
    };

    // Generates a procedural terrain into the given tree within the specified
    // horizontal bounds. The tree must already have the correct depth and
    // voxelSize for the desired world size.
    template <Voxel T>
    void GenerateTerrain(VoxelTree<T>& tree, const TerrainParams& params, Bounds3i bounds)
    {
        using namespace vx::volume;

        detail::ValueNoise3D noise(params.seed);

        // Compute height at each column and fill voxels.
        for (i32 x = bounds.min.x; x < bounds.max.x; ++x)
        {
            for (i32 z = bounds.min.z; z < bounds.max.z; ++z)
            {
                const f32 n = noise.Fbm(static_cast<f32>(x) * params.heightFrequency,
                                        static_cast<f32>(z) * params.heightFrequency,
                                        0.0f, 5, 2.0f, 0.5f);

                // Height in voxels: map [-1, 1] noise to [minHeight, maxHeight].
                const f32 heightF = params.heightScale * n;
                i32 height = static_cast<i32>(std::round(heightF));
                height = std::clamp(height, params.minHeight, params.maxHeight);

                // Add some small-scale detail noise for surface variation.
                const f32 detail = 0.5f * noise.Noise(static_cast<f32>(x) * 0.2f,
                                                       static_cast<f32>(z) * 0.2f, 42.0f);
                height += static_cast<i32>(detail);

                const auto materialAt = [&](i32 y, i32 surfaceHeight) -> T {
                    if (y < surfaceHeight - 8)
                        return T{params.stoneMaterial};
                    if (y < surfaceHeight - 1)
                        return T{params.dirtMaterial};
                    if (y <= params.seaLevel && surfaceHeight <= params.seaLevel)
                        return T{params.sandMaterial};
                    return T{params.grassMaterial};
                };

                for (i32 y = bounds.min.y; y < bounds.max.y; ++y)
                {
                    if (y > height)
                    {
                        if (y <= params.seaLevel && y > height)
                        {
                            tree.Set(Coord{x, y, z}, T{params.waterMaterial});
                        }
                        continue;
                    }

                    const T mat = materialAt(y, height);

                    if (params.enableCaves && y < height - 2 && y > params.seaLevel)
                    {
                        const f32 caveNoise = noise.Fbm(
                            static_cast<f32>(x) * params.caveFrequency,
                            static_cast<f32>(y) * params.caveFrequency,
                            static_cast<f32>(z) * params.caveFrequency, 3, 2.0f, 0.5f);
                        if (caveNoise > params.caveThreshold)
                        {
                            continue; // carve out a cave
                        }
                    }

                    tree.Set(Coord{x, y, z}, mat);
                }
            }
        }
    }
}
