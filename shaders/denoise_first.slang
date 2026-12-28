// First pass of the denoiser, see denoise_filter.slang. Only the guide of the second pass, so the window can be smaller.

#include "includes/denoise.slang"

[[vk::push_constant]]
PushConstants Push;

// Largest difference that still counts as noise, relative to its variance
static const float STRENGTH = 0.7;

static const int WINDOW = 7;
static const int PATCH_EXTENT = 3;
static const int GROUP_SIZE = 8;
static const uint GROUP_THREADS = GROUP_SIZE * GROUP_SIZE;
static const int TILE_BORDER = WINDOW + PATCH_EXTENT;
static const int TILE_SIZE = GROUP_SIZE + TILE_BORDER * 2;
static const uint TILE_CELLS = TILE_SIZE * TILE_SIZE;
static const int PATCH_TILE_SIZE = GROUP_SIZE + PATCH_EXTENT * 2;
static const uint PATCH_TILE_CELLS = PATCH_TILE_SIZE * PATCH_TILE_SIZE;

// All texels the group needs, a texel is used by most of its threads
groupshared uint4 tileSamples[TILE_CELLS];
groupshared uint4 tileSurfaces[TILE_CELLS];
// Differences between all texels of the patches and the ones at the same offset from them. The patches of the group
// overlap, so each one would be calculated several times otherwise.
groupshared float2 tileDistances[PATCH_TILE_CELLS];
groupshared uint groupTexels;

uint TileIndex(int2 p)
{
    return uint((p.y + TILE_BORDER) * TILE_SIZE + p.x + TILE_BORDER);
}

uint PatchTileIndex(int2 p)
{
    return uint((p.y + PATCH_EXTENT) * PATCH_TILE_SIZE + p.x + PATCH_EXTENT);
}

[shader("compute")]
[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void main(uint3 threadID: SV_DispatchThreadID, uint3 groupID: SV_GroupID, uint3 localID: SV_GroupThreadID, uint localIndex: SV_GroupIndex)
{
    int2 tileOrigin = DispatchTexel(groupID.xy * GROUP_SIZE);
    int2 local = int2(localID.xy);
    int2 p = tileOrigin + local;

    bool filtered = all(p < int(Push.Size) + Push.Border);
    DenoiseCell center = {};
    if (filtered)
    {
        uint4 packed = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, p));
        filtered = packed.w != DENOISE_INVALID;
        if (filtered)
        {
            center = UnpackCell(packed);
            filtered = !center.IsNoiseFree();
        }
        if (!filtered)
        {
            StoreUInt4(Push.scratch, CellIndex(DENOISE_LAYER_FIRST, p), packed.w == DENOISE_INVALID ? packed : uint4(packed.xyz, 0));
        }
    }

    // large parts of a lightmap can be empty or without noise
    if (localIndex == 0)
    {
        groupTexels = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (filtered)
    {
        InterlockedOr(groupTexels, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupTexels == 0)
    {
        return;
    }

    for (uint i = localIndex; i < TILE_CELLS; i += GROUP_THREADS)
    {
        int2 q = tileOrigin + int2(i % TILE_SIZE, i / TILE_SIZE) - TILE_BORDER;
        uint4 samples = DENOISE_INVALID;
        uint4 surface = 0;
        if (IsInRegion(q))
        {
            samples = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, q));
            surface = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, q));
        }
        tileSamples[i] = samples;
        tileSurfaces[i] = surface;
    }
    GroupMemoryBarrierWithGroupSync();

    TexelPlane plane = {};
    uint centerMask = 0;
    if (filtered)
    {
        plane = LoadTexelPlane(RegionTexel(p));
        centerMask = tileSurfaces[TileIndex(local)].w >> 20;
    }

    LinearFit fitA = {};
    LinearFit fitB = {};
    WeightedValue valueA = {};
    WeightedValue valueB = {};
    float2 largest = 0.0;

    [loop]
    for (int y = -WINDOW; y <= WINDOW; y++)
    {
        [loop]
        for (int x = -WINDOW; x <= WINDOW; x++)
        {
            // the texel itself is added at the end
            int2 offset = int2(x, y);
            if (x * x + y * y > WINDOW * WINDOW + WINDOW || (x == 0 && y == 0))
            {
                continue;
            }

            for (uint i = localIndex; i < PATCH_TILE_CELLS; i += GROUP_THREADS)
            {
                int2 q = int2(i % PATCH_TILE_SIZE, i / PATCH_TILE_SIZE) - PATCH_EXTENT;
                uint4 packed0 = tileSamples[TileIndex(q)];
                uint4 packed1 = tileSamples[TileIndex(q + offset)];
                // not in the mask of any patch if one of them is invalid
                if (packed0.w != DENOISE_INVALID && packed1.w != DENOISE_INVALID)
                {
                    tileDistances[i] = NoiseDistance(UnpackCell(packed0), UnpackCell(packed1), STRENGTH, 0.0, 0.0);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            uint tileIndex = TileIndex(local + offset);
            uint4 packed = tileSamples[tileIndex];
            if (filtered && packed.w != DENOISE_INVALID)
            {
                uint4 surface = tileSurfaces[tileIndex];
                float surfaceWeight = plane.Weight(offset, asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
                if (surfaceWeight > 0.0)
                {
                    float2 distances = tileDistances[PatchTileIndex(local)];
                    float count = 1.0;
                    uint mask = centerMask & (surface.w >> 20);
                    while (mask != 0)
                    {
                        uint i = firstbitlow(mask);
                        mask &= mask - 1;
                        distances += tileDistances[PatchTileIndex(local + PATCH[i])];
                        count += 1.0;
                    }
                    float2 weights = exp(-max(distances / count, 0.0)) * surfaceWeight;
                    largest = max(largest, weights);

                    // crossed, the weight of one half is from the other
                    DenoiseCell other = UnpackCell(packed);
                    float2 position = float2(offset) / float(WINDOW);
                    fitA.Add(weights.y, position);
                    fitB.Add(weights.x, position);
                    valueA.Add(weights.y, position, other.a);
                    valueB.Add(weights.x, position, other.b);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!filtered)
    {
        return;
    }

    // see denoise_filter.slang
    float2 weights = max(largest, 1e-2);
    fitA.Add(weights.y, 0.0);
    fitB.Add(weights.x, 0.0);
    valueA.Add(weights.y, 0.0, center.a);
    valueB.Add(weights.x, 0.0, center.b);

    float3 a = max(valueA.Evaluate(fitA.Solve()), 0.0);
    float3 b = max(valueB.Evaluate(fitB.Solve()), 0.0);
    StoreUInt4(Push.scratch, CellIndex(DENOISE_LAYER_FIRST, p), PackCell(a, b, 0));
}
