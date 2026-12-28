// Second pass of the denoiser, which works on one lighting term at a time (emission and sky, lights, area lights or all
// bounces).
//
// Every term is baked in two halves with independent noise. The difference between them is the real noise of a texel,
// so the filter only averages texels that are the same within it: non-local means weights with the variance removed
// (Rousselle et al. 2012). The weights of a half are from the other one, otherwise outliers would find each other.
// The result is a linear fit of the light around the texel instead of an average, which keeps gradients, contact
// shadows and the edges of charts (like NFOR, Bitterli et al. 2016).
//
// denoise_first.slang does the same without the gradient. This pass filters the noisy samples again, with the less noisy
// result of the first one as the guide. denoise_smooth.slang runs after it.

#include "includes/denoise.slang"

[[vk::push_constant]]
PushConstants Push;

// Largest difference that still counts as noise, relative to its variance
static const float STRENGTH = 0.5;

static const int WINDOW = 8;
// only the closest texels of the patch, the guide has little noise
static const uint PATCH_SIZE = 4;
static const int PATCH_EXTENT = 1;
static const int GRADIENT_RADIUS = 2;
static const int GROUP_SIZE = 8;
static const int TILE_BORDER = WINDOW + PATCH_EXTENT;
static const int TILE_SIZE = GROUP_SIZE + TILE_BORDER * 2;
static const uint TILE_CELLS = TILE_SIZE * TILE_SIZE;

// All texels the group needs, a texel is used by most of its threads
groupshared uint4 tileGuide[TILE_CELLS];
groupshared uint4 tileSurfaces[TILE_CELLS];
groupshared uint groupTexels;

uint TileIndex(int2 p)
{
    return uint((p.y + TILE_BORDER) * TILE_SIZE + p.x + TILE_BORDER);
}

[shader("compute")]
[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void main(uint3 threadID: SV_DispatchThreadID, uint3 groupID: SV_GroupID, uint3 local: SV_GroupThreadID, uint localIndex: SV_GroupIndex)
{
    int2 tileOrigin = DispatchTexel(groupID.xy * GROUP_SIZE);
    int2 p = tileOrigin + int2(local.xy);

    bool filtered = all(p < int(Push.Size) + Push.Border);
    uint index = uint::maxValue;
    bool inside = all(p >= 0) && all(p < int(Push.Size));
    DenoiseCell centerSample = {};
    if (filtered)
    {
        uint4 packed = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, p));
        filtered = packed.w != DENOISE_INVALID;
        if (filtered)
        {
            centerSample = UnpackCell(packed);
            index = RegionTexel(p);
            filtered = !centerSample.IsNoiseFree();
        }
        if (!filtered)
        {
            StoreUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SECOND, p), packed.w == DENOISE_INVALID ? packed : uint4(packed.xyz, 0));
            if (index != uint::maxValue && inside)
            {
                for (uint i = 0; i < DirectionalCount(); i++)
                {
                    WriteDirectional(index, i, LoadDirectional(index, i));
                }
            }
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

    for (uint i = localIndex; i < TILE_CELLS; i += GROUP_SIZE * GROUP_SIZE)
    {
        int2 q = tileOrigin + int2(i % TILE_SIZE, i / TILE_SIZE) - TILE_BORDER;
        uint4 guide = DENOISE_INVALID;
        uint4 surface = 0;
        if (IsInRegion(q))
        {
            guide = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_FIRST, q));
            surface = LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SURFACES, q));
        }
        tileGuide[i] = guide;
        tileSurfaces[i] = surface;
    }
    GroupMemoryBarrierWithGroupSync();

    if (!filtered)
    {
        return;
    }

    TexelPlane plane = LoadTexelPlane(index);
    uint centerMask = (tileSurfaces[TileIndex(local.xy)].w >> 20) & ((1u << PATCH_SIZE) - 1);

    LinearFit fitA = {};
    LinearFit fitB = {};
    WeightedValue valueA = {};
    WeightedValue valueB = {};
    LinearFit fitDirectional = {};
    WeightedValue directional[2] = {};

    // the texels of the patch around this one stay the same for the whole window
    DenoiseCell patch[PATCH_SIZE + 1];
    patch[PATCH_SIZE] = UnpackCell(tileGuide[TileIndex(local.xy)]);
    for (uint i = 0; i < PATCH_SIZE; i++)
    {
        if ((centerMask & (1u << i)) != 0)
        {
            patch[i] = UnpackCell(tileGuide[TileIndex(int2(local.xy) + PATCH[i])]);
        }
    }

    // Local gradient of the guide. Without it only the texels along a contour line would look similar on a smooth
    // gradient, which is visible as rings.
    LinearFit fitGradient = {};
    WeightedValue gradientA = {};
    WeightedValue gradientB = {};
    for (int y = -GRADIENT_RADIUS; y <= GRADIENT_RADIUS; y++)
    {
        for (int x = -GRADIENT_RADIUS; x <= GRADIENT_RADIUS; x++)
        {
            uint tileIndex = TileIndex(int2(local.xy) + int2(x, y));
            uint4 packed = tileGuide[tileIndex];
            if (packed.w == DENOISE_INVALID)
            {
                continue;
            }
            uint4 surface = tileSurfaces[tileIndex];
            float weight = plane.Weight(int2(x, y), asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
            DenoiseCell cell = UnpackCell(packed);
            fitGradient.Add(weight, float2(x, y));
            gradientA.Add(weight, float2(x, y), cell.a);
            gradientB.Add(weight, float2(x, y), cell.b);
        }
    }
    float2x3 slopeA = gradientA.Slope(fitGradient);
    float2x3 slopeB = gradientB.Slope(fitGradient);

    float2 largest = 0.0;
    for (int y = -WINDOW; y <= WINDOW; y++)
    {
        for (int x = -WINDOW; x <= WINDOW; x++)
        {
            int2 offset = int2(x, y);
            if (x * x + y * y > WINDOW * WINDOW + WINDOW)
            {
                continue;
            }

            int2 q = int2(local.xy) + offset;
            uint tileIndex = TileIndex(q);
            // added at the end
            if (x == 0 && y == 0)
            {
                continue;
            }
            uint4 packed = tileGuide[tileIndex];
            if (packed.w == DENOISE_INVALID)
            {
                continue;
            }
            uint4 surface = tileSurfaces[tileIndex];
            float surfaceWeight = plane.Weight(offset, asfloat(surface.xyz), UnpackSurfaceNormal(surface.w));
            if (surfaceWeight <= 0.0)
            {
                continue;
            }

            DenoiseCell other = UnpackCell(packed);
            float3 trendA = slopeA[0] * float(x) + slopeA[1] * float(y);
            float3 trendB = slopeB[0] * float(x) + slopeB[1] * float(y);
            float2 distances = NoiseDistance(patch[PATCH_SIZE], other, STRENGTH, trendA, trendB);
            float count = 1.0;
            uint mask = centerMask & (surface.w >> 20);
            while (mask != 0)
            {
                uint i = firstbitlow(mask);
                mask &= mask - 1;
                DenoiseCell neighbor = UnpackCell(tileGuide[TileIndex(q + PATCH[i])]);
                distances += NoiseDistance(patch[i], neighbor, STRENGTH, trendA, trendB);
                count += 1.0;
            }
            float2 weights = exp(-max(distances / count, 0.0)) * surfaceWeight;
            if (all(weights < 1e-5))
            {
                continue;
            }

            largest = max(largest, weights);

            // the guide is not what gets filtered
            other = UnpackCell(LoadUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SAMPLES, p + offset)));

            // crossed, the weight of one half is from the other
            float2 position = float2(offset) / float(WINDOW);
            fitA.Add(weights.y, position);
            fitB.Add(weights.x, position);
            valueA.Add(weights.y, position, other.a);
            valueB.Add(weights.x, position, other.b);

            if (LIGHTMAP_MODE != LightmapMode::NonDirectional)
            {
                float weight = (weights.x + weights.y) * 0.5;
                uint otherIndex = RegionTexel(p + offset);
                fitDirectional.Add(weight, position);
                for (uint i = 0; i < DirectionalCount(); i++)
                {
                    directional[i].Add(weight, position, LoadDirectional(otherIndex, i));
                }
            }
        }
    }

    // The texel itself always looks the same, with the full weight an outlier in both halves would stay. Details smaller
    // than the noise can still be kept because there are no other weights then.
    {
        float2 weights = max(largest, 1e-2);
        fitA.Add(weights.y, 0.0);
        fitB.Add(weights.x, 0.0);
        valueA.Add(weights.y, 0.0, centerSample.a);
        valueB.Add(weights.x, 0.0, centerSample.b);

        float weight = (weights.x + weights.y) * 0.5;
        fitDirectional.Add(weight, 0.0);
        for (uint i = 0; i < DirectionalCount(); i++)
        {
            directional[i].Add(weight, 0.0, LoadDirectional(index, i));
        }
    }

    float3 a = max(valueA.Evaluate(fitA.Solve()), 0.0);
    float3 b = max(valueB.Evaluate(fitB.Solve()), 0.0);

    StoreUInt4(Push.scratch, CellIndex(DENOISE_LAYER_SECOND, p), PackCell(a, b, 0));

    if (inside)
    {
        float3 fit = fitDirectional.Solve();
        for (uint i = 0; i < DirectionalCount(); i++)
        {
            WriteDirectional(index, i, directional[i].Evaluate(fit));
        }
    }
}
